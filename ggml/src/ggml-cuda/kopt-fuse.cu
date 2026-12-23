// kopt: opt-in elementwise fusions, see kopt-fuse.cuh.
//
// Exactness: every fused kernel evaluates the same float expressions as the unfused kernels (scale_f32, the vec path of
// rms_norm_f32, op_silu / op_sigmoid of unary.cu, op_mul / op_add of binbcast.cu). Values that the unfused chain stores
// as F32 between kernels are kept as F32 registers here, which is the same value. Where the unfused chain rounds a
// product before an add (separate MUL and ADD kernels) the fused one uses __fmul_rn / __fadd_rn, so no FMA contraction.

#include "kopt-fuse.cuh"
#include "kopt-smallk.cuh"

#include "common-fastdiv.cuh"
#include "common-reduce.cuh"
#include "unary.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

static bool kopt_env(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}

static bool kopt_hcsilu_enabled() { static const bool e = kopt_env("GGML_CUDA_KOPT_HCSILU"); return e; }
static bool kopt_gnorm_enabled()  { static const bool e = kopt_env("GGML_CUDA_KOPT_GNORM");  return e; }
static bool kopt_shgate_enabled() { static const bool e = kopt_env("GGML_CUDA_KOPT_SHGATE"); return e; }
static bool kopt_getrows_enabled() { static const bool e = kopt_env("GGML_CUDA_KOPT_GETROWS"); return e; }
static bool kopt_hcup_enabled()    { static const bool e = kopt_env("GGML_CUDA_KOPT_HCUP");    return e; }
static bool kopt_hcpre_enabled()   { static const bool e = kopt_env("GGML_CUDA_KOPT_HCPRE");   return e; }

// GGML_CUDA_KOPT_FUSE_LOG=N: print the first N fires of each fusion (debug)
static void kopt_fuse_log(int kind, const char * name, const ggml_cgraph * cgraph, int i, int n) {
    static const int limit = [] {
        const char * v = getenv("GGML_CUDA_KOPT_FUSE_LOG");
        return v ? atoi(v) : 0;
    }();
    static int count[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (count[kind] < limit) {
        count[kind]++;
        fprintf(stderr, "kopt_fuse %s #%d at node %d: %s .. %s (%d nodes)\n", name, count[kind], i, cgraph->nodes[i]->name,
                cgraph->nodes[i + n]->name, n + 1);
    }
}

// same expression as op_sigmoid in unary.cu
static __device__ __forceinline__ float kopt_op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static bool kopt_is_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_NONE;
}

// [start, start + nbytes) of the memory a tensor touches
static void kopt_range(const ggml_tensor * t, int64_t & start, int64_t & end) {
    start = (int64_t) t->data;
    end   = start + (int64_t) ggml_nbytes(t);
}

// a fused elementwise kernel may write dst over src only if they are the very same elements
static bool kopt_alias_ok(const ggml_tensor * dst, const ggml_tensor * src) {
    int64_t ds, de, ss, se;
    kopt_range(dst, ds, de);
    kopt_range(src, ss, se);
    if (de <= ss || se <= ds) {
        return true;
    }
    return dst->data == src->data && ggml_nbytes(dst) == ggml_nbytes(src) && ggml_is_contiguous(dst) && ggml_is_contiguous(src) &&
           ggml_are_same_shape(dst, src);
}

static bool kopt_no_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    int64_t as, ae, bs, be;
    kopt_range(a, as, ae);
    kopt_range(b, bs, be);
    return ae <= bs || be <= as;
}

// ---------------------------------------------------------------------------------------------------------------------
// HCSILU: s = SCALE(x) [n, T]; l = VIEW(s) [n_silu, T] at offset 0; o = SILU(l)
// ---------------------------------------------------------------------------------------------------------------------

struct kopt_hcsilu_match {
    ggml_tensor * scale = nullptr;
    ggml_tensor * silu  = nullptr;
};

static bool kopt_match_hcsilu(const ggml_cgraph * cgraph, int i, kopt_hcsilu_match & m) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * scale = cgraph->nodes[i];
    ggml_tensor * view  = cgraph->nodes[i + 1];
    ggml_tensor * silu  = cgraph->nodes[i + 2];
    if (scale->op != GGML_OP_SCALE || view->op != GGML_OP_VIEW || silu->op != GGML_OP_UNARY ||
            ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }
    const ggml_tensor * x = scale->src[0];
    if (view->view_src != scale || view->view_offs != 0 || silu->src[0] != view) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
        return false;
    }
    // 2-d rows, contiguous elements
    if (scale->ne[2] != 1 || scale->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || silu->ne[2] != 1 || silu->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || scale->nb[0] != sizeof(float) || view->nb[0] != sizeof(float) || silu->nb[0] != sizeof(float)) {
        return false;
    }
    if (view->ne[1] != scale->ne[1] || view->nb[1] != scale->nb[1] || view->ne[0] > scale->ne[0] ||
            silu->ne[0] != view->ne[0] || silu->ne[1] != view->ne[1]) {
        return false;
    }
    const ggml_op ops[3] = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY };
    const int outputs[2] = { i, i + 2 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 2)) {
        return false;
    }
    m.scale = scale;
    m.silu  = silu;
    return true;
}

// HCUP: SCALE -> VIEW -> SILU -> MUL_MAT(hc_*_up), the whole chain in the small-K mode 2 kernel (kopt-smallk.cu)
static bool kopt_match_hcup(const ggml_cgraph * cgraph, int i) {
    if (i + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * scale = cgraph->nodes[i];
    const ggml_tensor * view  = cgraph->nodes[i + 1];
    const ggml_tensor * silu  = cgraph->nodes[i + 2];
    const ggml_tensor * mm    = cgraph->nodes[i + 3];
    if (scale->op != GGML_OP_SCALE || view->op != GGML_OP_VIEW || silu->op != GGML_OP_UNARY ||
            ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (view->view_src != scale || view->view_offs != 0 || silu->src[0] != view || mm->src[1] != silu) {
        return false;
    }
    if (view->nb[0] != sizeof(float) || view->nb[1] != scale->nb[1] || view->ne[1] != scale->ne[1] || !ggml_is_contiguous(silu)) {
        return false;
    }
    const ggml_op ops[4] = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT };
    const int outputs[2] = { i, i + 3 };
    return ggml_can_fuse_subgraph(cgraph, i, 4, ops, outputs, 2);
}

// HCPRE (with HCUP): the gated DSV4_HC_PRE that reads the hc_*_up result through a reshape, after the HCUP chain at i.
// Returns the index of the HC_PRE node, or -1.
static int kopt_match_hcpre(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm = cgraph->nodes[i + 3];
    int idx[8] = { i, i + 1, i + 2, i + 3 };
    ggml_op ops[8] = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT };
    int n = 4;
    const ggml_tensor * gate = nullptr;
    for (int k = i + 4; k < cgraph->n_nodes && k <= i + 8; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (node->op == GGML_OP_DSV4_HC_PRE) {
            if (gate == nullptr || node->src[1] != gate || ggml_get_op_params_i32(node, 1) == 0) {
                return -1;
            }
            idx[n] = k;
            ops[n] = GGML_OP_DSV4_HC_PRE;
            n++;
            const int outputs[2] = { i, k };
            return ggml_can_fuse_subgraph_ext(cgraph, idx, n, ops, outputs, 2) ? k : -1;
        }
        if (!ggml_cuda_is_view_or_noop(node)) {
            return -1;
        }
        // the reshape of the matmul result that hc_pre reads; other views are left out of the group
        if (node->view_src == mm && node->view_offs == 0 && (node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW) && gate == nullptr &&
                n < 6) {
            gate = node;
            idx[n] = k;
            ops[n] = node->op;
            n++;
        }
    }
    return -1;
}

static __global__ void kopt_scale_silu_f32(const float * x, float * dst_scale, float * dst_silu, const float scale, const float bias,
        const int ne0, const int n_silu, const int64_t sx1, const int64_t ss1, const int64_t sl1) {
    const int i   = blockIdx.x*blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= ne0) {
        return;
    }
    // scale_f32: scale * x + bias
    const float v = scale * x[row*sx1 + i] + bias;
    dst_scale[row*ss1 + i] = v;
    if (i < n_silu) {
        // op_silu of unary.cu
        dst_silu[row*sl1 + i] = ggml_cuda_op_silu_single(v);
    }
}

static bool kopt_run_hcsilu(ggml_backend_cuda_context & ctx, const kopt_hcsilu_match & m) {
    const ggml_tensor * x = m.scale->src[0];
    // s may be x itself (in place), o must not touch x or s
    if (!kopt_alias_ok(m.scale, x) || !kopt_no_overlap(m.silu, x) || !kopt_no_overlap(m.silu, m.scale)) {
        return false;
    }
    float scale, bias;
    memcpy(&scale, (const float *) m.scale->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) m.scale->op_params + 1, sizeof(float));

    const int ne0    = m.scale->ne[0];
    const int nrows  = m.scale->ne[1];
    const int n_silu = m.silu->ne[0];
    if (nrows > 65535) {
        return false;
    }
    const dim3 block_dims(256, 1, 1);
    const dim3 block_nums((ne0 + 255)/256, nrows, 1);
    kopt_scale_silu_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
        (const float *) x->data, (float *) m.scale->data, (float *) m.silu->data, scale, bias, ne0, n_silu,
        x->nb[1]/sizeof(float), m.scale->nb[1]/sizeof(float), m.silu->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// GNORM: n = RMS_NORM(x); nw = MUL(n, w) (w a broadcast F32 vector); [no-op views of the gate]; g = SIGMOID(z); o = MUL(nw, g)
// ---------------------------------------------------------------------------------------------------------------------

struct kopt_gnorm_match {
    ggml_tensor * rms   = nullptr;
    ggml_tensor * mulw  = nullptr;
    ggml_tensor * sig   = nullptr;
    ggml_tensor * out   = nullptr;
    const ggml_tensor * w = nullptr;
    int last = 0; // index of out
};

static bool kopt_match_gnorm(const ggml_cgraph * cgraph, int i, kopt_gnorm_match & m) {
    constexpr int max_views = 6;
    if (i + 3 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * rms  = cgraph->nodes[i];
    ggml_tensor * mulw = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mulw->op != GGML_OP_MUL) {
        return false;
    }
    int j = i + 2;
    while (j < cgraph->n_nodes && j < i + 2 + max_views && kopt_is_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j + 1 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * sig = cgraph->nodes[j];
    ggml_tensor * out = cgraph->nodes[j + 1];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || out->op != GGML_OP_MUL) {
        return false;
    }
    if (!((out->src[0] == mulw && out->src[1] == sig) || (out->src[0] == sig && out->src[1] == mulw))) {
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mulw->src[0] == rms ? mulw->src[1] : mulw->src[0];
    const ggml_tensor * z = sig->src[0];
    if (mulw->src[0] != rms && mulw->src[1] != rms) {
        return false;
    }
    // F32 everywhere; w a contiguous vector over the rows; all of x, n, nw, g, o the same shape
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mulw->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            z->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_vector(w) || w->ne[0] != x->ne[0] || !ggml_is_contiguous(w)) {
        return false;
    }
    if (!ggml_are_same_shape(x, rms) || !ggml_are_same_shape(rms, mulw) || !ggml_are_same_shape(mulw, sig) ||
            !ggml_are_same_shape(sig, z) || !ggml_are_same_shape(sig, out)) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || z->nb[0] != sizeof(float) || !ggml_is_contiguous(out) || !ggml_is_contiguous(rms) ||
            !ggml_is_contiguous(mulw) || !ggml_is_contiguous(sig)) {
        return false;
    }
    // the vec path of rms_norm_f32 with one float4 per thread: ncols % 4 == 0, ncols/4 <= 1024
    if (x->ne[0] % 4 != 0 || x->ne[0]/4 > 1024) {
        return false;
    }
    // no convert scratch on the elided MUL, see [TAG_CONVERT_SCRATCH]
    if (mulw->extra != nullptr) {
        return false;
    }
    const int idx[4] = { i, i + 1, j, j + 1 };
    const ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int outputs[1] = { j + 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 4, ops, outputs, 1)) {
        return false;
    }
    m.rms  = rms;
    m.mulw = mulw;
    m.sig  = sig;
    m.out  = out;
    m.w    = w;
    m.last = j + 1;
    return true;
}

// the vec path of rms_norm_f32<float, block_size, 1, true, true> with the gate multiply after it
template <int block_size>
static __global__ void kopt_rms_norm_mul_gate_f32(
        const float * x, const float * mul, const float * z, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t z_stride_row, const int64_t z_stride_channel, const int64_t z_stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * zc   = z + sample*z_stride_sample + channel*z_stride_channel + row*z_stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            const int      ncols4 = ncols / 4;
            const float4 * mul4   = (const float4 *) mul;

            float4 xs;
            float  tmp = 0.0f;
            const int i = tid;
            if (i < ncols4) {
                xs = ((const float4 *) xc)[i];
                tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            }
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
            const float scale = rsqrtf(tmp / ncols + eps);

            if (i < ncols4) {
                float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
                const float4 m = mul4[i];
                r.x *= m.x;
                r.y *= m.y;
                r.z *= m.z;
                r.w *= m.w;
                const float4 g = ((const float4 *) zc)[i];
                r.x = r.x * kopt_op_sigmoid(g.x);
                r.y = r.y * kopt_op_sigmoid(g.y);
                r.z = r.z * kopt_op_sigmoid(g.z);
                r.w = r.w * kopt_op_sigmoid(g.w);
                ((float4 *) dstc)[i] = r;
            }
            if constexpr (block_size > WARP_SIZE) {
                __syncthreads(); // s_sum is reused by the next channel
            }
        }
    }
}

static bool kopt_run_gnorm(ggml_backend_cuda_context & ctx, const kopt_gnorm_match & m) {
    const ggml_tensor * x = m.rms->src[0];
    const ggml_tensor * z = m.sig->src[0];
    // o may be x itself (each block reads its whole row before it writes it), o must not touch z or w otherwise
    if (!kopt_alias_ok(m.out, x) || !kopt_no_overlap(m.out, z) || !kopt_no_overlap(m.out, m.w)) {
        return false;
    }
    const auto aligned16 = [](const void * p) { return ((uintptr_t) p % 16) == 0; };
    // mulw too: the unfused RMS_NORM -> MUL takes the vec path only when its output is aligned, so must we
    if (!aligned16(x->data) || !aligned16(z->data) || !aligned16(m.w->data) || !aligned16(m.out->data) || !aligned16(m.mulw->data)) {
        return false;
    }
    if ((x->nb[1] | x->nb[2] | x->nb[3] | z->nb[1] | z->nb[2] | z->nb[3]) % 16 != 0) {
        return false;
    }
    float eps;
    memcpy(&eps, m.rms->op_params, sizeof(float));

    const int ncols     = x->ne[0];
    const int nrows     = x->ne[1];
    const int nchannels = x->ne[2];
    const int nsamples  = x->ne[3];
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));

    const int n4 = ncols/4;
    const auto launch = [&](auto bs_tag) {
        constexpr int bs = decltype(bs_tag)::value;
        const dim3 block_dims(bs, 1, 1);
        kopt_rms_norm_mul_gate_f32<bs><<<blocks_num, block_dims, bs > WARP_SIZE ? 32*sizeof(float) : 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) m.w->data, (const float *) z->data, (float *) m.out->data,
            ncols, nchannels, nsamples,
            x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), x->nb[3]/sizeof(float),
            z->nb[1]/sizeof(float), z->nb[2]/sizeof(float), z->nb[3]/sizeof(float), eps);
    };
    // the block sizes rms_norm_f32_dispatch picks for F32 on the vec path
    if (n4 <= 32) {
        launch(std::integral_constant<int, 32>{});
    } else if (n4 <= 128) {
        launch(std::integral_constant<int, 128>{});
    } else if (n4 <= 256) {
        launch(std::integral_constant<int, 256>{});
    } else if (n4 <= 512) {
        launch(std::integral_constant<int, 512>{});
    } else {
        launch(std::integral_constant<int, 1024>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// SHGATE: g = SIGMOID(gl) [1, T]; m = MUL(a, g) [n, T]; o = ADD(m, b) [n, T]
// ---------------------------------------------------------------------------------------------------------------------

struct kopt_shgate_match {
    ggml_tensor * sig = nullptr;
    ggml_tensor * mul = nullptr;
    ggml_tensor * add = nullptr;
    const ggml_tensor * a = nullptr; // the other MUL operand
    const ggml_tensor * b = nullptr; // the other ADD operand
};

static bool kopt_match_shgate(const ggml_cgraph * cgraph, int i, kopt_shgate_match & m) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * sig = cgraph->nodes[i];
    ggml_tensor * mul = cgraph->nodes[i + 1];
    ggml_tensor * add = cgraph->nodes[i + 2];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return false;
    }
    if (mul->src[0] != sig && mul->src[1] != sig) {
        return false;
    }
    if (add->src[0] != mul && add->src[1] != mul) {
        return false;
    }
    const ggml_tensor * gl = sig->src[0];
    const ggml_tensor * a  = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * b  = add->src[0] == mul ? add->src[1] : add->src[0];
    if (a == sig || b == mul) {
        return false;
    }
    if (gl->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    // g is one value per row of a: [1, T]
    if (gl->ne[0] != 1 || sig->ne[0] != 1 || gl->ne[1] != a->ne[1] || gl->ne[2] != 1 || gl->ne[3] != 1) {
        return false;
    }
    if (a->ne[2] != 1 || a->ne[3] != 1 || !ggml_are_same_shape(a, mul) || !ggml_are_same_shape(mul, b) || !ggml_are_same_shape(b, add)) {
        return false;
    }
    if (a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || add->nb[0] != sizeof(float) || !ggml_is_contiguous(sig)) {
        return false;
    }
    const ggml_op ops[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    const int outputs[1] = { i + 2 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1)) {
        return false;
    }
    m.sig = sig;
    m.mul = mul;
    m.add = add;
    m.a   = a;
    m.b   = b;
    return true;
}

static __global__ void kopt_sigmoid_mul_add_f32(const float * gl, const float * a, const float * b, float * dst, const int ne0,
        const int64_t sg1, const int64_t sa1, const int64_t sb1, const int64_t sd1) {
    const int i   = blockIdx.x*blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= ne0) {
        return;
    }
    const float g = kopt_op_sigmoid(gl[row*sg1]);
    // op_mul then op_add of binbcast.cu, each rounded
    const float m = __fmul_rn(a[row*sa1 + i], g);
    dst[row*sd1 + i] = __fadd_rn(m, b[row*sb1 + i]);
}

static bool kopt_run_shgate(ggml_backend_cuda_context & ctx, const kopt_shgate_match & m) {
    const ggml_tensor * gl = m.sig->src[0];
    if (!kopt_alias_ok(m.add, m.a) || !kopt_alias_ok(m.add, m.b) || !kopt_no_overlap(m.add, gl)) {
        return false;
    }
    const int ne0   = m.add->ne[0];
    const int nrows = m.add->ne[1];
    if (nrows > 65535) {
        return false;
    }
    const dim3 block_dims(256, 1, 1);
    const dim3 block_nums((ne0 + 255)/256, nrows, 1);
    kopt_sigmoid_mul_add_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
        (const float *) gl->data, (const float *) m.a->data, (const float *) m.b->data, (float *) m.add->data, ne0,
        gl->nb[1]/sizeof(float), m.a->nb[1]/sizeof(float), m.b->nb[1]/sizeof(float), m.add->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// GETROWS: up to 4 independent GET_ROWS (F32 rows by I32 ids) separated only by views and empty nodes, one launch. In the
// qwen4exp graph: the 3 gathers of the GDN pending-token caches (spk, spv, spgb) of every GDN layer (build_rs with an
// empty FILL and an empty CPY of extra states around each). Pure copies, so exact.
// ---------------------------------------------------------------------------------------------------------------------

struct kopt_getrows_match {
    int           n = 0;
    ggml_tensor * nodes[4] = { nullptr, nullptr, nullptr, nullptr };
    int           last = 0;
};

static bool kopt_getrows_ok(const ggml_tensor * node) {
    if (node->op != GGML_OP_GET_ROWS || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    return src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32 &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src0->nb[0] == sizeof(float) &&
           src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && src1->nb[0] == sizeof(int32_t) &&
           node->ne[0] == src0->ne[0] && node->ne[1] == src1->ne[0] && node->ne[2] == 1 && node->ne[3] == 1 &&
           ggml_is_contiguous(node) && node->ne[0] <= INT_MAX && node->ne[1] <= 65535 && !ggml_is_empty(node);
}

// whether t reads (directly or through views) the result of node
static bool kopt_reads(const ggml_tensor * t, const ggml_tensor * node) {
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        for (const ggml_tensor * src = t->src[s]; src != nullptr; src = src->view_src) {
            if (src == node) {
                return true;
            }
        }
    }
    return false;
}

static bool kopt_match_getrows(const ggml_cgraph * cgraph, int i, kopt_getrows_match & m) {
    constexpr int max_gap = 12;
    if (!kopt_getrows_ok(cgraph->nodes[i])) {
        return false;
    }
    m.nodes[0] = cgraph->nodes[i];
    m.n        = 1;
    m.last     = i;
    int gap = 0;
    for (int k = i + 1; k < cgraph->n_nodes && m.n < 4; ++k) {
        ggml_tensor * node = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(node)) {
            if (++gap > max_gap) {
                break;
            }
            continue;
        }
        if (!kopt_getrows_ok(node)) {
            break;
        }
        bool dep = false;
        for (int e = 0; e < m.n; ++e) {
            dep = dep || kopt_reads(node, m.nodes[e]);
        }
        if (dep) {
            break;
        }
        m.nodes[m.n++] = node;
        m.last = k;
        gap = 0;
    }
    return m.n >= 2;
}

struct kopt_rows_seg {
    const char    * src;
    const int32_t * ids;
    float         * dst;
    int64_t         nb1;   // bytes between src rows
    int             ne0;
    int             nrows;
};

struct kopt_rows_args {
    kopt_rows_seg seg[4];
};

static __global__ void kopt_get_rows_multi_f32(const kopt_rows_args args) {
    const kopt_rows_seg & sg = args.seg[blockIdx.z];
    const int r = blockIdx.y;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= sg.nrows || i >= sg.ne0) {
        return;
    }
    const int64_t row = sg.ids[r];
    sg.dst[(int64_t) r*sg.ne0 + i] = ((const float *) (sg.src + row*sg.nb1))[i];
}

static bool kopt_run_getrows(ggml_backend_cuda_context & ctx, const kopt_getrows_match & m) {
    // no output may touch any input of the group
    for (int a = 0; a < m.n; ++a) {
        for (int b = 0; b < m.n; ++b) {
            if (!kopt_no_overlap(m.nodes[a], m.nodes[b]->src[0]) || !kopt_no_overlap(m.nodes[a], m.nodes[b]->src[1]) ||
                    (a != b && !kopt_no_overlap(m.nodes[a], m.nodes[b]))) {
                return false;
            }
        }
    }
    kopt_rows_args args = {};
    int max_ne0 = 0;
    int max_rows = 0;
    for (int a = 0; a < m.n; ++a) {
        const ggml_tensor * node = m.nodes[a];
        kopt_rows_seg & sg = args.seg[a];
        sg.src   = (const char *) node->src[0]->data;
        sg.ids   = (const int32_t *) node->src[1]->data;
        sg.dst   = (float *) node->data;
        sg.nb1   = node->src[0]->nb[1];
        sg.ne0   = (int) node->ne[0];
        sg.nrows = (int) node->ne[1];
        max_ne0  = std::max(max_ne0, sg.ne0);
        max_rows = std::max(max_rows, sg.nrows);
    }
    const dim3 block_dims(256, 1, 1);
    const dim3 block_nums((max_ne0 + 255)/256, max_rows, m.n);
    kopt_get_rows_multi_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(args);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------

int ggml_cuda_kopt_try_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (ctx->curr_stream_no != 0) {
        return 0;
    }
    const ggml_op op = cgraph->nodes[i]->op;
    if (op == GGML_OP_SCALE && kopt_hcup_enabled() && kopt_match_hcup(cgraph, i)) {
        const int j = kopt_hcpre_enabled() ? kopt_match_hcpre(cgraph, i) : -1;
        if (j > 0 && ggml_cuda_kopt_smallk_hcup(*ctx, cgraph->nodes[i], cgraph->nodes[i + 2], cgraph->nodes[i + 3], cgraph->nodes[j])) {
            kopt_fuse_log(5, "HCPRE", cgraph, i, j - i);
            return j - i;
        }
        if (ggml_cuda_kopt_smallk_hcup(*ctx, cgraph->nodes[i], cgraph->nodes[i + 2], cgraph->nodes[i + 3])) {
            kopt_fuse_log(4, "HCUP", cgraph, i, 3);
            return 3;
        }
    }
    if (op == GGML_OP_SCALE && kopt_hcsilu_enabled()) {
        kopt_hcsilu_match m;
        if (kopt_match_hcsilu(cgraph, i, m) && kopt_run_hcsilu(*ctx, m)) {
            kopt_fuse_log(0, "HCSILU", cgraph, i, 2);
            return 2;
        }
    }
    if (op == GGML_OP_RMS_NORM && kopt_gnorm_enabled()) {
        kopt_gnorm_match m;
        if (kopt_match_gnorm(cgraph, i, m) && kopt_run_gnorm(*ctx, m)) {
            kopt_fuse_log(1, "GNORM", cgraph, i, m.last - i);
            return m.last - i;
        }
    }
    if (op == GGML_OP_UNARY && kopt_shgate_enabled()) {
        kopt_shgate_match m;
        if (kopt_match_shgate(cgraph, i, m) && kopt_run_shgate(*ctx, m)) {
            kopt_fuse_log(2, "SHGATE", cgraph, i, 2);
            return 2;
        }
    }
    if (op == GGML_OP_GET_ROWS && kopt_getrows_enabled()) {
        kopt_getrows_match m;
        if (kopt_match_getrows(cgraph, i, m) && kopt_run_getrows(*ctx, m)) {
            kopt_fuse_log(3, "GETROWS", cgraph, i, m.last - i);
            return m.last - i;
        }
    }
    return 0;
}

void ggml_cuda_kopt_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!kopt_hcsilu_enabled() && !kopt_gnorm_enabled() && !kopt_shgate_enabled() && !kopt_getrows_enabled() && !kopt_hcup_enabled()) {
        return;
    }
    // every node of the chain and its srcs stay allocated until the chain's last node, so the fused kernel never writes
    // over an input that the unfused schedule had already released
    const auto deps = [&](int start, int last) {
        for (int k = start; k < last; ++k) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[k], cgraph->nodes[last]);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[k]->src[s]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[k]->src[s], cgraph->nodes[last]);
                }
            }
        }
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_op op = cgraph->nodes[i]->op;
        if (op == GGML_OP_SCALE && kopt_hcup_enabled() && kopt_match_hcup(cgraph, i)) {
            const int j = kopt_hcpre_enabled() ? kopt_match_hcpre(cgraph, i) : -1;
            const int last = j > 0 ? j : i + 3;
            deps(i, last);
            i = last;
            continue;
        }
        if (op == GGML_OP_SCALE && kopt_hcsilu_enabled()) {
            kopt_hcsilu_match m;
            if (kopt_match_hcsilu(cgraph, i, m)) {
                deps(i, i + 2);
                i += 2;
                continue;
            }
        }
        if (op == GGML_OP_RMS_NORM && kopt_gnorm_enabled()) {
            kopt_gnorm_match m;
            if (kopt_match_gnorm(cgraph, i, m)) {
                deps(i, m.last);
                i = m.last;
                continue;
            }
        }
        if (op == GGML_OP_UNARY && kopt_shgate_enabled()) {
            kopt_shgate_match m;
            if (kopt_match_shgate(cgraph, i, m)) {
                deps(i, i + 2);
                i += 2;
                continue;
            }
        }
        if (op == GGML_OP_GET_ROWS && kopt_getrows_enabled()) {
            kopt_getrows_match m;
            if (kopt_match_getrows(cgraph, i, m)) {
                deps(i, m.last);
                i = m.last;
                continue;
            }
        }
    }
}
