// kopt: small-K MUL_MAT, see kopt-smallk.cuh.
//
// Stock mul_mat_vec_q on the GENERIC table runs nwarps = 4 (ncols 1..4) or 2 (ncols 5..8) warps per block and splits K
// over them: lane t of warp w reads x block w*bpw + t/lpb (bpw = 32*vdr/qi blocks per warp pass, lpb = qi/vdr lanes per
// block). With K = 256 and Q6_K (lpb 16) only lanes 0..15 of warp 0 have a block, 7/8 of the threads idle and the
// kernel is latency bound (34 us for 1.7 MB at 6 columns on an RTX 3060).
//
// Here a group of G lanes (G = 16 when the whole row fits in 16 lanes, else 32) owns whole rows. Lane t of a group
// does what stock lane t did for each stock warp, in stock warp order (pass v = stock warp v), and the group ends with
// the same xor butterfly. Stock lanes 16..31 hold +0 when the row fits in 16 lanes, so the 32 wide butterfly of the
// stock kernel equals the 16 wide one here. Only valid while every stock warp does at most one K iteration, the host
// checks that and falls back otherwise.

#include "kopt-smallk.cuh"

#include "common-arch.cuh"
#include "common-reduce.cuh"
#include "fusion.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

typedef float (*kopt_vec_dot_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ kopt_vec_dot_t kopt_sk_vec_dot(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q5_K: return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K: return vec_dot_q6_K_q8_1;
        default:             return nullptr;
    }
}

static constexpr __host__ __device__ int kopt_sk_vdr(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0: return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K: return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K: return VDR_Q6_K_Q8_1_MMVQ;
        default:             return 1;
    }
}

static constexpr int kopt_sk_qi(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0: return QI8_0;
        case GGML_TYPE_Q5_K: return QI5_K;
        case GGML_TYPE_Q6_K: return QI6_K;
        default:             return 1;
    }
}

static constexpr int kopt_sk_qk(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0: return QK8_0;
        case GGML_TYPE_Q5_K: return QK_K;
        case GGML_TYPE_Q6_K: return QK_K;
        default:             return 1;
    }
}

#define KOPT_SK_NWARPS 4

// GGML_CUDA_KOPT_SMALLK_RS (default on with the small-K kernel, 0 = the plain per-column version):
// the per-column work of mode 1 without its repeats, bitwise the same results.
static constexpr __host__ __device__ int kopt_sk_pow2(const int n) {
    return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
}

// warp_reduce_sum<group_width> of up to 8 columns at once: the levels of the xor butterfly with its lane pairs, but while a
// lane holds more than one column it adds only the half it keeps (the lane with bit d set keeps the upper half) and sends the
// other half to its partner, so a level costs half as many shuffles as the level before instead of one per column. Each pair
// sum is the one of the butterfly (a + b == b + a), so lane t ends with the bitwise butterfly result of column
// kopt_sk_rs_col(t) in v[0].
template <int P, int group_width>
static __device__ __forceinline__ void kopt_sk_rs_reduce(float (&v)[P], const int t) {
    int d = group_width/2;
#pragma unroll
    for (int cnt = P; cnt > 1; cnt /= 2) {
        const int  half  = cnt/2;
        const bool upper = t & d;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float lo   = v[k];
            const float hi   = v[half + k];
            const float recv = ggml_cuda_shfl_xor(upper ? lo : hi, d, group_width);
            v[k] = (upper ? hi : lo) + recv;
        }
        d /= 2;
    }
#pragma unroll
    for (; d > 0; d /= 2) {
        v[0] += ggml_cuda_shfl_xor(v[0], d, group_width);
    }
}

template <int P, int group_width>
static __device__ __forceinline__ int kopt_sk_rs_col(const int t) {
    int c = 0;
#pragma unroll
    for (int cnt = P, d = group_width/2; cnt > 1; cnt /= 2, d /= 2) {
        c += (t & d) ? cnt/2 : 0;
    }
    return c;
}

// vec_dot_q6_K_q8_1 for all columns of y at once: the x loads and the x unpacking once per row, then per column the y part
// and the arithmetic of vec_dot_q6_K_q8_1_impl_mmvq in its order, accumulated as tmp[c][i] += d*sumf like the stock
// tmp += vec_dot(...), so every value is bitwise the stock one
template <int ncols_dst, int rows_per_group>
static __device__ __forceinline__ void kopt_sk_rs_q6_K(const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int stride_col_y,
        const int kbx, const int iqs, float (&tmp)[ncols_dst][rows_per_group], const int i_row) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;

    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift     = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
    }
    const int8_t * scales = bq6_K->scales + scale_offset;

    int vq[QR6_K][VDR_Q6_K_Q8_1_MMVQ];
    int sc[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        sc[i] = scales[4*i];
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            const int vil = (vl[j] >> (4*i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4*i)) << 4) & 0x30303030;
            vq[i][j] = vil | vih;
        }
    }
    const float d = bq6_K->d;

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const block_q8_1 * bq8_1 = y + c*stride_col_y;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
                const int u = get_int_b4(bq8_1[bq8_offset + 2*i].qs, iqs % QI8_1 + j);
                sumi = ggml_cuda_dp4a(vq[i][j], u, sumi);
                sumi = ggml_cuda_dp4a(0xE0E0E0E0, u, sumi);
            }
            const float d8 = __low2float(bq8_1[bq8_offset + 2*i].ds);
            sumf += d8 * (sumi * sc[i]);
        }
        tmp[c][i_row] += d*sumf;
    }
}

static bool kopt_smallk_rs() {
    static const bool rs = [] {
        const char * v = getenv("GGML_CUDA_KOPT_SMALLK_RS");
        return v == nullptr || atoi(v) != 0;
    }();
    return rs;
}

template <ggml_type type, int ncols_dst, int rows_per_group, int group_width, bool rs = false>
__launch_bounds__(KOPT_SK_NWARPS*WARP_SIZE, 1)
static __global__ void kopt_mmvq_smallk(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        const int nrows_x, const int blocks_per_row_x, const int nwarps_stock,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = kopt_sk_vdr(type);
    constexpr int lpb = qi/vdr;          // lanes per x block
    constexpr int bpw = WARP_SIZE/lpb;   // x blocks of one stock warp pass
    constexpr int groups_per_warp = WARP_SIZE/group_width;
    constexpr kopt_vec_dot_t vec_dot = kopt_sk_vec_dot(type);
    static_assert(group_width == WARP_SIZE || group_width >= lpb, "a group must hold one x block");

    const int lane  = threadIdx.x;
    const int group = lane / group_width;
    const int t     = lane % group_width; // the stock lane this thread stands in for
    const int row0  = ((blockIdx.x*KOPT_SK_NWARPS + threadIdx.y)*groups_per_warp + group)*rows_per_group;

    float tmp[ncols_dst][rows_per_group] = {{0.0f}};

    // pass 0 = stock warp 0, the per-lane partial starts from 0 like the stock one
    {
        const int kbx = t/lpb;
        if (kbx < blocks_per_row_x) {
            const int kqs = vdr*(t % lpb);
            const int kby = kbx*(qk/QK8_1);
            if constexpr (rs && type == GGML_TYPE_Q6_K) {
#pragma unroll
                for (int i = 0; i < rows_per_group; ++i) {
                    if (row0 + i < nrows_x) {
                        kopt_sk_rs_q6_K<ncols_dst, rows_per_group>(vx, vy + kby, stride_col_y, (row0 + i)*stride_row_x + kbx, kqs, tmp, i);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_group; ++i) {
                        if (row0 + i < nrows_x) {
                            tmp[j][i] += vec_dot(vx, &vy[j*stride_col_y + kby], (row0 + i)*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }
    // stock warps 1..nwarps_stock-1: each one's partial, +0 for an idle one, added in stock warp order with no FMA
    // contraction across them (the +0 of an idle warp turns a -0 partial into +0, as in the stock combine)
    for (int v = 1; v < nwarps_stock; ++v) {
        const int  kbx    = v*bpw + t/lpb;
        const bool active = kbx < blocks_per_row_x;
        const int  kqs    = vdr*(t % lpb);
        const int  kby    = kbx*(qk/QK8_1);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_group; ++i) {
                float p = 0.0f;
                if (active && row0 + i < nrows_x) {
                    p += vec_dot(vx, &vy[j*stride_col_y + kby], (row0 + i)*stride_row_x + kbx, kqs);
                }
                tmp[j][i] = __fadd_rn(tmp[j][i], p);
            }
        }
    }
    if constexpr (group_width < WARP_SIZE) {
        // the 32 wide stock butterfly starts by adding lane t + 16, an idle lane holding +0
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_group; ++i) {
                tmp[j][i] = __fadd_rn(tmp[j][i], 0.0f);
            }
        }
    }

    if constexpr (rs) {
        constexpr int P = kopt_sk_pow2(ncols_dst);
        static_assert(P <= group_width, "more columns than lanes");
        float res[rows_per_group];
#pragma unroll
        for (int i = 0; i < rows_per_group; ++i) {
            float v[P];
#pragma unroll
            for (int c = 0; c < P; ++c) {
                v[c] = c < ncols_dst ? tmp[c][i] : 0.0f;
            }
            kopt_sk_rs_reduce<P, group_width>(v, t);
            res[i] = v[0];
        }
        const int col = kopt_sk_rs_col<P, group_width>(t);
        if (t % (group_width/P) == 0 && col < ncols_dst) {
#pragma unroll
            for (int i = 0; i < rows_per_group; ++i) {
                if (row0 + i < nrows_x) {
                    dst[col*stride_col_dst + row0 + i] = res[i];
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_group; ++i) {
                tmp[j][i] = warp_reduce_sum<group_width>(tmp[j][i]);
            }
        }

        if (t == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_group; ++i) {
                    if (row0 + i < nrows_x) {
                        dst[j*stride_col_dst + row0 + i] = tmp[j][i];
                    }
                }
            }
        }
    }
}

// optional input transform of mode 2 (GGML_CUDA_KOPT_HCUP): src1 = silu(view(scale*x + bias)), the hyper-connection mix
// SCALE -> VIEW -> SILU before hc_*_up; the scaled values s = scale*x + bias (all n_raw rows) are written by block 0
struct kopt_sk_pre {
    const float * x;       // [n_raw, ncols], the input of the SCALE
    float       * s_dst;   // [n_raw, ncols], the output of the SCALE
    float         scale;
    float         bias;
    int           n_raw;   // >= K, rows K..n_raw-1 are only scaled
    int           stride_x;
    int           stride_s;
    float       * v_dst;   // debug (CHECK): block 0 also writes silu(s) here, [K, ncols] at stride_v, else nullptr
    int           stride_v;
};

// optional HC_PRE epilogue of the HCUP kernel (GGML_CUDA_KOPT_HCPRE): the gated hc_pre of the matmul result,
// mixed[i, j] = scale*sum_h xn[i, h, j]*sigmoid(gate[i + h*n_embd, j]) as dsv4_hc_pre<gated> computes it; the gate
// itself is not stored (hc_pre is its only reader)
constexpr int KOPT_SK_HC = 4;
struct kopt_sk_post {
    const float * xn;       // [n_embd, KOPT_SK_HC, ncols]
    float       * mixed;    // [n_embd, ncols]
    int           n_embd;
    int           sx1;      // xn stride between streams, floats (sx0 == 1)
    int           sx2;      // xn stride between tokens, floats
    int           sd1;      // mixed stride between tokens, floats (sd0 == 1)
    float         scale;
    bool          gate_out; // debug (CHECK): also store the gates in dst
};

// Mode 2 (GGML_CUDA_KOPT_SMALLK=2): the same per-lane work as kopt_mmvq_smallk with R = 1, but each block first puts
// src1 as q8_1 in shared memory (quantized here from F32, or copied from the q8_1 rows its producer wrote), then loops
// over row chunks (grid = one wave of resident blocks). No separate quantize launch, and the y reads hit shared memory.
// The quantization is the one of quantize_q8_1 (amax over the 32 values of a block, d = amax/127, q = roundf(x/d),
// ds = (d, d*sum(q))) done 4 values per lane: the max and the int sum are exact in any order, so the q8_1 rows are
// bitwise the ones quantize_row_q8_1_cuda writes.
template <ggml_type type, int ncols_dst, int group_width, bool pre = false, bool post = false>
__launch_bounds__(KOPT_SK_NWARPS*WARP_SIZE, 1)
static __global__ void kopt_mmvq_smallk2(
        const void * __restrict__ vx, const float * __restrict__ y_f32, const block_q8_1 * __restrict__ y_q8, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int nwarps_stock,
        const int stride_row_x, const int stride_col_y_f32, const int stride_col_y_q8, const int stride_col_dst,
        const kopt_sk_pre pre_args, const kopt_sk_post post_args) {
    static_assert(!post || pre, "the hc_pre epilogue is only used with the hc input transform");
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = kopt_sk_vdr(type);
    constexpr int lpb = qi/vdr;
    constexpr int bpw = WARP_SIZE/lpb;
    constexpr int groups_per_warp = WARP_SIZE/group_width;
    constexpr int rows_per_chunk  = KOPT_SK_NWARPS*groups_per_warp;
    constexpr int nthreads        = KOPT_SK_NWARPS*WARP_SIZE;
    constexpr kopt_vec_dot_t vec_dot = kopt_sk_vec_dot(type);
    static_assert(group_width == WARP_SIZE || group_width >= lpb, "a group must hold one x block");

    extern __shared__ block_q8_1 kopt_sk_y[]; // [ncols_dst][nb_y]

    const int nb_y             = ncols_x/QK8_1;
    const int blocks_per_row_x = ncols_x/qk;
    const int tid              = threadIdx.y*WARP_SIZE + threadIdx.x;

    if (pre || y_q8 == nullptr) {
        const int nq = ncols_dst*nb_y*8; // 8 lanes per q8_1 block
        for (int base = 0; base < nq; base += nthreads) { // uniform trip count: every lane takes part in the shuffles
            const int  w     = base + tid;
            const bool valid = w < nq;
            const int  b     = w/8;
            const int  l     = w%8;
            const int  j     = b/nb_y;
            const int  ib    = b%nb_y;

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (pre) {
                if (valid) {
                    const float4 xr = *(const float4 *) (pre_args.x + (int64_t) j*pre_args.stride_x + ib*QK8_1 + 4*l);
                    // scale_f32, then op_silu of unary.cu
                    const float4 sv = make_float4(pre_args.scale * xr.x + pre_args.bias, pre_args.scale * xr.y + pre_args.bias,
                                                  pre_args.scale * xr.z + pre_args.bias, pre_args.scale * xr.w + pre_args.bias);
                    if (blockIdx.x == 0) {
                        *(float4 *) (pre_args.s_dst + (int64_t) j*pre_args.stride_s + ib*QK8_1 + 4*l) = sv;
                    }
                    v = make_float4(ggml_cuda_op_silu_single(sv.x), ggml_cuda_op_silu_single(sv.y),
                                    ggml_cuda_op_silu_single(sv.z), ggml_cuda_op_silu_single(sv.w));
                    if (pre_args.v_dst != nullptr && blockIdx.x == 0) {
                        *(float4 *) (pre_args.v_dst + (int64_t) j*pre_args.stride_v + ib*QK8_1 + 4*l) = v;
                    }
                }
            } else {
                if (valid) {
                    v = *(const float4 *) (y_f32 + (int64_t) j*stride_col_y_f32 + ib*QK8_1 + 4*l);
                }
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = warp_reduce_max<8>(amax);

            const float  d  = amax / 127.0f;
            const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
            const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
            const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
            const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

            const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

            if (valid) {
                char4 qv;
                qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                ((char4 *) kopt_sk_y[b].qs)[l] = qv;
                if (l == 0) {
                    kopt_sk_y[b].ds = make_half2(d, d * sum);
                }
            }
        }
        if constexpr (pre) {
            // the rows of s past the silu view
            const int n_tail = pre_args.n_raw - ncols_x;
            if (blockIdx.x == 0) {
                for (int w = tid; w < ncols_dst*n_tail; w += nthreads) {
                    const int j = w / n_tail;
                    const int i = ncols_x + w % n_tail;
                    pre_args.s_dst[(int64_t) j*pre_args.stride_s + i] = pre_args.scale * pre_args.x[(int64_t) j*pre_args.stride_x + i] + pre_args.bias;
                }
            }
        }
    } else {
        const int nw = ncols_dst*nb_y*(sizeof(block_q8_1)/sizeof(int));
        for (int w = tid; w < nw; w += nthreads) {
            const int b  = w/(sizeof(block_q8_1)/sizeof(int));
            const int k  = w%(sizeof(block_q8_1)/sizeof(int));
            const int j  = b/nb_y;
            const int ib = b%nb_y;
            ((int *) &kopt_sk_y[b])[k] = ((const int *) &y_q8[j*stride_col_y_q8 + ib])[k];
        }
    }
    __syncthreads();

    const int lane  = threadIdx.x;
    const int group = lane / group_width;
    const int t     = lane % group_width;
    const int kqs   = vdr*(t % lpb);
    // with the hc_pre epilogue a group owns output element i of mixed and computes the matrix rows i + h*n_embd
    constexpr int nsub    = post ? KOPT_SK_HC : 1;
    const int     nrows_g = post ? post_args.n_embd : nrows_x;
    const int     nchunks = (nrows_g + rows_per_chunk - 1)/rows_per_chunk;

    for (int c = blockIdx.x; c < nchunks; c += gridDim.x) {
        const int  row    = (c*KOPT_SK_NWARPS + threadIdx.y)*groups_per_warp + group;
        const bool row_ok = row < nrows_g;

        float res[nsub][ncols_dst];

#pragma unroll
        for (int h = 0; h < nsub; ++h) {
            const int row_x = post ? row + h*post_args.n_embd : row;

            float tmp[ncols_dst] = {0.0f};

            // stock warp 0
            {
                const int kbx = t/lpb;
                if (kbx < blocks_per_row_x && row_ok) {
                    const int kby = kbx*(qk/QK8_1);
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        tmp[j] += vec_dot(vx, &kopt_sk_y[j*nb_y + kby], row_x*stride_row_x + kbx, kqs);
                    }
                }
            }
            // stock warps 1.., +0 for an idle one
            for (int v = 1; v < nwarps_stock; ++v) {
                const int  kbx    = v*bpw + t/lpb;
                const bool active = kbx < blocks_per_row_x && row_ok;
                const int  kby    = kbx*(qk/QK8_1);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    float p = 0.0f;
                    if (active) {
                        p += vec_dot(vx, &kopt_sk_y[j*nb_y + kby], row_x*stride_row_x + kbx, kqs);
                    }
                    tmp[j] = __fadd_rn(tmp[j], p);
                }
            }
            if constexpr (group_width < WARP_SIZE) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j] = __fadd_rn(tmp[j], 0.0f);
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                res[h][j] = warp_reduce_sum<group_width>(tmp[j]);
            }
        }
        if (t == 0 && row_ok) {
            if constexpr (post) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    // dsv4_hc_pre<gated = true>
                    float sum = 0.0f;
#pragma unroll
                    for (int h = 0; h < KOPT_SK_HC; ++h) {
                        const float xv = post_args.xn[row + h*post_args.sx1 + j*post_args.sx2];
                        const float wv = 1.0f / (1.0f + expf(-res[h][j]));
                        sum += xv * wv;
                    }
                    post_args.mixed[row + j*post_args.sd1] = post_args.scale * sum;
                    if (post_args.gate_out) {
#pragma unroll
                        for (int h = 0; h < KOPT_SK_HC; ++h) {
                            dst[j*stride_col_dst + row + h*post_args.n_embd] = res[h][j];
                        }
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    dst[j*stride_col_dst + row] = res[0][j];
                }
            }
        }
    }
}

template <ggml_type type, int ncols_dst, int group_width, bool pre = false, bool post = false>
static void kopt_smallk2_launch(const void * vx, const float * y_f32, const block_q8_1 * y_q8, float * dst, const int ncols_x,
        const int nrows_x, const int nwarps_stock, const int stride_row_x, const int stride_col_y_f32, const int stride_col_y_q8,
        const int stride_col_dst, const int nsm, cudaStream_t stream, const kopt_sk_pre & pre_args, const kopt_sk_post & post_args) {
    constexpr int groups_per_warp = WARP_SIZE/group_width;
    constexpr int rows_per_chunk  = KOPT_SK_NWARPS*groups_per_warp;
    const size_t smem = (size_t) ncols_dst*(ncols_x/QK8_1)*sizeof(block_q8_1);

    // resident blocks per SM for this instantiation, by K (cached, K <= 512 here)
    static int occ_cache[17] = { 0 };
    const int ib = ncols_x/QK8_1;
    int occ = ib <= 16 ? occ_cache[ib] : 0;
    if (occ == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kopt_mmvq_smallk2<type, ncols_dst, group_width, pre, post>,
            KOPT_SK_NWARPS*WARP_SIZE, smem));
        occ = occ < 1 ? 1 : occ;
        if (ib <= 16) {
            occ_cache[ib] = occ;
        }
    }
    const int nrows_g = post ? post_args.n_embd : nrows_x;
    const int nchunks = (nrows_g + rows_per_chunk - 1)/rows_per_chunk;
    const int nblocks = std::min(nchunks, nsm*occ);

    const dim3 block_dims(WARP_SIZE, KOPT_SK_NWARPS, 1);
    kopt_mmvq_smallk2<type, ncols_dst, group_width, pre, post><<<nblocks, block_dims, smem, stream>>>(
        vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, pre_args, post_args);
}

template <ggml_type type, int group_width, bool pre = false, bool post = false>
static void kopt_smallk2_launch_ncols(const int ncols_dst, const void * vx, const float * y_f32, const block_q8_1 * y_q8, float * dst,
        const int ncols_x, const int nrows_x, const int nwarps_stock, const int stride_row_x, const int stride_col_y_f32,
        const int stride_col_y_q8, const int stride_col_dst, const int nsm, cudaStream_t stream, const kopt_sk_pre & pre_args = {},
        const kopt_sk_post & post_args = {}) {
    switch (ncols_dst) {
        case 1: kopt_smallk2_launch<type, 1, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        case 2: kopt_smallk2_launch<type, 2, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        case 3: kopt_smallk2_launch<type, 3, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        case 4: kopt_smallk2_launch<type, 4, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        case 5: kopt_smallk2_launch<type, 5, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        case 6: kopt_smallk2_launch<type, 6, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        case 7: kopt_smallk2_launch<type, 7, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        case 8: kopt_smallk2_launch<type, 8, group_width, pre, post>(vx, y_f32, y_q8, dst, ncols_x, nrows_x, nwarps_stock, stride_row_x, stride_col_y_f32, stride_col_y_q8, stride_col_dst, nsm, stream, pre_args, post_args); break;
        default: GGML_ABORT("kopt_smallk2: bad ncols");
    }
}

static __global__ void kopt_smallk_compare(const float * a, const float * b, const int nrows, const int ncols, const int stride_col,
        unsigned int * nbad) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nrows*ncols) {
        return;
    }
    const int row = i % nrows;
    const int col = i / nrows;
    const float x = a[col*stride_col + row];
    const float y = b[col*stride_col + row];
    if (__float_as_uint(x) != __float_as_uint(y)) {
        const unsigned int n = atomicAdd(nbad, 1u);
        if (n < 8) {
            printf("kopt_smallk CHECK mismatch row %d col %d: stock %a smallk %a\n", row, col, x, y);
        }
    }
}

static int kopt_smallk_mode() {
    static const int mode = [] {
        const char * v = getenv("GGML_CUDA_KOPT_SMALLK");
        return v ? atoi(v) : 0;
    }();
    return mode;
}

static bool kopt_smallk_check() {
    static const bool check = [] {
        const char * v = getenv("GGML_CUDA_KOPT_SMALLK_CHECK");
        return v && atoi(v) != 0;
    }();
    return check;
}

// rows per lane group, 1, 2 or 4 (tuning switch, default 1: fastest for every shape tried on the RTX 3060)
static int kopt_smallk_rows() {
    static const int rows = [] {
        const char * v = getenv("GGML_CUDA_KOPT_SMALLK_R");
        const int r = v ? atoi(v) : 1;
        return r == 2 || r == 4 ? r : 1;
    }();
    return rows;
}

template <ggml_type type, int ncols_dst, int group_width>
static void kopt_smallk_launch_r(const void * vx, const block_q8_1 * vy, float * dst, const int nrows_x, const int blocks_per_row_x,
        const int nwarps_stock, const int stride_row_x, const int stride_col_y, const int stride_col_dst, cudaStream_t stream) {
    constexpr int groups_per_warp = WARP_SIZE/group_width;
    const dim3 block_dims(WARP_SIZE, KOPT_SK_NWARPS, 1);
    const auto go = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        constexpr int rows_per_block = KOPT_SK_NWARPS*groups_per_warp*R;
        const dim3 block_nums((nrows_x + rows_per_block - 1)/rows_per_block, 1, 1);
        if (R == 1 && kopt_smallk_rs()) {
            kopt_mmvq_smallk<type, ncols_dst, 1, group_width, true><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst);
            return;
        }
        kopt_mmvq_smallk<type, ncols_dst, R, group_width><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst);
    };
    switch (kopt_smallk_rows()) {
        case 2:  go(std::integral_constant<int, 2>{}); break;
        case 4:  go(std::integral_constant<int, 4>{}); break;
        default: go(std::integral_constant<int, 1>{}); break;
    }
}

template <ggml_type type, int group_width>
static void kopt_smallk_launch_ncols(const int ncols_dst, const void * vx, const block_q8_1 * vy, float * dst, const int nrows_x,
        const int blocks_per_row_x, const int nwarps_stock, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    switch (ncols_dst) {
        case 1: kopt_smallk_launch_r<type, 1, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 2: kopt_smallk_launch_r<type, 2, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 3: kopt_smallk_launch_r<type, 3, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 4: kopt_smallk_launch_r<type, 4, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 5: kopt_smallk_launch_r<type, 5, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 6: kopt_smallk_launch_r<type, 6, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 7: kopt_smallk_launch_r<type, 7, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 8: kopt_smallk_launch_r<type, 8, group_width>(vx, vy, dst, nrows_x, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("kopt_smallk: bad ncols_dst");
    }
}

// debug (GGML_CUDA_KOPT_SMALLK_CHECK=1): run the stock kernel into dst and compare bit by bit with the small-K result in
// res (eager runs only, it synchronizes)
static void kopt_smallk_check_against_stock(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const float * res, const int64_t ne00, const int64_t ne01, const int64_t ne11, const int stride_col_dst,
        const ggml_type type, const char * mode) {
    cudaStream_t stream = ctx.stream();
    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, nullptr);
    ggml_cuda_pool_alloc<unsigned int> nbad(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(nbad.get(), 0, sizeof(unsigned int), stream));
    const int n = ne01*ne11;
    kopt_smallk_compare<<<(n + 255)/256, 256, 0, stream>>>((const float *) dst->data, res, ne01, ne11, stride_col_dst, nbad.get());
    unsigned int nbad_h = 0;
    CUDA_CHECK(cudaMemcpyAsync(&nbad_h, nbad.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    static int nreport = 0;
    if (nbad_h != 0 || nreport < 4) {
        ++nreport;
        fprintf(stderr, "kopt_smallk CHECK mode %s %s %s [%lld x %lld] x %lld cols: %u of %d differ\n", mode, dst->name, ggml_type_name(type),
            (long long) ne00, (long long) ne01, (long long) ne11, nbad_h, n);
    }
}

bool ggml_cuda_kopt_smallk_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (kopt_smallk_mode() == 0) {
        return false;
    }
    const ggml_type type = src0->type;
    if (type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q8_0) {
        return false;
    }
    // mode 3 = per shape, from the test-backend-ops perf on the 3060 (us incl. quantize, stock / mode 1 / mode 2):
    // K=256 Q6_K n1 15.6 / 7.0 / 6.0, n2 20.7 / 8.3 / 7.9, n4 29.4 / 11.8 / 12.7, n6 34.3 / 15.3 / 16.6;
    // Q8_0 K=512 n1 4.5 / 4.3 / 3.9, n2 6.0 / 5.8 / 6.5, n4 8.3 / 8.8 / 10.5, n6 9.2 / 11.6 / 14.9
    int mode = kopt_smallk_mode();
    if (mode == 3) {
        const int64_t n = src1->ne[1];
        if (type == GGML_TYPE_Q8_0) {
            if (n >= 3) {
                return false;
            }
            mode = n == 1 ? 2 : 1;
        } else {
            mode = n <= 2 ? 2 : 1;
        }
    }
    // the per-lane split emulated here is the one of the GENERIC MMVQ table (NVIDIA Ampere and later, not GB10 or Orin)
    const int cc   = ggml_cuda_info().devices[ctx.device].cc;
    const int arch = ggml_cuda_highest_compiled_arch(cc);
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || arch < GGML_CUDA_CC_AMPERE || arch == GGML_CUDA_CC_GB10 || arch == GGML_CUDA_CC_ORIN) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].warp_size != WARP_SIZE) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ne11 < 1 || ne11 > 8 || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    // weights only: the stock path clears the padding of compute buffers first
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }

    const int qk  = kopt_sk_qk(type);
    const int qi  = kopt_sk_qi(type);
    const int vdr = kopt_sk_vdr(type);
    const int lpb = qi/vdr;
    const int bpw = WARP_SIZE/lpb;
    if (ne00 % qk != 0) {
        return false;
    }
    const int blocks_per_row_x = ne00/qk;
    // stock nwarps on the GENERIC table: 4 for 1..4 columns, 2 for 5..8
    const int nwarps_stock = ne11 <= 4 ? 4 : 2;
    const int npass = (blocks_per_row_x + bpw - 1)/bpw;
    if (npass > nwarps_stock) {
        return false; // a stock warp would loop over K, its summation order is not emulated
    }
    const int group_width = blocks_per_row_x*lpb <= WARP_SIZE/2 ? WARP_SIZE/2 : WARP_SIZE;
    if (group_width == WARP_SIZE/2 && type == GGML_TYPE_Q8_0) {
        return false; // not instantiated
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_pad = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const int stride_row_x0   = src0->nb[1]/ggml_type_size(type);
    const int stride_col_dst0 = dst->nb[1]/sizeof(float);

    if (mode == 2 && ne00 % QK8_1 == 0 && ne00/QK8_1 <= 16) {
        const block_q8_1 * y_q8 = (const block_q8_1 *) ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
        const bool f32_ok = ((uintptr_t) src1->data % 16) == 0 && (src1->nb[1] % 16) == 0;
        if (y_q8 != nullptr || f32_ok) {
            float * dst2 = (float *) dst->data;
            ggml_cuda_pool_alloc<float> check_buf2(ctx.pool());
            if (kopt_smallk_check()) {
                check_buf2.alloc(ne11*stride_col_dst0);
                dst2 = check_buf2.get();
            }
            const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
            const float * y_f32 = (const float *) src1->data;
            const int stride_col_y_f32 = src1->nb[1]/sizeof(float);
            const int stride_col_y_q8  = ne10_pad/QK8_1;
            switch (type) {
                case GGML_TYPE_Q6_K:
                    if (group_width == WARP_SIZE/2) {
                        kopt_smallk2_launch_ncols<GGML_TYPE_Q6_K, WARP_SIZE/2>(ne11, src0->data, y_f32, y_q8, dst2, ne00, ne01, nwarps_stock, stride_row_x0, stride_col_y_f32, stride_col_y_q8, stride_col_dst0, nsm, stream);
                    } else {
                        kopt_smallk2_launch_ncols<GGML_TYPE_Q6_K, WARP_SIZE>(ne11, src0->data, y_f32, y_q8, dst2, ne00, ne01, nwarps_stock, stride_row_x0, stride_col_y_f32, stride_col_y_q8, stride_col_dst0, nsm, stream);
                    }
                    break;
                case GGML_TYPE_Q5_K:
                    if (group_width == WARP_SIZE/2) {
                        kopt_smallk2_launch_ncols<GGML_TYPE_Q5_K, WARP_SIZE/2>(ne11, src0->data, y_f32, y_q8, dst2, ne00, ne01, nwarps_stock, stride_row_x0, stride_col_y_f32, stride_col_y_q8, stride_col_dst0, nsm, stream);
                    } else {
                        kopt_smallk2_launch_ncols<GGML_TYPE_Q5_K, WARP_SIZE>(ne11, src0->data, y_f32, y_q8, dst2, ne00, ne01, nwarps_stock, stride_row_x0, stride_col_y_f32, stride_col_y_q8, stride_col_dst0, nsm, stream);
                    }
                    break;
                case GGML_TYPE_Q8_0:
                    kopt_smallk2_launch_ncols<GGML_TYPE_Q8_0, WARP_SIZE>(ne11, src0->data, y_f32, y_q8, dst2, ne00, ne01, nwarps_stock, stride_row_x0, stride_col_y_f32, stride_col_y_q8, stride_col_dst0, nsm, stream);
                    break;
                default:
                    GGML_ABORT("kopt_smallk2: bad type");
            }
            CUDA_CHECK(cudaGetLastError());
            if (kopt_smallk_check()) {
                kopt_smallk_check_against_stock(ctx, src0, src1, dst, dst2, ne00, ne01, ne11, stride_col_dst0, type, "2");
            }
            return true;
        }
    }

    // src1 as q8_1, exactly as ggml_cuda_mul_mat_vec_q makes it
    const int64_t ne10        = src1->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne11*ne10_padded*sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1]/sizeof(float);
        const int64_t s12 = src1->nb[2]/sizeof(float);
        const int64_t s13 = src1->nb[3]/sizeof(float);
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, 1, 1, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int stride_row_x   = src0->nb[1]/ggml_type_size(type);
    const int stride_col_y   = ne10_padded/QK8_1;
    const int stride_col_dst = dst->nb[1]/sizeof(float);

    float * dst_d = (float *) dst->data;
    ggml_cuda_pool_alloc<float> check_buf(ctx.pool());
    if (kopt_smallk_check()) {
        check_buf.alloc(ne11*stride_col_dst);
        dst_d = check_buf.get();
    }

    const block_q8_1 * vy = (const block_q8_1 *) src1_q8_1_d;
    switch (type) {
        case GGML_TYPE_Q6_K:
            if (group_width == WARP_SIZE/2) {
                kopt_smallk_launch_ncols<GGML_TYPE_Q6_K, WARP_SIZE/2>(ne11, src0->data, vy, dst_d, ne01, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                kopt_smallk_launch_ncols<GGML_TYPE_Q6_K, WARP_SIZE>(ne11, src0->data, vy, dst_d, ne01, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
            break;
        case GGML_TYPE_Q5_K:
            if (group_width == WARP_SIZE/2) {
                kopt_smallk_launch_ncols<GGML_TYPE_Q5_K, WARP_SIZE/2>(ne11, src0->data, vy, dst_d, ne01, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                kopt_smallk_launch_ncols<GGML_TYPE_Q5_K, WARP_SIZE>(ne11, src0->data, vy, dst_d, ne01, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
            break;
        case GGML_TYPE_Q8_0:
            kopt_smallk_launch_ncols<GGML_TYPE_Q8_0, WARP_SIZE>(ne11, src0->data, vy, dst_d, ne01, blocks_per_row_x, nwarps_stock, stride_row_x, stride_col_y, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("kopt_smallk: bad type");
    }
    CUDA_CHECK(cudaGetLastError());

    if (kopt_smallk_check()) {
        kopt_smallk_check_against_stock(ctx, src0, src1, dst, dst_d, ne00, ne01, ne11, stride_col_dst, type, "1");
    }
    return true;
}

// kopt: the dispatch of ggml_cuda_mul_mat up to its MMVQ branch, for a weight matrix: whether stock runs MMVQ here
#include "dsv4-hc.cuh"
#include "fwht.cuh"
#include "mm.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"

static bool kopt_smallk_stock_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (ggml_cuda_op_mul_mat_use_fwht(dst) || ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if (ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc)) {
        return false;
    }
    if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, src1->ne[1], /*mul_mat_id =*/ false, src1->ne[2]*src1->ne[3])) {
        return false;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id =*/ false)) {
        return false;
    }
    return ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]);
}

bool ggml_cuda_kopt_smallk_hcup(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu, ggml_tensor * mm,
        ggml_tensor * hc_pre) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * x    = scale->src[0];
    if (src1 != silu) {
        return false;
    }
    // GGML_CUDA_KOPT_HCUP_MAXN (default 2): widest batch (src1 columns) the fused kernel takes, wider ones go the unfused
    // way (HCSILU + small-K mode 1 when those are on); the in-kernel quantize pays off at 1-2 columns, at the 6-column
    // verify the fused kernel was slower (kbench mtp5 -0.9% with 8)
    static const int maxn = [] {
        const char * v = getenv("GGML_CUDA_KOPT_HCUP_MAXN");
        return v ? atoi(v) : 2;
    }();
    if (src1->ne[1] > maxn) {
        return false;
    }
    const ggml_type type = src0->type;
    if (type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int cc   = ggml_cuda_info().devices[ctx.device].cc;
    const int arch = ggml_cuda_highest_compiled_arch(cc);
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || arch < GGML_CUDA_CC_AMPERE || arch == GGML_CUDA_CC_GB10 || arch == GGML_CUDA_CC_ORIN) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].warp_size != WARP_SIZE || ctx.curr_stream_no != 0) {
        return false;
    }
    const int64_t K    = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
        return false;
    }
    if (ne11 < 1 || ne11 > 8 || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            x->ne[2] != 1 || x->ne[3] != 1 || scale->ne[2] != 1 || scale->ne[3] != 1) {
        return false;
    }
    if (src1->ne[0] != K || x->ne[1] != ne11 || scale->ne[1] != ne11 || x->ne[0] != scale->ne[0] || scale->ne[0] < K) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(type) || x->nb[0] != sizeof(float) || scale->nb[0] != sizeof(float) || mm->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (K % QK8_1 != 0 || K/QK8_1 > 16 || ((uintptr_t) x->data % 16) != 0 || (x->nb[1] % 16) != 0 ||
            ((uintptr_t) scale->data % 16) != 0 || (scale->nb[1] % 16) != 0) {
        return false;
    }
    if (!kopt_smallk_stock_mmvq(ctx, src0, src1, mm)) {
        return false;
    }
    const int qk  = kopt_sk_qk(type);
    const int qi  = kopt_sk_qi(type);
    const int vdr = kopt_sk_vdr(type);
    const int lpb = qi/vdr;
    const int bpw = WARP_SIZE/lpb;
    if (K % qk != 0) {
        return false;
    }
    const int blocks_per_row_x = K/qk;
    const int nwarps_stock     = ne11 <= 4 ? 4 : 2;
    const int npass            = (blocks_per_row_x + bpw - 1)/bpw;
    if (npass > nwarps_stock) {
        return false;
    }
    const int group_width = blocks_per_row_x*lpb <= WARP_SIZE/2 ? WARP_SIZE/2 : WARP_SIZE;
    if (group_width == WARP_SIZE/2 && type == GGML_TYPE_Q8_0) {
        return false;
    }
    // block 0 writes s while every block reads x: they must not overlap; the matmul result must not touch either
    const auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
    };
    if (!disjoint(scale, x) || !disjoint(mm, x) || !disjoint(mm, scale)) {
        return false;
    }

    kopt_sk_post post = {};
    if (hc_pre != nullptr) {
        // dsv4_hc_pre<gated> over xn [n_embd, 4, ncols] and the matmul result seen as [n_embd, 4, ncols]
        const ggml_tensor * xn   = hc_pre->src[0];
        const ggml_tensor * gate = hc_pre->src[1];
        const int64_t n_embd = xn->ne[0];
        if (hc_pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(hc_pre, 1) == 0 || hc_pre->type != GGML_TYPE_F32 ||
                xn->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32) {
            return false;
        }
        if (xn->ne[1] != KOPT_SK_HC || xn->ne[2] != ne11 || xn->ne[3] != 1 || n_embd*KOPT_SK_HC != ne01 || xn->nb[0] != sizeof(float) ||
                gate->data != mm->data || !ggml_is_contiguous(gate) || !ggml_is_contiguous(mm) || gate->ne[0] != n_embd ||
                gate->ne[1] != KOPT_SK_HC || gate->ne[2] != ne11 || hc_pre->ne[0] != n_embd || hc_pre->ne[1] != ne11 ||
                hc_pre->nb[0] != sizeof(float) || (xn->nb[1] % sizeof(float)) != 0 || (xn->nb[2] % sizeof(float)) != 0) {
            return false;
        }
        if (!disjoint(hc_pre, x) || !disjoint(hc_pre, scale) || !disjoint(hc_pre, xn) || !disjoint(hc_pre, mm)) {
            return false;
        }
        post.xn       = (const float *) xn->data;
        post.mixed    = (float *) hc_pre->data;
        post.n_embd   = (int) n_embd;
        post.sx1      = xn->nb[1]/sizeof(float);
        post.sx2      = xn->nb[2]/sizeof(float);
        post.sd1      = hc_pre->nb[1]/sizeof(float);
        post.scale    = ggml_get_op_params_f32(hc_pre, 0);
        post.gate_out = false;
    }

    cudaStream_t stream = ctx.stream();
    const int stride_row_x   = src0->nb[1]/ggml_type_size(type);
    const int stride_col_dst = mm->nb[1]/sizeof(float);
    const int nsm            = ggml_cuda_info().devices[ctx.device].nsm;

    kopt_sk_pre pre = {};
    pre.x        = (const float *) x->data;
    pre.s_dst    = (float *) scale->data;
    memcpy(&pre.scale, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&pre.bias,  (const float *) scale->op_params + 1, sizeof(float));
    pre.n_raw    = (int) x->ne[0];
    pre.stride_x = x->nb[1]/sizeof(float);
    pre.stride_s = scale->nb[1]/sizeof(float);

    float * dst_d = (float *) mm->data;
    ggml_cuda_pool_alloc<float> check_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> check_mixed(ctx.pool());
    const bool check = kopt_smallk_check() && disjoint(silu, scale) && disjoint(silu, x) && disjoint(silu, mm) &&
                       silu->nb[0] == sizeof(float) && (hc_pre == nullptr || disjoint(silu, hc_pre));
    if (check) {
        check_buf.alloc(ne11*stride_col_dst);
        dst_d        = check_buf.get();
        pre.v_dst    = (float *) silu->data;
        pre.stride_v = silu->nb[1]/sizeof(float);
        if (hc_pre != nullptr) {
            check_mixed.alloc(ne11*post.sd1);
            post.mixed    = check_mixed.get();
            post.gate_out = true;
        }
    }

#define KOPT_HCUP_LAUNCH(TYPE, GW)                                                                                              \
    if (hc_pre != nullptr) {                                                                                                    \
        kopt_smallk2_launch_ncols<TYPE, GW, true, true>(ne11, src0->data, nullptr, nullptr, dst_d, K, ne01, nwarps_stock,       \
            stride_row_x, 0, 0, stride_col_dst, nsm, stream, pre, post);                                                       \
    } else {                                                                                                                    \
        kopt_smallk2_launch_ncols<TYPE, GW, true, false>(ne11, src0->data, nullptr, nullptr, dst_d, K, ne01, nwarps_stock,      \
            stride_row_x, 0, 0, stride_col_dst, nsm, stream, pre, post);                                                       \
    }
    switch (type) {
        case GGML_TYPE_Q6_K:
            if (group_width == WARP_SIZE/2) {
                KOPT_HCUP_LAUNCH(GGML_TYPE_Q6_K, WARP_SIZE/2)
            } else {
                KOPT_HCUP_LAUNCH(GGML_TYPE_Q6_K, WARP_SIZE)
            }
            break;
        case GGML_TYPE_Q5_K:
            if (group_width == WARP_SIZE/2) {
                KOPT_HCUP_LAUNCH(GGML_TYPE_Q5_K, WARP_SIZE/2)
            } else {
                KOPT_HCUP_LAUNCH(GGML_TYPE_Q5_K, WARP_SIZE)
            }
            break;
        case GGML_TYPE_Q8_0:
            KOPT_HCUP_LAUNCH(GGML_TYPE_Q8_0, WARP_SIZE)
            break;
        default:
            GGML_ABORT("kopt_smallk_hcup: bad type");
    }
#undef KOPT_HCUP_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    if (check) {
        kopt_smallk_check_against_stock(ctx, src0, src1, mm, dst_d, K, ne01, ne11, stride_col_dst, type, hc_pre ? "hcpre" : "hcup");
        if (hc_pre != nullptr) {
            // stock hc_pre on the stock gates (now in mm), then compare its output with the epilogue's
            ggml_cuda_op_dsv4_hc_pre(ctx, hc_pre);
            ggml_cuda_pool_alloc<unsigned int> nbad(ctx.pool(), 1);
            CUDA_CHECK(cudaMemsetAsync(nbad.get(), 0, sizeof(unsigned int), stream));
            const int n = post.n_embd*ne11;
            kopt_smallk_compare<<<(n + 255)/256, 256, 0, stream>>>((const float *) hc_pre->data, check_mixed.get(), post.n_embd, ne11,
                post.sd1, nbad.get());
            unsigned int nbad_h = 0;
            CUDA_CHECK(cudaMemcpyAsync(&nbad_h, nbad.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            static int nreport = 0;
            if (nbad_h != 0 || nreport < 4) {
                ++nreport;
                fprintf(stderr, "kopt_smallk CHECK mode hcpre-epilogue %s [%lld x %lld]: %u of %d differ\n", hc_pre->name,
                    (long long) post.n_embd, (long long) ne11, nbad_h, n);
            }
        }
    }
    return true;
}
