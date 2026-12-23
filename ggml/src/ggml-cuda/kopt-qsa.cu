// kopt: opt-in kernels for the QSA decode path of Qwen4, see kopt-qsa.cuh.
// Every kernel here reproduces the stock result exactly: the same float expressions in the same order (the indexer),
// the same selected set under the same tie rule (top-k), the same list entries at the same positions (top_k_rows).

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "fattn-vec-quant.cuh"
#include "kopt-qsa.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

static bool kopt_qsa_env(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && atoi(e) != 0;
}

bool ggml_cuda_kopt_qsa_check() {
    static const bool on = kopt_qsa_env("GGML_CUDA_KOPT_QSA_CHECK");
    return on;
}

// kopt, more switches (GGML_CUDA_KOPT_TOPK_CHUNK_MIB is in kopt-qsa.cuh):
//   GGML_CUDA_KOPT_LI_DEC_Q=1  GGML_CUDA_KOPT_LI_DEC also takes q4_0 / q8_0 keys (the pooled keys read in place from a
//                               quantized index cache, LLAMA_KPOOL_STRIDED), dequantized as the stock vec kernel does
//   GGML_CUDA_KOPT_TOPKQ=1     the QSA top-k at depth (k 65..2,048 of 1..64 rows of 8,193..524,288 columns): chunks of
//                               4,096-16,384 columns keep their own top k, one block per row selects from the candidates;
//                               the stock radix set (ties: lowest columns), picks in column order
//   (the indexer also takes an I32 [2, n_tokens] visible range in place of the F16 mask, internal op
//    "ggml_internal_lightning_indexer_lim", from LLAMA_KOPT_QSA_LIMIT=1: lightning-indexer.cu, LI_DEC and the stock kernels)

// kopt (GGML_CUDA_KOPT_TOPK_CHUNK_MIB), see kopt-qsa.cuh
size_t ggml_cuda_kopt_topk_chunk_bytes() {
    static const size_t bytes = [] {
        const char * e   = getenv("GGML_CUDA_KOPT_TOPK_CHUNK_MIB");
        const long   mib = e != nullptr ? atol(e) : 0;
        return mib > 0 ? (size_t) mib << 20 : (size_t) 0;
    }();
    return bytes;
}

static bool kopt_qsa_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
    return st != cudaStreamCaptureStatusNone;
}

void ggml_cuda_kopt_check_bits(cudaStream_t stream, const void * a, const void * b, size_t nbytes, const char * what) {
    if (kopt_qsa_capturing(stream)) {
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "kopt check: stream is capturing, set GGML_CUDA_DISABLE_GRAPHS=1 to compare\n");
            warned = true;
        }
        return;
    }
    std::vector<uint8_t> ha(nbytes), hb(nbytes);
    CUDA_CHECK(cudaMemcpyAsync(ha.data(), a, nbytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hb.data(), b, nbytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    size_t nw = nbytes/4, ndiff = 0, first = (size_t) -1;
    for (size_t i = 0; i < nw; ++i) {
        if (memcmp(ha.data() + 4*i, hb.data() + 4*i, 4) != 0) {
            if (ndiff == 0) {
                first = i;
            }
            ++ndiff;
        }
    }
    static int n_calls = 0;
    if (ndiff > 0 || n_calls < 3) {
        fprintf(stderr, "kopt check %s: %zu of %zu words differ%s\n", what, ndiff, nw,
                ndiff ? (std::string(", first at ") + std::to_string(first)).c_str() : "");
    }
    ++n_calls;
}

void ggml_cuda_kopt_check_sets(cudaStream_t stream, const int * a, const int * b, int64_t nrows, int k, const char * what) {
    if (kopt_qsa_capturing(stream)) {
        return;
    }
    std::vector<int> ha(nrows*k), hb(nrows*k);
    CUDA_CHECK(cudaMemcpyAsync(ha.data(), a, nrows*k*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hb.data(), b, nrows*k*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int64_t nbad = 0;
    for (int64_t r = 0; r < nrows; ++r) {
        std::sort(ha.begin() + r*k, ha.begin() + (r + 1)*k);
        std::sort(hb.begin() + r*k, hb.begin() + (r + 1)*k);
        nbad += !std::equal(ha.begin() + r*k, ha.begin() + (r + 1)*k, hb.begin() + r*k);
    }
    static int n_calls = 0;
    if (nbad > 0 || n_calls < 3) {
        fprintf(stderr, "kopt check %s: %lld of %lld rows pick a different set (k %d)\n", what, (long long) nbad, (long long) nrows, k);
    }
    ++n_calls;
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_CUDA_KOPT_LI_DEC: lightning indexer, 4 heads x 128, 1..7 tokens (the stock vec kernel's range)
//
// The stock vec kernel scores one token per block row: a warp holds 8 keys, lane l elements 4l..4l+3 of each, and per
// (head, key) it runs acc = 0; acc += q.x*k.x; ... (4 FMAs), the xor butterfly x += shfl_xor(x, 16, 8, 4, 2, 1), then
// lane 0: s = s > 0 ? s : 0; score += s*w[h] for h = 0..3, then dst = score + mask. Here a warp loads its 8 keys once
// and runs that for every token. The butterfly becomes a reduce-scatter over the 32 (key, head) pairs: at each level a
// lane keeps the half of its pairs picked by its lane bit and adds the partner's partial of the same pair, which is the
// butterfly's own pair sum at that level (float addition commutes), so lane l ends with the full sum of pair l; the head
// sums then pass along the 4 lanes of a key in head order (shfl_up) with the same s += relu*w step.

#define KOPT_LI_KPW 8 // keys per warp
#define KOPT_LI_NW  8 // warps per block

template <int OFF>
static __device__ __forceinline__ void kopt_li_rs_level(float * p, const int lane) {
    const bool up = lane & OFF;
#pragma unroll
    for (int i = 0; i < OFF; ++i) {
        const float send = up ? p[i] : p[OFF + i];
        const float keep = up ? p[OFF + i] : p[i];
        p[i] = keep + __shfl_xor_sync(0xFFFFFFFF, send, OFF, 32);
    }
}

// TK adds q4_0 / q8_0 keys (e.g. the pooled half of a q4_0 / q8_0 index cache, read in place), dequantized
// with the stock vec kernel's own function (get_dequantize_V<TK, float, 4>, lane l elements 4l..4l+3), so the floats are
// the stock kernel's; LIM reads the mask as the visible range of each token (I32 [2, n_tokens]: first key, count), the
// stock F16 mask row being 0 on that range and -inf elsewhere, and adds 0.0f / -inf like the stock score + mask
template <int NT, ggml_type TK, bool LIM>
static __global__ void __launch_bounds__(KOPT_LI_NW*32) kopt_li_dec_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const float * __restrict__ W, const char * __restrict__ M,
        float * __restrict__ dst, const int64_t n_kv,
        const size_t nb1, const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3, const int64_t nem3) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int tid      = warp*32 + lane;
    const int i_stream = blockIdx.y;

    __shared__ float4 q_sh[NT][4][32];
    __shared__ float  w_sh[NT][4];

    for (int i = tid; i < NT*4*32; i += KOPT_LI_NW*32) {
        const int t = i / 128;
        const int h = (i / 32) % 4;
        const int l = i % 32;
        q_sh[t][h][l] = *(const float4 *) ((const char *) Q + t*nbq2 + h*nbq1 + i_stream*nbq3 + l*sizeof(float4));
    }
    if (tid < NT*4) {
        w_sh[tid / 4][tid % 4] = ((const float *) ((const char *) W + (tid / 4)*nbw1 + i_stream*nbw3))[tid % 4];
    }

    const int64_t kv0 = (int64_t(blockIdx.x)*KOPT_LI_NW + warp)*KOPT_LI_KPW;

    float4 kr[KOPT_LI_KPW];
#pragma unroll
    for (int m = 0; m < KOPT_LI_KPW; ++m) {
        kr[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (kv0 + m < n_kv) {
            const char * kp = K + (kv0 + m)*nbk2 + i_stream*nbk3;
            if constexpr (TK == GGML_TYPE_F16) {
                const int2 raw = ((const int2 *) kp)[lane];
                const float2 a = __half22float2(*(const half2 *) &raw.x);
                const float2 b = __half22float2(*(const half2 *) &raw.y);
                kr[m] = make_float4(a.x, a.y, b.x, b.y);
            } else if constexpr (TK == GGML_TYPE_F32) {
                kr[m] = ((const float4 *) kp)[lane];
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TK, float, 4>();
                dequantize_k(kp, &kr[m], lane*4);
            }
        }
    }

    __syncthreads();

    if (kv0 >= n_kv) {
        return;
    }

    const int h_l = lane & 3;
    const int m_l = lane >> 2;
    const char * m_base = M + (i_stream % nem3)*nbm3;
    float      * d_base = (float *) ((char *) dst + i_stream*nb3);

#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        float4 q[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            q[h] = q_sh[t][h][lane];
        }

        float p[32];
#pragma unroll
        for (int m = 0; m < KOPT_LI_KPW; ++m) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float acc = 0.0f;
                ggml_cuda_mad(acc, q[h].x, kr[m].x);
                ggml_cuda_mad(acc, q[h].y, kr[m].y);
                ggml_cuda_mad(acc, q[h].z, kr[m].z);
                ggml_cuda_mad(acc, q[h].w, kr[m].w);
                p[m*4 + h] = acc;
            }
        }

        kopt_li_rs_level<16>(p, lane);
        kopt_li_rs_level< 8>(p, lane);
        kopt_li_rs_level< 4>(p, lane);
        kopt_li_rs_level< 2>(p, lane);
        kopt_li_rs_level< 1>(p, lane);

        // lane l holds the dot product of key l/4 with head l%4
        const float sum = p[0] > 0.0f ? p[0] : 0.0f;
        const float w   = w_sh[t][h_l];
        float score = 0.0f;
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float prev = __shfl_up_sync(0xFFFFFFFF, score, 1, 4);
            if (h_l == hh) {
                score  = hh == 0 ? 0.0f : prev;
                score += sum * w;
            }
        }

        if (h_l == 3 && kv0 + m_l < n_kv) {
            const int64_t i_kv = kv0 + m_l;
            float mv;
            if constexpr (LIM) {
                const int32_t * lr = (const int32_t *) (m_base + t*nbm1);
                mv = i_kv >= lr[0] && i_kv < (int64_t) lr[0] + lr[1] ? 0.0f : -INFINITY;
            } else {
                mv = __half2float(((const half *) (m_base + t*nbm1))[i_kv]);
            }
            ((float *) ((char *) d_base + t*nb1))[i_kv] = score + mv;
        }
    }
}

template <ggml_type TK, bool LIM>
static void kopt_li_dec_launch(int n_batch, dim3 grid, dim3 block, cudaStream_t stream,
        const float * q, const char * k, const float * w, const char * m, float * dst, int64_t n_kv,
        size_t nb1, size_t nb3, size_t nbq1, size_t nbq2, size_t nbq3, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3, size_t nbm1, size_t nbm3, int64_t nem3) {
#define KOPT_LI_CASE(NT) case NT: kopt_li_dec_kernel<NT, TK, LIM><<<grid, block, 0, stream>>>(q, k, w, m, dst, n_kv, \
        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3); break;
    switch (n_batch) {
        KOPT_LI_CASE(1)
        KOPT_LI_CASE(2)
        KOPT_LI_CASE(3)
        KOPT_LI_CASE(4)
        KOPT_LI_CASE(5)
        KOPT_LI_CASE(6)
        KOPT_LI_CASE(7)
        default: GGML_ABORT("kopt li_dec: bad n_batch");
    }
#undef KOPT_LI_CASE
}

bool ggml_cuda_kopt_li_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool on = kopt_qsa_env("GGML_CUDA_KOPT_LI_DEC");
    if (!on) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    // an I32 mask is the visible range of each token (ggml_internal_lightning_indexer_lim)
    const bool lim = m->type == GGML_TYPE_I32;
    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || (m->type != GGML_TYPE_F16 && !lim) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // q4_0 / q8_0 keys (the pooled keys read in place from a quantized index cache) with GGML_CUDA_KOPT_LI_DEC_Q
    static const bool on_q = kopt_qsa_env("GGML_CUDA_KOPT_LI_DEC_Q");
    const bool k_quant = k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_Q8_0;
    if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16 && !(k_quant && on_q)) {
        return false;
    }
    if (q->ne[0] != 128 || q->ne[1] != 4 || k->ne[0] != 128 || k->ne[1] != 1) {
        return false;
    }
    const int64_t n_batch = q->ne[2];
    if (n_batch < 1 || n_batch > 7) {
        return false;
    }
    // vector loads: q rows as float4, K rows as float4 (f32) or 4 halves (f16); q4_0 / q8_0 rows go through the
    // stock dequantize (2-byte reads), as in the stock vec kernel
    const size_t ka = k->type == GGML_TYPE_F32 ? 16 : k->type == GGML_TYPE_F16 ? 8 : 2;
    if ((uintptr_t) q->data % 16 != 0 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0 ||
        (uintptr_t) k->data % ka != 0 || k->nb[2] % ka != 0 || k->nb[3] % ka != 0 ||
        q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) || w->nb[0] != sizeof(float) ||
        m->nb[0] != ggml_type_size(m->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (lim && (m->ne[0] < 2 || m->ne[1] != n_batch)) {
        return false;
    }

    const int64_t n_kv     = k->ne[2];
    const int64_t n_stream = q->ne[3];

    const dim3 block(32, KOPT_LI_NW, 1);
    const dim3 grid((n_kv + KOPT_LI_NW*KOPT_LI_KPW - 1) / (KOPT_LI_NW*KOPT_LI_KPW), n_stream, 1);

#define KOPT_LI_TYPE(TK) \
    if (lim) { \
        kopt_li_dec_launch<TK, true>((int) n_batch, grid, block, ctx.stream(), (const float *) q->data, (const char *) k->data, \
                (const float *) w->data, (const char *) m->data, (float *) dst->data, n_kv, \
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3]); \
    } else { \
        kopt_li_dec_launch<TK, false>((int) n_batch, grid, block, ctx.stream(), (const float *) q->data, (const char *) k->data, \
                (const float *) w->data, (const char *) m->data, (float *) dst->data, n_kv, \
                dst->nb[1], dst->nb[3], q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3], m->ne[3]); \
    }
    switch (k->type) {
        case GGML_TYPE_F16:  KOPT_LI_TYPE(GGML_TYPE_F16)  break;
        case GGML_TYPE_F32:  KOPT_LI_TYPE(GGML_TYPE_F32)  break;
        case GGML_TYPE_Q4_0: KOPT_LI_TYPE(GGML_TYPE_Q4_0) break;
        case GGML_TYPE_Q8_0: KOPT_LI_TYPE(GGML_TYPE_Q8_0) break;
        default: GGML_ABORT("kopt li_dec: bad K type");
    }
#undef KOPT_LI_TYPE
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_CUDA_KOPT_TOPK: top-k of 2..64 rows (GGML_CUDA_KOPT_TOPK1: of 1 row) of 1,025..8,192 columns, one block of
// 1,024 threads per row with the keys in registers (the QSA top-k up to a 32K context: 5 rows of n_pool <= 8,192).
// Wider rows stay on the stock radix: one block per row lost to it at 32,768 columns (it spreads a row over 32 blocks).
// GGML_CUDA_KOPT_TOPKV: top-k (k <= 64) of rows of 8,193..262,144 columns (the samplers' top-k over the vocab) in two
// launches: every block of 4,096 columns keeps its own top k, then one block per row picks the top k of the candidates.
// Same ordered-key transform and the same 4 x 8-bit radix select as the stock radix path, so the same threshold key T
// and the same number of ties to take; the set is every key above T plus the lowest-index keys equal to T (the stock
// rule: "the ties fill the last rank slots in column order, the lowest columns win"). A chunk's own top k holds every
// element of the row's set that lies in the chunk, and the candidates stay in column order, so the second select (ties
// by candidate position) gives the row's set. The picks are written in column order (the stock order is the atomic
// order of its gather, unspecified).

static __device__ __forceinline__ uint32_t kopt_topk_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one block selects the top k of its n keys (element i = j*BS + tid, key_of(j) its ordered key) and calls emit(slot, i, key)
// for each selected element, the slots 0..k-1 in element order
template <int BS, int NK, typename KeyOf, typename Emit>
static __device__ __forceinline__ void kopt_topk_block(const int n, const int k, KeyOf key_of, Emit emit) {
    constexpr int NW = BS/32;
    static_assert(BS % 32 == 0 && NW <= 32 && BS >= 256, "block size");

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int nk   = (n + BS - 1) / BS;

    __shared__ int hist[256];
    __shared__ int s_bin;
    __shared__ int s_rank;
    __shared__ int wcnt[2][NW];

    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    int      rank   = k;

#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NK; ++j) {
            if (j < nk) { // uniform
                const int      i      = j*BS + tid;
                const uint32_t key    = key_of(j);
                const bool     active = i < n && (key & pmask) == prefix;
                const int      bin    = active ? (int) ((key >> shift) & 0xFF) : -1;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                const unsigned peers = __match_any_sync(0xFFFFFFFF, bin);
                if (active && __ffs(peers) - 1 == lane) {
                    atomicAdd(&hist[bin], __popc(peers));
                }
#else
                if (active) {
                    atomicAdd(&hist[bin], 1);
                }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            }
        }
        __syncthreads();
        // the bin that holds the rank-th largest candidate, scanning from the top bin down (stock top_k_radix_select)
        if (warp == 0) {
            int c[8];
            int tot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                c[j] = hist[lane*8 + j];
                tot += c[j];
            }
            int suf = tot; // inclusive suffix sum over lanes >= lane
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_down_sync(0xFFFFFFFF, suf, off);
                if (lane + off < 32) {
                    suf += v;
                }
            }
            int a = suf - tot; // candidates in the bins above this lane's 8 bins
            if (a < rank && rank <= a + tot) {
                bool done = false;
#pragma unroll
                for (int j = 7; j >= 0; --j) {
                    if (!done && rank <= a + c[j]) {
                        s_bin  = lane*8 + j;
                        s_rank = rank - a;
                        done   = true;
                    }
                    a += c[j];
                }
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_bin << shift;
        pmask  |= 0xFFu << shift;
        rank    = s_rank;
    }

    // the set in element order: keys above the threshold, and the first `rank` keys equal to it
    const uint32_t T  = prefix;
    const unsigned lt = (1u << lane) - 1;
    int n_out = 0;
    int n_tie = 0;
#pragma unroll
    for (int j = 0; j < NK; ++j) {
        if (j < nk && n_out < k) { // uniform
            const int      i     = j*BS + tid;
            const uint32_t key   = key_of(j);
            const bool     valid = i < n;
            const bool     gt    = valid && key > T;
            const bool     eq    = valid && key == T;

            const unsigned b_eq = __ballot_sync(0xFFFFFFFF, eq);
            if (lane == 0) {
                wcnt[0][warp] = __popc(b_eq);
            }
            __syncthreads();
            int v = lane < NW ? wcnt[0][lane] : 0;
            int incl = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFF, incl, off);
                if (lane >= off) {
                    incl += y;
                }
            }
            const int eq_before = __shfl_sync(0xFFFFFFFF, incl - v, warp);
            const int eq_tile   = __shfl_sync(0xFFFFFFFF, incl, 31);

            const bool sel = gt || (eq && n_tie + eq_before + __popc(b_eq & lt) < rank);
            const unsigned b_sel = __ballot_sync(0xFFFFFFFF, sel);
            if (lane == 0) {
                wcnt[1][warp] = __popc(b_sel);
            }
            __syncthreads();
            v = lane < NW ? wcnt[1][lane] : 0;
            incl = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFF, incl, off);
                if (lane >= off) {
                    incl += y;
                }
            }
            const int sel_before = __shfl_sync(0xFFFFFFFF, incl - v, warp);
            const int sel_tile   = __shfl_sync(0xFFFFFFFF, incl, 31);
            if (sel) {
                emit(n_out + sel_before + __popc(b_sel & lt), i, key);
            }
            n_out += sel_tile;
            n_tie += eq_tile;
            __syncthreads(); // wcnt is rewritten by the next tile
        }
    }
}

#define KOPT_TOPK_BS 1024
#define KOPT_TOPK_NK 8 // keys per thread: rows of up to 8,192 columns

static __global__ void __launch_bounds__(KOPT_TOPK_BS) kopt_topk_kernel(
        const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int NK = KOPT_TOPK_NK;
    const int tid = threadIdx.x;

    const float * x   = src + (size_t) blockIdx.x*ncols;
    int         * out = dst + (size_t) blockIdx.x*k;

    uint32_t key_r[NK];
#pragma unroll
    for (int j = 0; j < NK; ++j) {
        const int i = j*KOPT_TOPK_BS + tid;
        key_r[j] = i < ncols ? kopt_topk_ordered(x[i]) : 0;
    }
    auto key_of = [&](const int j) -> uint32_t {
        return key_r[j];
    };
    auto emit = [&](const int slot, const int i, const uint32_t key) {
        GGML_UNUSED(key);
        out[slot] = i;
    };
    kopt_topk_block<KOPT_TOPK_BS, NK>(ncols, k, key_of, emit);
}

#define KOPT_TOPKV_BS   256
#define KOPT_TOPKV_NK   16
#define KOPT_TOPKV_CH   (KOPT_TOPKV_BS*KOPT_TOPKV_NK) // 4,096 columns per chunk
#define KOPT_TOPKV_MAXK 64
#define KOPT_TOPKV_MAXC 4096 // candidates per row: chunks*k

// launch 1 of TOPKV: block (chunk, row) keeps the top k of its chunk, in column order, as (ordered key, column)
static __global__ void __launch_bounds__(KOPT_TOPKV_BS) kopt_topkv_chunk_kernel(
        const float * __restrict__ src, uint32_t * __restrict__ cand_key, int * __restrict__ cand_col,
        const int ncols, const int k, const int nchunk) {
    const int tid = threadIdx.x;
    const int c0  = blockIdx.x*KOPT_TOPKV_CH;
    const int len = min(KOPT_TOPKV_CH, ncols - c0);
    const int kk  = min(k, len);

    const float * x  = src + (size_t) blockIdx.y*ncols + c0;
    uint32_t    * ck = cand_key + ((size_t) blockIdx.y*nchunk + blockIdx.x)*k;
    int         * cc = cand_col + ((size_t) blockIdx.y*nchunk + blockIdx.x)*k;

    uint32_t key_r[KOPT_TOPKV_NK];
#pragma unroll
    for (int j = 0; j < KOPT_TOPKV_NK; ++j) {
        const int i = j*KOPT_TOPKV_BS + tid;
        key_r[j] = i < len ? kopt_topk_ordered(x[i]) : 0;
    }
    auto key_of = [&](const int j) -> uint32_t {
        return key_r[j];
    };
    auto emit = [&](const int slot, const int i, const uint32_t key) {
        ck[slot] = key;
        cc[slot] = c0 + i;
    };
    kopt_topk_block<KOPT_TOPKV_BS, KOPT_TOPKV_NK>(len, kk, key_of, emit);

    // a short last chunk pads its slots with the lowest key; the pads sit at the end of the candidates, so they lose
    // every tie and are never picked while the row has k columns
    for (int s = kk + tid; s < k; s += KOPT_TOPKV_BS) {
        ck[s] = 0;
        cc[s] = -1;
    }
}

// launch 2 of TOPKV: one block per row picks the top k of its nchunk*k candidates, ties by candidate position
static __global__ void __launch_bounds__(KOPT_TOPK_BS) kopt_topkv_merge_kernel(
        const uint32_t * __restrict__ cand_key, const int * __restrict__ cand_col, int * __restrict__ dst,
        const int n_cand, const int k) {
    const int tid = threadIdx.x;
    const int nk  = (n_cand + KOPT_TOPK_BS - 1) / KOPT_TOPK_BS;

    const uint32_t * ck  = cand_key + (size_t) blockIdx.x*n_cand;
    const int      * cc  = cand_col + (size_t) blockIdx.x*n_cand;
    int            * out = dst      + (size_t) blockIdx.x*k;

    constexpr int NK = KOPT_TOPKV_MAXC/KOPT_TOPK_BS;
    uint32_t key_r[NK];
#pragma unroll
    for (int j = 0; j < NK; ++j) {
        const int i = j*KOPT_TOPK_BS + tid;
        key_r[j] = j < nk && i < n_cand ? ck[i] : 0;
    }
    auto key_of = [&](const int j) -> uint32_t {
        return key_r[j];
    };
    auto emit = [&](const int slot, const int i, const uint32_t key) {
        GGML_UNUSED(key);
        out[slot] = cc[i];
    };
    kopt_topk_block<KOPT_TOPK_BS, NK>(n_cand, k, key_of, emit);
}

// GGML_CUDA_KOPT_TOPKQ: the QSA top-k at depth, k 65..2,048 (the model's 512 pools) of 1..64 rows (a decode or
// verify step) of 8,193..524,288 columns (n_pool at a 32K-1M context), the TOPKV scheme with 1,024-thread blocks: every
// chunk of 4,096 / 8,192 / 16,384 columns keeps its own top k in column order, then one block per row selects the top k
// of the nchunk*k <= 16,384 candidates, ties by candidate position = column order. Same set as the stock radix (the
// argument above), picks in column order.
#define KOPT_TOPKQ_BS 1024

template <int NK>
static __global__ void __launch_bounds__(KOPT_TOPKQ_BS) kopt_topkq_chunk_kernel(
        const float * __restrict__ src, uint32_t * __restrict__ cand_key, int * __restrict__ cand_col,
        const int ncols, const int k, const int nchunk) {
    constexpr int CH = KOPT_TOPKQ_BS*NK;
    const int tid = threadIdx.x;
    const int c0  = blockIdx.x*CH;
    const int len = min(CH, ncols - c0);
    const int kk  = min(k, len);

    const float * x  = src + (size_t) blockIdx.y*ncols + c0;
    uint32_t    * ck = cand_key + ((size_t) blockIdx.y*nchunk + blockIdx.x)*k;
    int         * cc = cand_col + ((size_t) blockIdx.y*nchunk + blockIdx.x)*k;

    uint32_t key_r[NK];
#pragma unroll
    for (int j = 0; j < NK; ++j) {
        const int i = j*KOPT_TOPKQ_BS + tid;
        key_r[j] = i < len ? kopt_topk_ordered(x[i]) : 0;
    }
    auto key_of = [&](const int j) -> uint32_t {
        return key_r[j];
    };
    auto emit = [&](const int slot, const int i, const uint32_t key) {
        ck[slot] = key;
        cc[slot] = c0 + i;
    };
    kopt_topk_block<KOPT_TOPKQ_BS, NK>(len, kk, key_of, emit);

    // as TOPKV: a short last chunk pads its slots with the lowest key at the end of the candidates
    for (int s = kk + tid; s < k; s += KOPT_TOPKQ_BS) {
        ck[s] = 0;
        cc[s] = -1;
    }
}

template <int NK>
static __global__ void __launch_bounds__(KOPT_TOPKQ_BS) kopt_topkq_merge_kernel(
        const uint32_t * __restrict__ cand_key, const int * __restrict__ cand_col, int * __restrict__ dst,
        const int n_cand, const int k) {
    const int tid = threadIdx.x;

    const uint32_t * ck  = cand_key + (size_t) blockIdx.x*n_cand;
    const int      * cc  = cand_col + (size_t) blockIdx.x*n_cand;
    int            * out = dst      + (size_t) blockIdx.x*k;

    uint32_t key_r[NK];
#pragma unroll
    for (int j = 0; j < NK; ++j) {
        const int i = j*KOPT_TOPKQ_BS + tid;
        key_r[j] = i < n_cand ? ck[i] : 0;
    }
    auto key_of = [&](const int j) -> uint32_t {
        return key_r[j];
    };
    auto emit = [&](const int slot, const int i, const uint32_t key) {
        GGML_UNUSED(key);
        out[slot] = cc[i];
    };
    kopt_topk_block<KOPT_TOPKQ_BS, NK>(n_cand, k, key_of, emit);
}

static bool kopt_topkq(ggml_backend_cuda_context & ctx, const float * src, int * dst, int ncols, int64_t nrows, int k) {
    // the smallest chunk that keeps nchunk*k within 8,192 candidates (merge NK 8), else 16,384 columns per chunk and up
    // to 16,384 candidates (merge NK 16)
    int nk = 0;
    for (const int c : { 4, 8, 16 }) {
        if ((int64_t) ((ncols + KOPT_TOPKQ_BS*c - 1) / (KOPT_TOPKQ_BS*c)) * k <= 8192) {
            nk = c;
            break;
        }
    }
    if (nk == 0) {
        nk = 16;
    }
    const int nchunk = (ncols + KOPT_TOPKQ_BS*nk - 1) / (KOPT_TOPKQ_BS*nk);
    const int n_cand = nchunk*k;
    if (n_cand > 16384 || k > KOPT_TOPKQ_BS*nk) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<uint32_t> cand_key(ctx.pool(), (size_t) nrows*n_cand);
    ggml_cuda_pool_alloc<int>      cand_col(ctx.pool(), (size_t) nrows*n_cand);
    const dim3 grid1(nchunk, (unsigned) nrows);
    switch (nk) {
        case 4:  kopt_topkq_chunk_kernel<4> <<<grid1, KOPT_TOPKQ_BS, 0, stream>>>(src, cand_key.get(), cand_col.get(), ncols, k, nchunk); break;
        case 8:  kopt_topkq_chunk_kernel<8> <<<grid1, KOPT_TOPKQ_BS, 0, stream>>>(src, cand_key.get(), cand_col.get(), ncols, k, nchunk); break;
        default: kopt_topkq_chunk_kernel<16><<<grid1, KOPT_TOPKQ_BS, 0, stream>>>(src, cand_key.get(), cand_col.get(), ncols, k, nchunk); break;
    }
    if (n_cand <= 8192) {
        kopt_topkq_merge_kernel<8> <<<(unsigned) nrows, KOPT_TOPKQ_BS, 0, stream>>>(cand_key.get(), cand_col.get(), dst, n_cand, k);
    } else {
        kopt_topkq_merge_kernel<16><<<(unsigned) nrows, KOPT_TOPKQ_BS, 0, stream>>>(cand_key.get(), cand_col.get(), dst, n_cand, k);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_kopt_topk(ggml_backend_cuda_context & ctx, const float * src, int * dst, int ncols, int64_t nrows, int k) {
    static const bool on  = kopt_qsa_env("GGML_CUDA_KOPT_TOPK");
    static const bool on1 = kopt_qsa_env("GGML_CUDA_KOPT_TOPK1");
    static const bool onv = kopt_qsa_env("GGML_CUDA_KOPT_TOPKV");
    static const bool onq = kopt_qsa_env("GGML_CUDA_KOPT_TOPKQ");
    if (k < 1 || k > ncols || nrows < 1 || nrows > 64 || ncols <= 1024) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (ncols <= KOPT_TOPK_NK*KOPT_TOPK_BS) {
        if (!(nrows == 1 ? on1 : on)) {
            return false;
        }
        kopt_topk_kernel<<<(unsigned) nrows, KOPT_TOPK_BS, 0, stream>>>(src, dst, ncols, k);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (onq && k > KOPT_TOPKV_MAXK && k <= 2048 && ncols <= 524288) {
        return kopt_topkq(ctx, src, dst, ncols, nrows, k);
    }
    const int nchunk = (ncols + KOPT_TOPKV_CH - 1) / KOPT_TOPKV_CH;
    if (!onv || k > KOPT_TOPKV_MAXK || nchunk*k > KOPT_TOPKV_MAXC) {
        return false;
    }
    ggml_cuda_pool_alloc<uint32_t> cand_key(ctx.pool(), (size_t) nrows*nchunk*k);
    ggml_cuda_pool_alloc<int>      cand_col(ctx.pool(), (size_t) nrows*nchunk*k);
    kopt_topkv_chunk_kernel<<<dim3(nchunk, (unsigned) nrows), KOPT_TOPKV_BS, 0, stream>>>(
            src, cand_key.get(), cand_col.get(), ncols, k, nchunk);
    kopt_topkv_merge_kernel<<<(unsigned) nrows, KOPT_TOPK_BS, 0, stream>>>(cand_key.get(), cand_col.get(), dst, nchunk*k, k);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_CUDA_KOPT_ROWS: ggml_internal_top_k_rows with one list per row (n_group 1). Stock gives entry e < n_top*n_blk of
// row i1 to pick k = e/n_blk and writes it at rank(k)*n_blk + e%n_blk, where rank(k) counts the picks below picks[k]
// (ties by pick order), with an O(n_top) loop per entry. With distinct picks inside [0, n_pick) the rank is the number
// of picked pools below the pick, read here from a bitmap of the picked pools and its prefix counts; other rows (a
// duplicate or an out of range pick) take the stock loop in the same kernel. Extra cells and the padding as stock.

#define KOPT_ROWS_BS        1024
#define KOPT_ROWS_MAX_WORDS 1024 // n_pick <= 32,768
#define KOPT_ROWS_MAX_TOP   4096

template <typename T>
static __device__ __forceinline__ void kopt_rows_store(T * dst, const int64_t d, const int32_t c) {
    if constexpr (std::is_same_v<T, int32_t>) {
        dst[d] = c;
    } else {
        dst[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
    }
}

template <typename T>
static __global__ void __launch_bounds__(KOPT_ROWS_BS) kopt_top_k_rows_kernel(
        const int32_t * __restrict__ top_k, const float * __restrict__ score, const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra, T * __restrict__ dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    __shared__ uint32_t bm[KOPT_ROWS_MAX_WORDS];
    __shared__ int      pre[KOPT_ROWS_MAX_WORDS];
    __shared__ int      wsum[KOPT_ROWS_BS/32];
    __shared__ int32_t  picks[KOPT_ROWS_MAX_TOP];
    __shared__ int      slow;

    const int nw = (int) ((n_pick + 31) / 32);
    for (int i = tid; i < nw; i += KOPT_ROWS_BS) {
        bm[i] = 0;
    }
    if (tid == 0) {
        slow = 0;
    }
    __syncthreads();
    for (int64_t j = tid; j < n_top; j += KOPT_ROWS_BS) {
        const int32_t p = top_k_row[j*sk0];
        picks[j] = p;
        if (p < 0 || p >= n_pick) {
            slow = 1;
        } else {
            const uint32_t bit = 1u << (p & 31);
            if (atomicOr(&bm[p >> 5], bit) & bit) {
                slow = 1; // a duplicate pick: stock ranks the copies by pick order
            }
        }
    }
    __syncthreads();

    const int64_t n_list = n_top*n_blk;

    if (!slow) {
        // exclusive prefix counts of the bitmap words, one word per thread (nw <= KOPT_ROWS_BS)
        const int v = tid < nw ? __popc(bm[tid]) : 0;
        int incl = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFF, incl, off);
            if (lane >= off) {
                incl += y;
            }
        }
        if (lane == 31) {
            wsum[warp] = incl;
        }
        __syncthreads();
        if (warp == 0) {
            const int s = wsum[lane];
            int si = s;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFF, si, off);
                if (lane >= off) {
                    si += y;
                }
            }
            wsum[lane] = si - s;
        }
        __syncthreads();
        if (tid < nw) {
            pre[tid] = wsum[warp] + incl - v;
        }
        __syncthreads();

        for (int64_t j = tid; j < n_top; j += KOPT_ROWS_BS) {
            const int32_t p = picks[j];
            const int64_t r = pre[p >> 5] + __popc(bm[p >> 5] & ((1u << (p & 31)) - 1u));
            bool live = true;
            if (score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            for (int64_t b = 0; b < n_blk; ++b) {
                int32_t c = live ? (blocks ? blocks[b*sb0 + p*sb1] : p) : -1;
                if (c < 0 || c >= n_kv) {
                    c = -1;
                }
                if (r*n_blk + b < n_res) {
                    kopt_rows_store(dst_row, r*n_blk + b, c);
                }
            }
        }
    } else {
        for (int64_t e = tid; e < n_list && e < n_res; e += KOPT_ROWS_BS) {
            const int64_t kk = e / n_blk;
            const int32_t p  = picks[kk];
            int64_t r = 0;
            for (int64_t j = 0; j < n_top; ++j) {
                r += picks[j] < p || (picks[j] == p && j < kk);
            }
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            int32_t c = live ? (blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p) : -1;
            if (c < 0 || c >= n_kv) {
                c = -1;
            }
            kopt_rows_store(dst_row, r*n_blk + e % n_blk, c);
        }
    }

    for (int64_t e = n_list + tid; e < n_res; e += KOPT_ROWS_BS) {
        int32_t c = -1;
        if (e < n_list + n_extra) {
            c = extra[(e - n_list)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }
        kopt_rows_store(dst_row, e, c);
    }
}

template <typename T>
static void kopt_top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv   = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res  = dst->ne[0];
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    kopt_top_k_rows_kernel<T><<<(unsigned) ggml_nrows(dst), KOPT_ROWS_BS, 0, ctx.stream()>>>(
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_kopt_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool on = kopt_qsa_env("GGML_CUDA_KOPT_ROWS");
    if (!on) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        return false; // the grouped lists keep the stock kernel
    }
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const int32_t n_kv   = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    if (top_k->ne[0] > KOPT_ROWS_MAX_TOP || n_pick > 32*(int64_t) KOPT_ROWS_MAX_WORDS || ggml_nrows(dst) > INT_MAX) {
        return false;
    }
    switch (dst->type) {
        case GGML_TYPE_I32: kopt_top_k_rows_cuda<int32_t>(ctx, dst); return true;
        case GGML_TYPE_F16: kopt_top_k_rows_cuda<half>(ctx, dst);    return true;
        case GGML_TYPE_F32: kopt_top_k_rows_cuda<float>(ctx, dst);   return true;
        default:            return false;
    }
}
