#pragma once

#include "common-context.cuh"

// kopt: MUL_MAT for quantized weights with a small K (one or two warp passes per row), for example
// the hyper-connection up projections [256 -> 8192] of Qwen4. Opt-in by GGML_CUDA_KOPT_SMALLK=1, off by default.
// Computes the same per-lane partial dot products and the same xor butterfly as mul_mat_vec_q does on the GENERIC
// (Ampere and later) parameter table, so the result is bitwise the result of MMVQ, but every lane of every warp works.
// Returns true if it computed dst, false to let the caller run the stock path.
bool ggml_cuda_kopt_smallk_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// GGML_CUDA_KOPT_HCUP (called from kopt-fuse.cu): MUL_MAT(w, SILU(VIEW(SCALE(x)))) with the scale and silu done while the
// block quantizes its input (small-K mode 2 kernel); writes the SCALE output and the matmul, not the SILU output.
// With hc_pre (GGML_CUDA_KOPT_HCPRE, the gated DSV4_HC_PRE that reads the matmul result) it writes the hc_pre output
// instead of the matmul result. Returns false (and launches nothing) when the shapes or the stock dispatch do not fit.
bool ggml_cuda_kopt_smallk_hcup(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * silu, ggml_tensor * mm,
        ggml_tensor * hc_pre = nullptr);
