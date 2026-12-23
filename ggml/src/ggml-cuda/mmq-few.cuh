#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// kopt, GGML_CUDA_KOPT_SHGLU=1 (off by default): gate MUL_MAT + up MUL_MAT (same src1) + SWIGLU in one launch where both MUL_MATs
// would run as mul_mat_q_few, bitwise equal to the unfused result. check_only: only report whether it applies. false: not taken.
bool ggml_cuda_kopt_mmq_few_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu, bool check_only);
