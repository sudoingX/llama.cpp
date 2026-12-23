#pragma once

#include "common-context.cuh"

#include "ggml-backend-impl.h"

// kopt: opt-in elementwise fusions for the Qwen4 (qwen4exp) decode graph, each bitwise the
// unfused CUDA result:
//   GGML_CUDA_KOPT_HCSILU=1  SCALE -> VIEW -> SILU of the hyper-connection mix (lo_inject scale, silu of the lo rows)
//   GGML_CUDA_KOPT_GNORM=1   RMS_NORM -> MUL(weight) -> SIGMOID(gate) -> MUL, the GDN gated output norm
//   GGML_CUDA_KOPT_SHGATE=1  SIGMOID([1,T]) -> MUL(broadcast) -> ADD, the shared expert gate and the FFN sum
//   GGML_CUDA_KOPT_GETROWS=1 up to 4 independent F32 GET_ROWS between views/empty nodes in one launch (GDN pending caches)
//   GGML_CUDA_KOPT_HCUP=1    SCALE -> VIEW -> SILU -> MUL_MAT(hc_*_up) in the small-K kernel (kopt-smallk.cu), before HCSILU
//   GGML_CUDA_KOPT_HCPRE=1   with HCUP: also the gated DSV4_HC_PRE that reads the hc_*_up result, as the kernel's epilogue
// Returns the number of nodes after i that the fused kernel covered, 0 if nothing was fused.
int ggml_cuda_kopt_try_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

// graph_optimize: keep the inputs of the fused chains alive until their last node (no allocation over them).
void ggml_cuda_kopt_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
