#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// kopt: the internal op "ggml_internal_lightning_indexer_lim" (q, k, w, lim I32 [2, n_tokens, 1, ns]): the
// lightning indexer with each token's visible range of keys (first, count) in place of the F16 mask (0 on the range,
// -inf elsewhere); 4 heads x 128 only. ggml_cuda_lightning_indexer runs both ops.
bool ggml_cuda_lightning_indexer_lim_supported(const ggml_tensor * op);
