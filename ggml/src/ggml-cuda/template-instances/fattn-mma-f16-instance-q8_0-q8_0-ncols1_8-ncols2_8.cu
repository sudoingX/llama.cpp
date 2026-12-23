// kopt (GGML_CUDA_KOPT_FA_ROWS_DEQ): the MMA kernel reads q8_0 K/V rows in place for the QSA prompt lists
// of Qwen4 (8 tokens per list x GQA 8, head size 256), instead of converting the whole K/V view to f16 first.

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(256, 256, 8, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
