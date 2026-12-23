#pragma once

// kopt: the QSA decode path of Qwen4 (lightning indexer, top-k, top_k_rows lists).
// Every switch is opt-in by env and off by default; with none set the stock kernels run.
//   GGML_CUDA_KOPT_LI_DEC=1   lightning indexer for 4 heads x 128 at 1..7 tokens: each key read once for all tokens
//   GGML_CUDA_KOPT_TOPK=1     top-k of 2..64 rows of 1,025..8,192 columns in one launch (where stock runs its radix
//                             path): the QSA top-k of a verify up to a 32K context
//   GGML_CUDA_KOPT_TOPK1=1    the same for one row (the QSA top-k of a 1-token decode)
//   GGML_CUDA_KOPT_TOPKV=1    top-k (k <= 64) of 1..64 rows of more than 8,192 columns, e.g. the draft step and the
//                             sampler over the 248,320 vocab: top-k of 4,096-column chunks, then one merge of the picks
//   GGML_CUDA_KOPT_ROWS=1     top_k_rows (one list per row) with the pick ranks from a bitmap of the picked pools
//   GGML_CUDA_KOPT_QSA_CHECK=1  debug: also run the stock kernel and count the outputs that differ (bitwise, or as sets
//                               for TOP_K); eager graphs only (GGML_CUDA_DISABLE_GRAPHS=1), prints to stderr
// kopt: the QSA selection at 131K-1M keys.
//   GGML_CUDA_KOPT_TOPK_CHUNK_MIB=N  the pool scratch of the selection at depth stays under N MiB at any depth and
//                               ubatch: the radix top-k runs its rows in chunks of at most N MiB of state + histograms
//                               (stock: 64 MiB of histograms, so the pool grows with ubatch x depth), and the grouped
//                               top_k_rows marks (stock: n_groups x n_pick words) run in chunks of groups. Rows and
//                               groups are independent, so every output is the same as stock. 0 / unset = stock.

#include "common-context.cuh"

// each returns true when it ran the op (else the caller runs the stock path)
bool ggml_cuda_kopt_li_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_kopt_topk(ggml_backend_cuda_context & ctx, const float * src, int * dst, int ncols, int64_t nrows, int k);
bool ggml_cuda_kopt_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the scratch cap in bytes, 0 when GGML_CUDA_KOPT_TOPK_CHUNK_MIB is unset (stock)
size_t ggml_cuda_kopt_topk_chunk_bytes();

// debug comparison helpers for the CHECK mode
bool ggml_cuda_kopt_qsa_check();
void ggml_cuda_kopt_check_bits(cudaStream_t stream, const void * a, const void * b, size_t nbytes, const char * what);
void ggml_cuda_kopt_check_sets(cudaStream_t stream, const int * a, const int * b, int64_t nrows, int k, const char * what);
