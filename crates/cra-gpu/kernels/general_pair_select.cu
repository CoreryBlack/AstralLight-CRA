// Stable global top-cap selection over factorized ordered pair scores.
// Each block handles one target/slot row. No [T,T] pair grid is materialized.
// Build with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true, no fast math.
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

#define CRA_THREADS 256

__device__ __forceinline__ bool better(float score, int index, float other_score, int other_index) {
    return other_index < 0 || score > other_score || (score == other_score && index < other_index);
}

extern "C" __global__ void cra_general_global_pair_select_fp32(
    const float* left_scores,
    const float* right_scores,
    const int* source_valid,
    int rows,
    int sources,
    int cap,
    int* selected_indices,
    float* selected_scores,
    int* selected_counts,
    int* status) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    __shared__ float best_scores[CRA_THREADS];
    __shared__ int best_indices[CRA_THREADS];
    __shared__ float previous_score;
    __shared__ int previous_index;
    __shared__ int found;

    if (threadIdx.x == 0) {
        selected_counts[row] = 0;
        for (int rank = 0; rank < cap; ++rank) {
            selected_indices[row * cap + rank] = -1;
            selected_scores[row * cap + rank] = 0.0f;
        }
        previous_score = CUDART_INF_F;
        previous_index = -1;
        found = 0;
    }
    __syncthreads();
    const int base = row * sources;
    const int candidates = sources * sources;
    for (int rank = 0; rank < cap; ++rank) {
        float local_score = -CUDART_INF_F;
        int local_index = -1;
        for (int flat = (int)threadIdx.x; flat < candidates; flat += CRA_THREADS) {
            const int left = flat / sources;
            const int right = flat - left * sources;
            if (left == right || !source_valid[base + left] || !source_valid[base + right]) continue;
            const float score = left_scores[base + left] + right_scores[base + right];
            if (!isfinite(score)) {
                atomicExch(&status[row], 1);
                continue;
            }
            if (previous_index >= 0 &&
                !(score < previous_score || (score == previous_score && flat > previous_index))) continue;
            if (better(score, flat, local_score, local_index)) {
                local_score = score;
                local_index = flat;
            }
        }
        best_scores[threadIdx.x] = local_score;
        best_indices[threadIdx.x] = local_index;
        __syncthreads();
        for (int offset = CRA_THREADS / 2; offset > 0; offset >>= 1) {
            if (threadIdx.x < offset &&
                better(best_scores[threadIdx.x + offset], best_indices[threadIdx.x + offset],
                       best_scores[threadIdx.x], best_indices[threadIdx.x])) {
                best_scores[threadIdx.x] = best_scores[threadIdx.x + offset];
                best_indices[threadIdx.x] = best_indices[threadIdx.x + offset];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            found = best_indices[0] >= 0;
            if (found) {
                const int out = row * cap + rank;
                selected_indices[out] = best_indices[0];
                selected_scores[out] = best_scores[0];
                selected_counts[row] = rank + 1;
                previous_score = best_scores[0];
                previous_index = best_indices[0];
            }
        }
        __syncthreads();
        if (!found) break;
    }
}
