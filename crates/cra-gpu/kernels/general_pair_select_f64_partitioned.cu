// Experimental exact local-top-cap selector. Build from the repository root:
//   nvcc --ptx --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
//     crates/cra-gpu/kernels/general_pair_select_f64_partitioned.cu \
//     -o general_pair_select_f64_partitioned.ptx
//
// This translation unit includes the default selector so its PTX retains the
// original entrypoint as fallback. The new entrypoint is reached only through
// the separate experimental trusted token and loader; the default loader
// never selects it.
#include "general_pair_select_f64.cu"

#define CRA_PARTITIONED_MAX_CAP 4

extern "C" __global__ void cra_general_global_pair_select_fp64_grouped_partitioned(
    const double* left_scores,
    const double* right_scores,
    const int* source_valid,
    int rows,
    int mask_groups,
    int group_size,
    int sources,
    int cap,
    int* selected_indices,
    double* selected_scores,
    int* selected_counts,
    int* status) {
    const int row = (int)blockIdx.x;
    if (row >= rows || cap > CRA_PARTITIONED_MAX_CAP) return;
    const int group = row / group_size;
    if (group >= mask_groups) {
        if (threadIdx.x == 0) status[row] = 1;
        return;
    }

    __shared__ double local_scores[CRA_THREADS][CRA_PARTITIONED_MAX_CAP];
    __shared__ int local_indices[CRA_THREADS][CRA_PARTITIONED_MAX_CAP];
    __shared__ double best_scores[CRA_THREADS];
    __shared__ int best_indices[CRA_THREADS];
    __shared__ double previous_score;
    __shared__ int previous_index;
    __shared__ int found;

    if (threadIdx.x == 0) {
        selected_counts[row] = 0;
        for (int rank = 0; rank < cap; ++rank) {
            selected_indices[row * cap + rank] = -1;
            selected_scores[row * cap + rank] = 0.0;
        }
        previous_score = CUDART_INF;
        previous_index = -1;
        found = 0;
    }
    __syncthreads();

    const int row_base = row * sources;
    const int valid_base = group * sources;
    const int candidates = sources * sources;
    int local_count = 0;

    // Every lane retains its exact local top-cap under the final ordering
    // (rounded FP64 score descending, then original flat index ascending).
    // A global top-cap item must be in its lane's local top-cap: otherwise at
    // least cap candidates from that same lane precede it globally.
    // Use a wider loop counter: candidates can be close to INT_MAX even
    // though each valid flattened pair index still fits in int.
    for (int64_t flat_wide = (int64_t)threadIdx.x;
         flat_wide < (int64_t)candidates; flat_wide += CRA_THREADS) {
        const int flat = (int)flat_wide;
        const int left = flat / sources;
        const int right = flat - left * sources;
        if (left == right || !source_valid[valid_base + left] ||
            !source_valid[valid_base + right]) continue;

        const double score = left_scores[row_base + left] + right_scores[row_base + right];
        if (!isfinite(score)) {
            atomicExch(&status[row], 1);
            continue;
        }

        int position;
        if (local_count == cap) {
            const int last = cap - 1;
            if (!better(score, flat,
                        local_scores[threadIdx.x][last],
                        local_indices[threadIdx.x][last])) continue;
            position = last;
        } else {
            position = local_count;
            ++local_count;
        }
        while (position > 0 &&
               better(score, flat,
                      local_scores[threadIdx.x][position - 1],
                      local_indices[threadIdx.x][position - 1])) {
            local_scores[threadIdx.x][position] = local_scores[threadIdx.x][position - 1];
            local_indices[threadIdx.x][position] = local_indices[threadIdx.x][position - 1];
            --position;
        }
        local_scores[threadIdx.x][position] = score;
        local_indices[threadIdx.x][position] = flat;
    }

    // Complete all status atomics before the block starts merging its sorted
    // local lists. Each lane has private local_count/local_position registers;
    // all shared-memory accesses below are separated by block-wide barriers.
    __syncthreads();
    int local_position = 0;
    for (int rank = 0; rank < cap; ++rank) {
        const bool has_candidate = local_position < local_count;
        best_scores[threadIdx.x] = has_candidate
            ? local_scores[threadIdx.x][local_position]
            : -CUDART_INF;
        best_indices[threadIdx.x] = has_candidate
            ? local_indices[threadIdx.x][local_position]
            : -1;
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
            }
        }
        __syncthreads();
        if (!found) break;
        if (local_position < local_count &&
            local_indices[threadIdx.x][local_position] == best_indices[0]) {
            ++local_position;
        }
        __syncthreads();
    }
}
