#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxContext = 1024;
constexpr int kMaxWidth = 128;
constexpr int kMaxShortlist = 32;
constexpr int kMaxPairCap = 128;

constexpr int32_t kOk = 0;
constexpr int32_t kBadShape = 1;
constexpr int32_t kBadSegment = 2;
constexpr int32_t kNonfiniteScore = 3;
constexpr int32_t kMissing = -1;
using RankKey = unsigned long long;

// Unsigned order of finite FP32 scores, with both signed zeros tied. Zero is
// reserved for masked/removed positions; all finite scores sort above it.
__device__ __forceinline__ uint32_t ordered_score(uint32_t bits) {
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

__device__ __forceinline__ bool finite_bits(uint32_t bits) {
    return (bits & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ RankKey key_at(uint32_t score, int position) {
    // Descending key means descending score, then increasing prefix index.
    return score == 0 ? 0 : (RankKey(score) << 32) | unsigned(kMaxContext - position);
}

__device__ __forceinline__ int position_of(RankKey key) {
    return kMaxContext - int(uint32_t(key));
}

__device__ __forceinline__ RankKey warp_max(RankKey key) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const RankKey other = __shfl_down_sync(0xffffffffu, key, offset);
        if (other > key) key = other;
    }
    return key;
}

__device__ __forceinline__ RankKey remove_winner(
    RankKey best, RankKey winner, uint32_t* scores, int lane, int row
) {
    if (best != winner) return best;
    // A key identifies one physical position, so only its owner rescans.
    scores[position_of(winner)] = 0;
    best = 0;
    for (int position = lane; position <= row; position += kThreads) {
        const RankKey key = key_at(scores[position], position);
        if (key > best) best = key;
    }
    return best;
}
} // namespace

// Independent ABI (compile to PTX with nvcc --fmad=false --ftz=false, no fast math).
// Launch 1D grid batch*context, 1D blocks of 128, with no dynamic shared memory.
// query/left/right: [batch,context,width], contiguous FP32 projections.
// segments: [batch,context], -1 for padding; nonnegative IDs are sample-local.
// left_indices/right_indices: [batch,context,shortlist]; pairs:
// [batch,context,pair_cap,2]; pair_counts/status: [batch,context]. Indices are
// sample-local positions, not compact prefix ordinals. Unused slots are -1.
// Status: 0 OK (also padding); 1 bad shape/launch; 2 bad segment for this query;
// 3 non-finite legal score. Only addressed rows can report a launch diagnostic;
// the caller checks exact buffer sizes and launch dimensions before submission.
extern "C" __global__ void cra_pair_proposal_fp32(
    const float* query, const float* left, const float* right, const int32_t* segments,
    int32_t batch, int32_t context, int32_t width, int32_t shortlist, int32_t pair_cap,
    int32_t* left_indices, int32_t* right_indices, int32_t* pairs,
    int32_t* pair_counts, int32_t* status
) {
    const int64_t rows = int64_t(batch) * context;
    if (batch <= 0 || context <= 0 || rows > INT32_MAX || blockIdx.x >= rows ||
        blockIdx.y != 0 || blockIdx.z != 0) return;
    const size_t q = blockIdx.x;
    const int lane = threadIdx.x;
    if (context > kMaxContext || width <= 0 || width > kMaxWidth ||
        shortlist <= 0 || shortlist > kMaxShortlist || pair_cap <= 0 || pair_cap > kMaxPairCap ||
        blockDim.x != kThreads || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != rows || gridDim.y != 1 || gridDim.z != 1) {
        if (lane == 0 && threadIdx.y == 0 && threadIdx.z == 0) status[q] = kBadShape;
        return;
    }

    int32_t* out_left = left_indices + q * shortlist;
    int32_t* out_right = right_indices + q * shortlist;
    int32_t* out_pairs = pairs + q * pair_cap * 2;
    if (lane < shortlist) {
        out_left[lane] = kMissing;
        out_right[lane] = kMissing;
    }
    if (lane < pair_cap) {
        out_pairs[2 * lane] = kMissing;
        out_pairs[2 * lane + 1] = kMissing;
    }
    const int32_t segment = segments[q];
    if (lane == 0) {
        pair_counts[q] = 0;
        status[q] = segment < kMissing ? kBadSegment : kOk;
    }
    if (segment < 0) return;

    __shared__ float query_row[kMaxWidth];
    __shared__ uint32_t left_scores[kMaxContext], right_scores[kMaxContext];
    __shared__ RankKey warp_left[kWarps], warp_right[kWarps], winners[2];
    __shared__ int32_t ranked_left[kMaxShortlist], ranked_right[kMaxShortlist];

    if (lane < width) query_row[lane] = query[q * width + lane];
    __syncthreads();

    const int row = int(q % context);
    const size_t sample_start = q - row;
    RankKey best_left = 0, best_right = 0;
    bool nonfinite = false;
    // Each lane owns up to eight positions and visits dimensions in serial
    // order for each score. Only legal indices may touch endpoint projections.
    for (int position = lane; position <= row; position += kThreads) {
        const size_t endpoint = sample_start + position;
        uint32_t score_left = 0, score_right = 0;
        if (segments[endpoint] == segment) {
            const size_t start = endpoint * width;
            float sum_left = 0.0f, sum_right = 0.0f;
            for (int d = 0; d < width; ++d) {
                const float x = query_row[d];
                sum_left = __fadd_rn(sum_left, __fmul_rn(x, left[start + d]));
                sum_right = __fadd_rn(sum_right, __fmul_rn(x, right[start + d]));
            }
            const uint32_t bits_left = __float_as_uint(sum_left);
            const uint32_t bits_right = __float_as_uint(sum_right);
            if (!finite_bits(bits_left) || !finite_bits(bits_right)) {
                nonfinite = true;
            } else {
                score_left = ordered_score(bits_left);
                score_right = ordered_score(bits_right);
            }
        }
        left_scores[position] = score_left;
        right_scores[position] = score_right;
        const RankKey candidate_left = key_at(score_left, position);
        const RankKey candidate_right = key_at(score_right, position);
        if (candidate_left > best_left) best_left = candidate_left;
        if (candidate_right > best_right) best_right = candidate_right;
    }
    if (__syncthreads_or(nonfinite)) {
        if (lane == 0) status[q] = kNonfiniteScore;
        return;
    }

    int count = 0;
    for (; count < shortlist; ++count) {
        const RankKey warp_max_left = warp_max(best_left);
        const RankKey warp_max_right = warp_max(best_right);
        if ((lane % 32) == 0) {
            warp_left[lane / 32] = warp_max_left;
            warp_right[lane / 32] = warp_max_right;
        }
        __syncthreads();
        if (lane == 0) {
            RankKey max_left = 0, max_right = 0;
            for (int w = 0; w < kWarps; ++w) {
                if (warp_left[w] > max_left) max_left = warp_left[w];
                if (warp_right[w] > max_right) max_right = warp_right[w];
            }
            winners[0] = max_left;
            winners[1] = max_right;
        }
        __syncthreads();
        const RankKey winner_left = winners[0], winner_right = winners[1];
        // Both role lists have the same number of legal scores.
        if (winner_left == 0) break;
        if (lane == 0) {
            ranked_left[count] = position_of(winner_left);
            ranked_right[count] = position_of(winner_right);
            out_left[count] = ranked_left[count];
            out_right[count] = ranked_right[count];
        }
        best_left = remove_winner(best_left, winner_left, left_scores, lane, row);
        best_right = remove_winner(best_right, winner_right, right_scores, lane, row);
    }

    if (lane == 0) {
        int n = 0;
        for (int sum = 0; sum < 2 * count - 1 && n < pair_cap; ++sum) {
            const int first = sum >= count ? sum - count + 1 : 0;
            const int last = sum + 1 < count ? sum + 1 : count;
            for (int l = first; l < last && n < pair_cap; ++l) {
                const int32_t i = ranked_left[l], j = ranked_right[sum - l];
                if (i != j) {
                    out_pairs[2 * n] = i;
                    out_pairs[2 * n + 1] = j;
                    ++n;
                }
            }
        }
        pair_counts[q] = n;
    }
}
