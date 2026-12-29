#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 128;
constexpr int kBadShape = 1;
constexpr int kBadLedger = 2;
constexpr int kNonfinite = 3;

__device__ __forceinline__ bool finite_fp32(float value) {
    return (__float_as_uint(value) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float negative_infinity() {
    return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ bool pack_output_safe(int rows, int dv, int j, int cap) {
    if (rows <= 0 || dv <= 0 || dv > INT32_MAX / 2 || j <= 0 ||
        j > INT32_MAX - 2 * dv || cap <= 0) {
        return false;
    }
    const uint64_t feature_width = uint64_t(2) * uint64_t(dv) + uint64_t(j);
    const uint64_t row_features = uint64_t(cap) * feature_width;
    return row_features != 0 && uint64_t(rows) <= UINT64_MAX / row_features;
}

__device__ __forceinline__ bool pack_extents_safe(
    int rows, int context, int dv, int j, int cap
) {
    return context > 0 && rows % context == 0 &&
           pack_output_safe(rows, dv, j, cap);
}

__device__ __forceinline__ bool dual_output_safe(
    int rows, int context, int dv, int cap
) {
    return rows > 0 && context > 0 && dv > 0 && cap > 0;
}

__device__ __forceinline__ bool dual_extents_safe(
    int rows, int context, int dk, int dv, int cap
) {
    if (!dual_output_safe(rows, context, dv, cap) || rows % context != 0 || dk <= 0) {
        return false;
    }
    const uint64_t pair_values = uint64_t(cap) * uint64_t(dv);
    return pair_values != 0 && uint64_t(rows) <= UINT64_MAX / pair_values;
}

__device__ __forceinline__ void clear_pack_row(
    size_t row, int cap, int feature_width, float* features, float* scores,
    int* status, int status_value
) {
    const size_t feature_count = size_t(cap) * size_t(feature_width);
    const size_t feature_base = row * feature_count;
    for (size_t i = threadIdx.x; i < feature_count; i += kThreads) {
        features[feature_base + i] = 0.0f;
    }
    const size_t score_base = row * size_t(cap);
    for (size_t i = threadIdx.x; i < size_t(cap); i += kThreads) {
        scores[score_base + i] = 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0) status[row] = status_value;
    __syncthreads();
}

__device__ __forceinline__ void clear_pack_row_serial(
    size_t row, int cap, int feature_width, float* features, float* scores,
    int* status, int status_value
) {
    const size_t feature_count = size_t(cap) * size_t(feature_width);
    const size_t feature_base = row * feature_count;
    for (size_t i = 0; i < feature_count; ++i) features[feature_base + i] = 0.0f;
    const size_t score_base = row * size_t(cap);
    for (size_t i = 0; i < size_t(cap); ++i) scores[score_base + i] = 0.0f;
    status[row] = status_value;
}

__device__ __forceinline__ void clear_dual_row(
    size_t row, int context, int cap, int dv, float* position,
    float* relation, float* gate, float* mixed, int* status, int status_value
) {
    const size_t position_base = row * size_t(context);
    for (size_t i = threadIdx.x; i < size_t(context); i += kThreads) {
        position[position_base + i] = 0.0f;
    }
    const size_t relation_base = row * size_t(cap);
    for (size_t i = threadIdx.x; i < size_t(cap); i += kThreads) {
        relation[relation_base + i] = 0.0f;
    }
    const size_t mixed_base = row * size_t(dv);
    for (size_t i = threadIdx.x; i < size_t(dv); i += kThreads) {
        mixed[mixed_base + i] = 0.0f;
    }
    if (threadIdx.x == 0) gate[row] = 0.0f;
    __syncthreads();
    if (threadIdx.x == 0) status[row] = status_value;
    __syncthreads();
}

__device__ __forceinline__ void clear_dual_row_serial(
    size_t row, int context, int cap, int dv, float* position,
    float* relation, float* gate, float* mixed, int* status, int status_value
) {
    const size_t position_base = row * size_t(context);
    for (size_t i = 0; i < size_t(context); ++i) position[position_base + i] = 0.0f;
    const size_t relation_base = row * size_t(cap);
    for (size_t i = 0; i < size_t(cap); ++i) relation[relation_base + i] = 0.0f;
    const size_t mixed_base = row * size_t(dv);
    for (size_t i = 0; i < size_t(dv); ++i) mixed[mixed_base + i] = 0.0f;
    gate[row] = 0.0f;
    status[row] = status_value;
}

__device__ __forceinline__ float fixed_sum(float value, float* reduction) {
    const int lane = threadIdx.x;
    reduction[lane] = value;
    __syncthreads();
    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            reduction[lane] = __fadd_rn(reduction[lane], reduction[lane + offset]);
        }
        __syncthreads();
    }
    const float result = reduction[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float fixed_max(float value, float* reduction) {
    const int lane = threadIdx.x;
    reduction[lane] = value;
    __syncthreads();
    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            const float other = reduction[lane + offset];
            if (other > reduction[lane]) reduction[lane] = other;
        }
        __syncthreads();
    }
    const float result = reduction[0];
    __syncthreads();
    return result;
}

// `logits` may contain -infinity only for masked positions. Active logits must
// already have passed finite checks. The output array is fully written.
__device__ __forceinline__ bool softmax_from_scores(
    float* logits, int count, float* weights, size_t weight_base,
    float* reduction
) {
    float local_max = negative_infinity();
    for (size_t i = threadIdx.x; i < size_t(count); i += kThreads) {
        const float score = logits[i];
        if (finite_fp32(score) && score > local_max) local_max = score;
    }
    const float maximum = fixed_max(local_max, reduction);

    bool bad = !finite_fp32(maximum);
    float local_sum = 0.0f;
    for (size_t i = threadIdx.x; i < size_t(count); i += kThreads) {
        const float score = logits[i];
        float exponential = 0.0f;
        if (finite_fp32(score)) {
            const float difference = __fsub_rn(score, maximum);
            exponential = finite_fp32(difference) ? expf(difference) : 0.0f;
            bad |= !finite_fp32(difference) || !finite_fp32(exponential);
        }
        logits[i] = exponential;
        local_sum = __fadd_rn(local_sum, exponential);
    }
    if (__syncthreads_or(bad)) return false;

    const float denominator = fixed_sum(local_sum, reduction);
    if (!finite_fp32(denominator) || denominator <= 0.0f) return false;
    bad = false;
    for (size_t i = threadIdx.x; i < size_t(count); i += kThreads) {
        const float probability = __fdiv_rn(logits[i], denominator);
        bad |= !finite_fp32(probability);
        weights[weight_base + i] = finite_fp32(probability) ? probability : 0.0f;
    }
    return __syncthreads_or(bad) == 0;
}

__device__ __forceinline__ float stable_sigmoid(float value) {
    if (value >= 0.0f) {
        const float e = expf(-value);
        return __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
    }
    const float e = expf(value);
    return __fdiv_rn(e, __fadd_rn(1.0f, e));
}
} // namespace

// Strict FP32 build: nvcc --fmad=false --ftz=false --prec-div=true
// --prec-sqrt=true, without --use_fast_math. Contiguous layouts:
// relation_q/left/right [rows,j], v [rows,dv], segments [rows], pairs
// [rows,cap,2], counts/proposal_status [rows], features [rows,cap,2*dv+j],
// scores [rows,cap]. Pair endpoints are sample-local context indices. Launch
// exactly one 128-thread CTA per row. Ordered features are [Vleft,Vright,L*R];
// the final j features are the relation product used for the score dot, scaled
// by sqrt(j). All active pair indices and segments are validated before any
// endpoint projection is loaded.
extern "C" __global__ void cra_pack_relation_fp32(
    const float* relation_q, const float* left, const float* right, const float* v,
    const int* pairs, const int* counts, const int* proposal_status,
    const int* segments, int rows, int context, int dv, int j, int cap,
    float* features, float* scores, int* status
) {
    if (blockIdx.y != 0 || blockIdx.z != 0 || rows <= 0 || blockIdx.x >= uint32_t(rows)) return;
    const size_t row = blockIdx.x;
    const bool outputs_safe = pack_output_safe(rows, dv, j, cap);
    const bool extents_ok = pack_extents_safe(rows, context, dv, j, cap);
    if (blockDim.x != kThreads || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != uint32_t(rows) || gridDim.y != 1 || gridDim.z != 1) {
        if (threadIdx.x == 0 && outputs_safe) {
            clear_pack_row_serial(row, cap, 2 * dv + j, features, scores, status, kBadShape);
        } else if (threadIdx.x == 0) {
            status[row] = kBadShape;
        }
        return;
    }
    if (!extents_ok) {
        if (outputs_safe) clear_pack_row(row, cap, 2 * dv + j, features, scores, status, kBadShape);
        else if (threadIdx.x == 0) status[row] = kBadShape;
        return;
    }

    const int feature_width = 2 * dv + j;
    clear_pack_row(row, cap, feature_width, features, scores, status, 0);

    const int segment = segments[row];
    const int count = counts[row];
    const int proposal = proposal_status[row];
    const int row_position = int(row % size_t(context));
    const size_t sample_start = row - size_t(row_position);
    bool bad_ledger = segment < -1 || count < 0 || count > cap || proposal != 0;
    if (segment == -1 && count != 0) bad_ledger = true;

    for (size_t slot = threadIdx.x; slot < size_t(cap); slot += kThreads) {
        const size_t pair_offset = (row * size_t(cap) + slot) * 2;
        const int left_index = pairs[pair_offset];
        const int right_index = pairs[pair_offset + 1];
        if (slot >= size_t(count)) {
            bad_ledger |= left_index != -1 || right_index != -1;
            continue;
        }
        if (segment < 0 || left_index < 0 || right_index < 0 ||
            left_index >= context || right_index >= context ||
            left_index > row_position || right_index > row_position ||
            left_index == right_index) {
            bad_ledger = true;
            continue;
        }
        const int left_segment = segments[sample_start + size_t(left_index)];
        const int right_segment = segments[sample_start + size_t(right_index)];
        if (left_segment != segment || right_segment != segment) bad_ledger = true;
        for (size_t earlier = 0; earlier < slot; ++earlier) {
            const size_t earlier_offset = (row * size_t(cap) + earlier) * 2;
            if (pairs[earlier_offset] == left_index &&
                pairs[earlier_offset + 1] == right_index) {
                bad_ledger = true;
            }
        }
    }
    if (__syncthreads_or(bad_ledger)) {
        clear_pack_row(row, cap, feature_width, features, scores, status, kBadLedger);
        return;
    }
    if (count == 0) return;

    const size_t feature_base = row * size_t(cap) * size_t(feature_width);
    bool bad_value = false;
    const size_t active_features = size_t(count) * size_t(feature_width);
    for (size_t index = threadIdx.x; index < active_features; index += kThreads) {
        const int slot = int(index / size_t(feature_width));
        const int component = int(index % size_t(feature_width));
        const int dimension = component < 2 * dv ? component % dv : component - 2 * dv;
        const size_t pair_offset = (row * size_t(cap) + size_t(slot)) * 2;
        const size_t left_row = sample_start + size_t(pairs[pair_offset]);
        const size_t right_row = sample_start + size_t(pairs[pair_offset + 1]);
        float value = 0.0f;
        if (component < dv) {
            value = v[left_row * size_t(dv) + size_t(dimension)];
            bad_value |= !finite_fp32(value);
        } else if (component < 2 * dv) {
            value = v[right_row * size_t(dv) + size_t(dimension)];
            bad_value |= !finite_fp32(value);
        } else {
            const float l = left[left_row * size_t(j) + size_t(dimension)];
            const float r = right[right_row * size_t(j) + size_t(dimension)];
            value = __fmul_rn(l, r);
            bad_value |= !finite_fp32(l) || !finite_fp32(r) || !finite_fp32(value);
        }
        features[feature_base + index] = finite_fp32(value) ? value : 0.0f;
    }
    if (__syncthreads_or(bad_value)) {
        clear_pack_row(row, cap, feature_width, features, scores, status, kNonfinite);
        return;
    }

    bool bad_query = false;
    for (int dimension = threadIdx.x; dimension < j; dimension += kThreads) {
        bad_query |= !finite_fp32(relation_q[row * size_t(j) + size_t(dimension)]);
    }
    if (__syncthreads_or(bad_query)) {
        clear_pack_row(row, cap, feature_width, features, scores, status, kNonfinite);
        return;
    }

    const float scale = __fsqrt_rn(float(j));
    bool bad_score = !finite_fp32(scale) || scale <= 0.0f;
    const size_t score_base = row * size_t(cap);
    for (size_t slot = threadIdx.x; slot < size_t(count); slot += kThreads) {
        float dot = 0.0f;
        const size_t pair_feature_base = feature_base + slot * size_t(feature_width);
        for (int dimension = 0; dimension < j; ++dimension) {
            const float query = relation_q[row * size_t(j) + size_t(dimension)];
            const float feature = features[pair_feature_base + size_t(2 * dv + dimension)];
            dot = __fadd_rn(dot, __fmul_rn(query, feature));
        }
        const float score = __fdiv_rn(dot, scale);
        bad_score |= !finite_fp32(dot) || !finite_fp32(score);
        scores[score_base + slot] = finite_fp32(score) ? score : 0.0f;
    }
    if (__syncthreads_or(bad_score)) {
        clear_pack_row(row, cap, feature_width, features, scores, status, kNonfinite);
    }
}

// Strict FP32 build and launch contract match cra_pack_relation_fp32. Contiguous
// layouts: q/k [rows,dk], v [rows,dv], segments/counts/pack_status/gate_logits
// [rows], relation_scores [rows,cap], projected_values [rows,cap,dv], position
// [rows,context], relation [rows,cap], gate [rows], mixed [rows,dv]. Launch one
// 128-thread CTA per row with dynamic shared bytes sizeof(float)*(context+cap).
// Score scratch is O(context+cap) per CTA; the two softmaxes use fixed 128-lane
// reductions. Position scores include only causal positions in the same segment.
extern "C" __global__ void cra_dual_read_fp32(
    const float* q, const float* k, const float* v, const int* segments,
    const int* counts, const int* pack_status, const float* relation_scores,
    const float* projected_values, const float* gate_logits,
    int rows, int context, int dk, int dv, int cap,
    float* position, float* relation, float* gate, float* mixed, int* status
) {
    if (blockIdx.y != 0 || blockIdx.z != 0 || rows <= 0 || blockIdx.x >= uint32_t(rows)) return;
    const size_t row = blockIdx.x;
    const bool outputs_safe = dual_output_safe(rows, context, dv, cap);
    const bool extents_ok = dual_extents_safe(rows, context, dk, dv, cap);
    if (blockDim.x != kThreads || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != uint32_t(rows) || gridDim.y != 1 || gridDim.z != 1) {
        if (threadIdx.x == 0 && outputs_safe) {
            clear_dual_row_serial(row, context, cap, dv, position, relation, gate, mixed,
                                  status, kBadShape);
        } else if (threadIdx.x == 0) {
            status[row] = kBadShape;
        }
        return;
    }
    if (!extents_ok) {
        if (outputs_safe) {
            clear_dual_row(row, context, cap, dv, position, relation, gate, mixed,
                           status, kBadShape);
        } else if (threadIdx.x == 0) {
            status[row] = kBadShape;
        }
        return;
    }

    clear_dual_row(row, context, cap, dv, position, relation, gate, mixed, status, 0);

    const int segment = segments[row];
    const int count = counts[row];
    const int packed = pack_status[row];
    if (segment < -1 || count < 0 || count > cap || packed != 0 ||
        (segment == -1 && count != 0)) {
        clear_dual_row(row, context, cap, dv, position, relation, gate, mixed,
                       status, kBadLedger);
        return;
    }
    if (segment == -1) return;

    extern __shared__ float score_scratch[];
    __shared__ float reduction[kThreads];
    __shared__ float shared_gate;
    float* position_scores = score_scratch;
    float* relation_score_scratch = score_scratch + context;

    const int row_position = int(row % size_t(context));
    const size_t sample_start = row - size_t(row_position);
    const float position_scale = __fsqrt_rn(float(dk));
    bool bad_score = !finite_fp32(position_scale) || position_scale <= 0.0f;
    const size_t q_base = row * size_t(dk);
    for (size_t p = threadIdx.x; p < size_t(context); p += kThreads) {
        if (p > size_t(row_position) || segments[sample_start + p] != segment) {
            position_scores[p] = negative_infinity();
            continue;
        }
        float dot = 0.0f;
        const size_t key_base = (sample_start + p) * size_t(dk);
        for (int dimension = 0; dimension < dk; ++dimension) {
            const float query = q[q_base + size_t(dimension)];
            const float key = k[key_base + size_t(dimension)];
            dot = __fadd_rn(dot, __fmul_rn(query, key));
            bad_score |= !finite_fp32(query) || !finite_fp32(key);
        }
        const float score = __fdiv_rn(dot, position_scale);
        bad_score |= !finite_fp32(dot) || !finite_fp32(score);
        position_scores[p] = finite_fp32(score) ? score : 0.0f;
    }
    for (size_t slot = threadIdx.x; slot < size_t(cap); slot += kThreads) {
        if (slot < size_t(count)) {
            const float score = relation_scores[row * size_t(cap) + slot];
            relation_score_scratch[slot] = score;
            bad_score |= !finite_fp32(score);
        } else {
            relation_score_scratch[slot] = negative_infinity();
        }
    }
    if (count > 0 && threadIdx.x == 0) {
        bad_score |= !finite_fp32(gate_logits[row]);
    }
    if (__syncthreads_or(bad_score)) {
        clear_dual_row(row, context, cap, dv, position, relation, gate, mixed,
                       status, kNonfinite);
        return;
    }

    if (!softmax_from_scores(position_scores, context, position,
                             row * size_t(context), reduction)) {
        clear_dual_row(row, context, cap, dv, position, relation, gate, mixed,
                       status, kNonfinite);
        return;
    }
    if (count > 0 &&
        !softmax_from_scores(relation_score_scratch, count, relation,
                             row * size_t(cap), reduction)) {
        clear_dual_row(row, context, cap, dv, position, relation, gate, mixed,
                       status, kNonfinite);
        return;
    }

    if (threadIdx.x == 0) {
        shared_gate = count == 0 ? 0.0f : stable_sigmoid(gate_logits[row]);
        gate[row] = shared_gate;
    }
    __syncthreads();

    bool bad_value = !finite_fp32(shared_gate);
    const size_t mixed_base = row * size_t(dv);
    const size_t position_base = row * size_t(context);
    const size_t relation_base = row * size_t(cap);
    for (size_t dimension = threadIdx.x; dimension < size_t(dv); dimension += kThreads) {
        float position_read = 0.0f;
        for (int p = 0; p <= row_position; ++p) {
            const size_t source_row = sample_start + size_t(p);
            if (segments[source_row] != segment) continue;
            const float value = v[source_row * size_t(dv) + dimension];
            const float weight = position[position_base + size_t(p)];
            const float term = __fmul_rn(weight, value);
            position_read = __fadd_rn(position_read, term);
            bad_value |= !finite_fp32(value) || !finite_fp32(term) ||
                         !finite_fp32(position_read);
        }

        float relation_read = 0.0f;
        if (count > 0) {
            for (int slot = 0; slot < count; ++slot) {
                const float value = projected_values[
                    (row * size_t(cap) + size_t(slot)) * size_t(dv) + dimension];
                const float weight = relation[relation_base + size_t(slot)];
                const float term = __fmul_rn(weight, value);
                relation_read = __fadd_rn(relation_read, term);
                bad_value |= !finite_fp32(value) || !finite_fp32(term) ||
                             !finite_fp32(relation_read);
            }
        }

        float output = position_read;
        if (count > 0) {
            const float complement = __fsub_rn(1.0f, shared_gate);
            output = __fadd_rn(__fmul_rn(complement, position_read),
                               __fmul_rn(shared_gate, relation_read));
        }
        bad_value |= !finite_fp32(position_read) || !finite_fp32(relation_read) ||
                     !finite_fp32(output);
        mixed[mixed_base + dimension] = finite_fp32(output) ? output : 0.0f;
    }
    if (__syncthreads_or(bad_value)) {
        clear_dual_row(row, context, cap, dv, position, relation, gate, mixed,
                       status, kNonfinite);
    }
}
