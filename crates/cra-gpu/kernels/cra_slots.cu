#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 128;
constexpr int kMaxRows = 65'536;
constexpr int kMaxSlots = 16;
constexpr int kMaxWidth = 128;

constexpr int kOk = 0;
constexpr int kBadShape = 1;
constexpr int kBadSegment = 2;
constexpr int kUpstreamFailure = 3;
constexpr int kNonfinite = 4;

__device__ __forceinline__ bool finite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float invalid() {
    return __uint_as_float(0x7fc00000u);
}

__device__ __forceinline__ float sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
    }
    const float e = expf(x);
    return __fdiv_rn(e, __fadd_rn(1.0f, e));
}

__device__ __forceinline__ bool any(bool value, int* shared) {
    const int lane = threadIdx.x;
    shared[lane] = value ? 1 : 0;
    __syncthreads();
    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (lane < offset) shared[lane] |= shared[lane + offset];
        __syncthreads();
    }
    const bool result = shared[0] != 0;
    __syncthreads();
    return result;
}

__device__ __forceinline__ bool launch_ok(int rows) {
    return blockDim.x == kThreads && blockDim.y == 1 && blockDim.z == 1 &&
           gridDim.x == unsigned(rows) && gridDim.y == 1 && gridDim.z == 1;
}

__device__ __forceinline__ bool valid_row_shape(int rows, int width) {
    return rows > 0 && rows <= kMaxRows && width > 0 && width <= kMaxWidth;
}

__device__ __forceinline__ bool valid_pool_shape(int rows, int slots, int dp, int dv) {
    return rows > 0 && rows <= kMaxRows && slots > 0 && slots <= kMaxSlots &&
           dp > 0 && dp <= kMaxWidth && dv > 0 && dv <= kMaxWidth;
}

__device__ __forceinline__ void fill_nan(float* out, size_t count, int lane) {
    for (size_t i = size_t(lane); i < count; i += kThreads) out[i] = invalid();
}

__device__ __forceinline__ void fill_zero(float* out, size_t count, int lane) {
    for (size_t i = size_t(lane); i < count; i += kThreads) out[i] = 0.0f;
}

__device__ __forceinline__ int upstream_code(int code) {
    return code != 0 ? code : kUpstreamFailure;
}

__device__ __forceinline__ void fail_write_row(
    float* next, float* gate, size_t base, int dh, int lane, int* status, int row, int code
) {
    fill_nan(next + base, size_t(dh), lane);
    fill_nan(gate + base, size_t(dh), lane);
    if (lane == 0) status[row] = code;
}

__device__ __forceinline__ void fail_pool_row(
    float* weights, float* pooled, size_t weight_count, size_t pooled_count,
    int lane, int* status, int row, int code
) {
    fill_nan(weights + size_t(row) * weight_count, weight_count, lane);
    fill_nan(pooled + size_t(row) * pooled_count, pooled_count, lane);
    if (lane == 0) status[row] = code;
}

__device__ __forceinline__ void fail_pool_vjp_row(
    float* d_query, float* d_keys, float* d_latest,
    size_t query_count, size_t key_count, size_t latest_count,
    int lane, int* status, int row, int code
) {
    fill_nan(d_query + size_t(row) * query_count, query_count, lane);
    fill_nan(d_keys + size_t(row) * key_count, key_count, lane);
    fill_nan(d_latest + size_t(row) * latest_count, latest_count, lane);
    if (lane == 0) status[row] = code;
}
} // namespace

// Pack [token, state, read] and broadcast the gate bias before the two GEMMs.
extern "C" __global__ void cra_prepare_write_fp32(
    const float* token, const float* state, const float* read, const float* bias,
    const int* segments, const int* status, int rows, int dt, int dh, int dv,
    float* features, float* masked_read, float* logits
) {
    const int row = int(blockIdx.x);
    if (row >= rows || !valid_row_shape(rows, dh) || !launch_ok(rows) ||
        dt <= 0 || dt > 4'096 || dv <= 0 || dv > kMaxWidth) return;
    const int lane = int(threadIdx.x);
    const int width = dt + dh + dv;
    const bool active = segments[row] >= 0 && status[row] == kOk;
    for (int c = lane; c < width; c += kThreads) {
        float value = 0.0f;
        if (active) {
            if (c < dt) value = token[size_t(row) * dt + c];
            else if (c < dt + dh) value = state[size_t(row) * dh + c - dt];
            else value = read[size_t(row) * dv + c - dt - dh];
        }
        features[size_t(row) * width + c] = value;
        if (c >= dt + dh) masked_read[size_t(row) * dv + c - dt - dh] = value;
    }
    for (int c = lane; c < dh; c += kThreads) {
        logits[size_t(row) * dh + c] = active ? bias[c] : 0.0f;
    }
}

// Compile with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true and
// without --use_fast_math. Every CTA has 128 threads and owns one row. All
// tensors are contiguous FP32. segments is [rows], where -1 denotes padding.
// Status is 0 for valid/padded rows, 1 for bad shape/launch, 2 for bad segment,
// 3 for upstream failure, and 4 for nonfinite input/arithmetic. Nonzero upstream
// codes are preserved. Failed active rows publish NaNs, never finite substitutes.
extern "C" __global__ void cra_write_fp32(
    const float* state, const float* gate_logits, const float* delta,
    const int* input_status, const int* segments, int rows, int dh,
    float* next, float* gate, int* output_status
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || row >= rows || rows <= 0) return;
    const int lane = int(threadIdx.x);
    if (!valid_row_shape(rows, dh) || !launch_ok(rows)) {
        if (lane == 0 && threadIdx.y == 0 && threadIdx.z == 0) output_status[row] = kBadShape;
        return;
    }

    const size_t base = size_t(row) * dh;
    const int segment = segments[row];
    if (segment == -1) {
        fill_zero(next + base, size_t(dh), lane);
        fill_zero(gate + base, size_t(dh), lane);
        if (lane == 0) output_status[row] = kOk;
        return;
    }
    if (segment < -1) {
        fail_write_row(next, gate, base, dh, lane, output_status, row, kBadSegment);
        return;
    }
    const int prior_status = input_status[row];
    if (prior_status != 0) {
        fail_write_row(next, gate, base, dh, lane, output_status, row, upstream_code(prior_status));
        return;
    }

    __shared__ int flags[kThreads];
    bool bad = false;
    for (int d = lane; d < dh; d += kThreads) {
        const float s = state[base + d];
        const float z = gate_logits[base + d];
        const float delta_value = delta[base + d];
        const float g = sigmoid(z);
        const float out = __fadd_rn(s, __fmul_rn(g, delta_value));
        bad |= !finite(s) || !finite(z) || !finite(delta_value) || !finite(g) || !finite(out);
        gate[base + d] = g;
        next[base + d] = out;
    }
    if (any(bad, flags)) {
        fail_write_row(next, gate, base, dh, lane, output_status, row, kNonfinite);
    } else if (lane == 0) {
        output_status[row] = kOk;
    }
}

extern "C" __global__ void cra_write_vjp_fp32(
    const float* gate, const float* delta, const float* d_next,
    const int* input_status, const int* segments, int rows, int dh,
    float* d_state, float* d_gate_logits, float* d_delta, int* status
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || row >= rows || rows <= 0) return;
    const int lane = int(threadIdx.x);
    if (!valid_row_shape(rows, dh) || !launch_ok(rows)) {
        if (lane == 0 && threadIdx.y == 0 && threadIdx.z == 0) status[row] = kBadShape;
        return;
    }

    const size_t base = size_t(row) * dh;
    const int segment = segments[row];
    if (segment == -1) {
        fill_zero(d_state + base, size_t(dh), lane);
        fill_zero(d_gate_logits + base, size_t(dh), lane);
        fill_zero(d_delta + base, size_t(dh), lane);
        if (lane == 0) status[row] = kOk;
        return;
    }
    if (segment < -1) {
        fill_nan(d_state + base, size_t(dh), lane);
        fill_nan(d_gate_logits + base, size_t(dh), lane);
        fill_nan(d_delta + base, size_t(dh), lane);
        if (lane == 0) status[row] = kBadSegment;
        return;
    }
    const int prior_status = input_status[row];
    if (prior_status != 0) {
        fill_nan(d_state + base, size_t(dh), lane);
        fill_nan(d_gate_logits + base, size_t(dh), lane);
        fill_nan(d_delta + base, size_t(dh), lane);
        if (lane == 0) status[row] = upstream_code(prior_status);
        return;
    }

    __shared__ int flags[kThreads];
    bool bad = false;
    for (int d = lane; d < dh; d += kThreads) {
        const float g = gate[base + d];
        const float change = delta[base + d];
        const float dy = d_next[base + d];
        const float one_minus_gate = __fsub_rn(1.0f, g);
        const float d_change = __fmul_rn(dy, change);
        const float d_logit = __fmul_rn(__fmul_rn(d_change, g), one_minus_gate);
        const float d_delta_value = __fmul_rn(dy, g);
        bad |= !finite(g) || g < 0.0f || g > 1.0f || !finite(change) || !finite(dy) ||
               !finite(one_minus_gate) || !finite(d_change) || !finite(d_logit) || !finite(d_delta_value);
        d_state[base + d] = dy;
        d_gate_logits[base + d] = d_logit;
        d_delta[base + d] = d_delta_value;
    }
    if (any(bad, flags)) {
        fill_nan(d_state + base, size_t(dh), lane);
        fill_nan(d_gate_logits + base, size_t(dh), lane);
        fill_nan(d_delta + base, size_t(dh), lane);
        if (lane == 0) status[row] = kNonfinite;
    } else if (lane == 0) {
        status[row] = kOk;
    }
}

// pool_keys are the already projected pool-state keys; latest must be the read
// produced by the final slot-update round, not an earlier round. Scores are the
// unscaled dot(pool_q, pool_keys). slot_status has shape [rows, slots].
extern "C" __global__ void cra_pool_fp32(
    const float* pool_q, const float* pool_keys, const float* latest,
    const int* segments, const int* slot_status, int rows, int slots, int dp, int dv,
    float* weights, float* pooled, int* status
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || row >= rows || rows <= 0) return;
    const int lane = int(threadIdx.x);
    if (!valid_pool_shape(rows, slots, dp, dv) || !launch_ok(rows)) {
        if (lane == 0 && threadIdx.y == 0 && threadIdx.z == 0) status[row] = kBadShape;
        return;
    }

    const size_t row_weights = size_t(row) * slots;
    const size_t row_pool = size_t(row) * dv;
    const size_t row_keys = size_t(row) * slots * dp;
    const size_t row_latest = size_t(row) * slots * dv;
    const int segment = segments[row];
    if (segment == -1) {
        fill_zero(weights + row_weights, size_t(slots), lane);
        fill_zero(pooled + row_pool, size_t(dv), lane);
        if (lane == 0) status[row] = kOk;
        return;
    }
    if (segment < -1) {
        fail_pool_row(weights, pooled, size_t(slots), size_t(dv), lane, status, row, kBadSegment);
        return;
    }

    __shared__ float scores[kMaxSlots];
    __shared__ float probabilities[kMaxSlots];
    __shared__ int flags[kThreads];
    __shared__ int softmax_bad;
    __shared__ int prior_status;
    if (lane == 0) {
        prior_status = kOk;
        for (int s = 0; s < slots; ++s) {
            if (slot_status[row_weights + s] != 0) {
                prior_status = slot_status[row_weights + s];
                break;
            }
        }
    }
    __syncthreads();
    if (prior_status != kOk) {
        fail_pool_row(weights, pooled, size_t(slots), size_t(dv), lane, status, row,
                      upstream_code(prior_status));
        return;
    }

    bool bad = false;
    for (int d = lane; d < dp; d += kThreads) bad |= !finite(pool_q[size_t(row) * dp + d]);
    for (size_t i = size_t(lane); i < size_t(slots) * dv; i += kThreads) {
        bad |= !finite(latest[row_latest + i]);
    }
    if (lane < slots) {
        float score = 0.0f;
        const size_t key_base = row_keys + size_t(lane) * dp;
        const size_t query_base = size_t(row) * dp;
        for (int d = 0; d < dp; ++d) {
            const float q = pool_q[query_base + d];
            const float k = pool_keys[key_base + d];
            bad |= !finite(q) || !finite(k);
            score = __fadd_rn(score, __fmul_rn(q, k));
            bad |= !finite(score);
        }
        scores[lane] = score;
    }
    if (any(bad, flags)) {
        fail_pool_row(weights, pooled, size_t(slots), size_t(dv), lane, status, row, kNonfinite);
        return;
    }

    if (lane == 0) {
        float max_score = scores[0];
        for (int s = 1; s < slots; ++s) if (scores[s] > max_score) max_score = scores[s];
        float denominator = 0.0f;
        for (int s = 0; s < slots; ++s) {
            const float e = expf(__fsub_rn(scores[s], max_score));
            probabilities[s] = e;
            denominator = __fadd_rn(denominator, e);
        }
        softmax_bad = !finite(max_score) || !finite(denominator) || denominator <= 0.0f;
        if (!softmax_bad) {
            for (int s = 0; s < slots; ++s) {
                probabilities[s] = __fdiv_rn(probabilities[s], denominator);
                softmax_bad |= !finite(probabilities[s]);
            }
        }
    }
    __syncthreads();
    if (softmax_bad) {
        fail_pool_row(weights, pooled, size_t(slots), size_t(dv), lane, status, row, kNonfinite);
        return;
    }

    bool output_bad = false;
    for (int v = lane; v < dv; v += kThreads) {
        float value = 0.0f;
        for (int s = 0; s < slots; ++s) {
            const float term = __fmul_rn(probabilities[s], latest[row_latest + size_t(s) * dv + v]);
            value = __fadd_rn(value, term);
        }
        pooled[row_pool + v] = value;
        output_bad |= !finite(value);
    }
    for (int s = lane; s < slots; s += kThreads) {
        weights[row_weights + s] = probabilities[s];
        output_bad |= !finite(probabilities[s]);
    }
    if (any(output_bad, flags)) {
        fail_pool_row(weights, pooled, size_t(slots), size_t(dv), lane, status, row, kNonfinite);
    } else if (lane == 0) {
        status[row] = kOk;
    }
}

// forward_status is [rows]: forward already folded slot_status [rows, slots]
// and its own arithmetic checks into one status per row. The VJP only
// differentiates the continuous softmax and weighted sum. Reductions are
// slot-ordered within the owning CTA, with no atomics or cross-row writes.
extern "C" __global__ void cra_pool_vjp_fp32(
    const float* pool_q, const float* pool_keys, const float* latest,
    const float* weights, const float* pooled, const float* d_pooled,
    const int* segments, const int* forward_status, int rows, int slots, int dp, int dv,
    float* d_query, float* d_keys, float* d_latest, int* status
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || row >= rows || rows <= 0) return;
    const int lane = int(threadIdx.x);
    if (!valid_pool_shape(rows, slots, dp, dv) || !launch_ok(rows)) {
        if (lane == 0 && threadIdx.y == 0 && threadIdx.z == 0) status[row] = kBadShape;
        return;
    }

    const size_t row_weights = size_t(row) * slots;
    const size_t row_pool = size_t(row) * dv;
    const size_t row_query = size_t(row) * dp;
    const size_t row_keys = size_t(row) * slots * dp;
    const size_t row_latest = size_t(row) * slots * dv;
    const int segment = segments[row];
    if (segment == -1) {
        fill_zero(d_query + row_query, size_t(dp), lane);
        fill_zero(d_keys + row_keys, size_t(slots) * dp, lane);
        fill_zero(d_latest + row_latest, size_t(slots) * dv, lane);
        if (lane == 0) status[row] = kOk;
        return;
    }
    if (segment < -1) {
        fail_pool_vjp_row(d_query, d_keys, d_latest, size_t(dp), size_t(slots) * dp,
                          size_t(slots) * dv, lane, status, row, kBadSegment);
        return;
    }

    const int prior_status = forward_status[row];
    if (prior_status != kOk) {
        fail_pool_vjp_row(d_query, d_keys, d_latest, size_t(dp), size_t(slots) * dp,
                          size_t(slots) * dv, lane, status, row, upstream_code(prior_status));
        return;
    }

    __shared__ float d_scores[kMaxSlots];
    __shared__ int flags[kThreads];
    bool bad = false;
    for (int d = lane; d < dp; d += kThreads) bad |= !finite(pool_q[row_query + d]);
    for (int v = lane; v < dv; v += kThreads) {
        bad |= !finite(pooled[row_pool + v]) || !finite(d_pooled[row_pool + v]);
    }
    for (int s = lane; s < slots; s += kThreads) {
        const float w = weights[row_weights + s];
        bad |= !finite(w) || w < 0.0f || w > 1.0f;
    }
    for (size_t i = size_t(lane); i < size_t(slots) * dp; i += kThreads) {
        bad |= !finite(pool_keys[row_keys + i]);
    }
    for (size_t i = size_t(lane); i < size_t(slots) * dv; i += kThreads) {
        bad |= !finite(latest[row_latest + i]);
    }
    if (any(bad, flags)) {
        fail_pool_vjp_row(d_query, d_keys, d_latest, size_t(dp), size_t(slots) * dp,
                          size_t(slots) * dv, lane, status, row, kNonfinite);
        return;
    }

    bad = false;
    if (lane < slots) {
        float centered_dot = 0.0f;
        for (int v = 0; v < dv; ++v) {
            const float centered = __fsub_rn(latest[row_latest + size_t(lane) * dv + v], pooled[row_pool + v]);
            const float term = __fmul_rn(d_pooled[row_pool + v], centered);
            centered_dot = __fadd_rn(centered_dot, term);
            bad |= !finite(centered) || !finite(term) || !finite(centered_dot);
        }
        d_scores[lane] = __fmul_rn(weights[row_weights + lane], centered_dot);
        bad |= !finite(d_scores[lane]);
    }
    if (any(bad, flags)) {
        fail_pool_vjp_row(d_query, d_keys, d_latest, size_t(dp), size_t(slots) * dp,
                          size_t(slots) * dv, lane, status, row, kNonfinite);
        return;
    }

    bad = false;
    for (int d = lane; d < dp; d += kThreads) {
        float value = 0.0f;
        for (int s = 0; s < slots; ++s) {
            value = __fadd_rn(value, __fmul_rn(d_scores[s], pool_keys[row_keys + size_t(s) * dp + d]));
        }
        d_query[row_query + d] = value;
        bad |= !finite(value);
    }
    for (size_t i = size_t(lane); i < size_t(slots) * dp; i += kThreads) {
        const int s = int(i / dp);
        const int d = int(i % dp);
        const float value = __fmul_rn(d_scores[s], pool_q[row_query + d]);
        d_keys[row_keys + i] = value;
        bad |= !finite(value);
    }
    for (size_t i = size_t(lane); i < size_t(slots) * dv; i += kThreads) {
        const int s = int(i / dv);
        const int v = int(i % dv);
        const float value = __fmul_rn(weights[row_weights + s], d_pooled[row_pool + v]);
        d_latest[row_latest + i] = value;
        bad |= !finite(value);
    }
    if (any(bad, flags)) {
        fail_pool_vjp_row(d_query, d_keys, d_latest, size_t(dp), size_t(slots) * dp,
                          size_t(slots) * dv, lane, status, row, kNonfinite);
    } else if (lane == 0) {
        status[row] = kOk;
    }
}
