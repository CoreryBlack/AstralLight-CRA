#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

// Strict FP32 contract: compile with --fmad=false --ftz=false --prec-div=true
// --prec-sqrt=true and without --use_fast_math. Shapes/layouts are checked by
// the Rust wrapper; the kernels still guard launch geometry and dimension ranges
// before touching tensor storage.
namespace {
constexpr int kThreads = 128;
constexpr int kMaxRows = 65'536;
constexpr int kMaxContext = 1'024;
constexpr int kMaxWidth = 128;
constexpr int kMaxCap = 128;
constexpr int kOk = 0;
constexpr int kBadShape = 1;
constexpr int kBadLedger = 2;
constexpr int kNonfinite = 3;

__device__ __forceinline__ bool finite_fp32(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float quiet_nan() {
    return __uint_as_float(0x7fc00000u);
}

__device__ __forceinline__ bool valid_shape(int rows, int context, int dk, int dv, int j, int cap) {
    return rows > 0 && rows <= kMaxRows && context > 0 && context <= kMaxContext &&
           rows % context == 0 && dk > 0 && dk <= kMaxWidth && dv > 0 && dv <= kMaxWidth &&
           j > 0 && j <= kMaxWidth && cap > 0 && cap <= kMaxCap;
}

__device__ __forceinline__ bool valid_launch(int rows) {
    return blockDim.x == kThreads && blockDim.y == 1 && blockDim.z == 1 &&
           gridDim.x == unsigned(rows) && gridDim.y == 1 && gridDim.z == 1;
}

__device__ __forceinline__ bool any(bool value, int* flags) {
    const int lane = int(threadIdx.x);
    flags[lane] = value ? 1 : 0;
    __syncthreads();
    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (lane < offset) flags[lane] |= flags[lane + offset];
        __syncthreads();
    }
    const bool result = flags[0] != 0;
    __syncthreads();
    return result;
}

__device__ __forceinline__ void fill_zero(float* p, size_t n, int lane) {
    for (size_t i = size_t(lane); i < n; i += kThreads) p[i] = 0.0f;
}

__device__ __forceinline__ void fill_nan(float* p, size_t n, int lane) {
    const float value = quiet_nan();
    for (size_t i = size_t(lane); i < n; i += kThreads) p[i] = value;
}

__device__ __forceinline__ void zero_query_outputs(
    int row, int context, int dk, int dv, int j, int cap,
    float* d_q, float* d_relation_q, float* d_gate_logits,
    float* d_position_score, float* d_relation_score,
    float* d_pair_value, float* d_position_value
) {
    const int lane = int(threadIdx.x);
    fill_zero(d_q + size_t(row) * dk, size_t(dk), lane);
    fill_zero(d_relation_q + size_t(row) * j, size_t(j), lane);
    if (lane == 0) d_gate_logits[row] = 0.0f;
    fill_zero(d_position_score + size_t(row) * context, size_t(context), lane);
    fill_zero(d_relation_score + size_t(row) * cap, size_t(cap), lane);
    fill_zero(d_pair_value + size_t(row) * cap * dv, size_t(cap) * dv, lane);
    fill_zero(d_position_value + size_t(row) * dv, size_t(dv), lane);
}

__device__ __forceinline__ void nan_query_outputs(
    int row, int context, int dk, int dv, int j, int cap,
    float* d_q, float* d_relation_q, float* d_gate_logits,
    float* d_position_score, float* d_relation_score,
    float* d_pair_value, float* d_position_value
) {
    const int lane = int(threadIdx.x);
    fill_nan(d_q + size_t(row) * dk, size_t(dk), lane);
    fill_nan(d_relation_q + size_t(row) * j, size_t(j), lane);
    if (lane == 0) d_gate_logits[row] = quiet_nan();
    fill_nan(d_position_score + size_t(row) * context, size_t(context), lane);
    fill_nan(d_relation_score + size_t(row) * cap, size_t(cap), lane);
    fill_nan(d_pair_value + size_t(row) * cap * dv, size_t(cap) * dv, lane);
    fill_nan(d_position_value + size_t(row) * dv, size_t(dv), lane);
}

__device__ __forceinline__ void nan_endpoint_outputs(
    int row, int dk, int dv, int j,
    float* d_k, float* d_v, float* d_left, float* d_right
) {
    const int lane = int(threadIdx.x);
    fill_nan(d_k + size_t(row) * dk, size_t(dk), lane);
    fill_nan(d_v + size_t(row) * dv, size_t(dv), lane);
    fill_nan(d_left + size_t(row) * j, size_t(j), lane);
    fill_nan(d_right + size_t(row) * j, size_t(j), lane);
}

__device__ __forceinline__ void zero_endpoint_outputs(
    int row, int dk, int dv, int j,
    float* d_k, float* d_v, float* d_left, float* d_right
) {
    const int lane = int(threadIdx.x);
    fill_zero(d_k + size_t(row) * dk, size_t(dk), lane);
    fill_zero(d_v + size_t(row) * dv, size_t(dv), lane);
    fill_zero(d_left + size_t(row) * j, size_t(j), lane);
    fill_zero(d_right + size_t(row) * j, size_t(j), lane);
}
} // namespace

// First stage of the projected dual-read VJP. All tensors are contiguous FP32
// except the integer ledger/status arrays. Layouts:
//   q,k [rows,dk], v [rows,dv], relation_q/left/right [rows,j], segments [rows],
//   pairs [rows,cap,2] (sample-local endpoints), counts/statuses [rows],
//   pair_features [rows,cap,2*dv+j], pair_values [rows,cap,dv],
//   position_weights [rows,context], relation_weights [rows,cap], gate [rows],
//   d_mixed [rows,dv]. Outputs: d_q [rows,dk], d_relation_q [rows,j],
//   d_gate_logits [rows] (cotangent for the biased gate logit),
//   d_position_score [rows,context], d_relation_score [rows,cap],
//   d_pair_value [rows,cap,dv] (cotangent for pair_values before host GEMM),
//   d_position_value [rows,dv], output_status [rows]. Launch one 128-thread CTA
// per row. The query stage scans O(context*dv + cap*dv + cap^2 + context*dk +
// cap*j) work per row, with fixed ascending position/slot/component order.
extern "C" __global__ void cra_read_vjp_query_fp32(
    const float* q, const float* k, const float* v,
    const float* relation_q, const int* segments,
    const int* pairs, const int* counts,
    const int* pack_status, const int* read_status,
    const float* pair_features, const float* pair_values,
    const float* position_weights, const float* relation_weights,
    const float* gate, const float* d_mixed,
    int rows, int context, int dk, int dv, int j, int cap,
    float* d_q, float* d_relation_q, float* d_gate_logits,
    float* d_position_score, float* d_relation_score,
    float* d_pair_value, float* d_position_value,
    int* output_status
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || rows <= 0 || row >= rows) return;
    const int lane = int(threadIdx.x);
    if (!valid_shape(rows, context, dk, dv, j, cap) || !valid_launch(rows)) {
        if (lane == 0 && threadIdx.y == 0 && threadIdx.z == 0) output_status[row] = kBadShape;
        return;
    }

    zero_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                       d_position_score, d_relation_score, d_pair_value, d_position_value);
    __shared__ int flags[kThreads];
    __shared__ float position_read[kMaxWidth];
    __shared__ float relation_read[kMaxWidth];
    __shared__ float position_cotangent[kMaxWidth];
    __shared__ float relation_cotangent[kMaxWidth];

    const int upstream = pack_status[row] != kOk ? pack_status[row] : read_status[row];
    if (upstream != kOk) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = upstream;
        return;
    }

    const int segment = segments[row];
    const int count = counts[row];
    const int row_position = row % context;
    const size_t sample_start = size_t(row - row_position);
    if (segment < -1 || count < 0 || count > cap || (segment == -1 && count != 0)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kBadLedger;
        return;
    }

    // First pass validates every stored endpoint and every padding sentinel.
    // No endpoint row or endpoint feature is dereferenced until this pass has
    // completed for the whole CTA.
    bool bad_ledger = false;
    for (int slot = lane; slot < cap; slot += kThreads) {
        const size_t pair_offset = (size_t(row) * cap + size_t(slot)) * 2;
        const int li = pairs[pair_offset];
        const int ri = pairs[pair_offset + 1];
        if (slot >= count) {
            bad_ledger |= li != -1 || ri != -1;
        } else {
            bad_ledger |= segment < 0 || li < 0 || ri < 0 || li >= context || ri >= context ||
                          li > row_position || ri > row_position || li == ri;
            if (li >= 0 && li < context && ri >= 0 && ri < context) {
                for (int earlier = 0; earlier < slot; ++earlier) {
                    const size_t earlier_offset = (size_t(row) * cap + size_t(earlier)) * 2;
                    if (pairs[earlier_offset] == li && pairs[earlier_offset + 1] == ri) bad_ledger = true;
                }
            }
        }
    }
    if (any(bad_ledger, flags)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kBadLedger;
        return;
    }

    // Bounds are now proven for every active endpoint, so segment lookup is safe.
    bad_ledger = false;
    for (int slot = lane; slot < count; slot += kThreads) {
        const size_t pair_offset = (size_t(row) * cap + size_t(slot)) * 2;
        const int li = pairs[pair_offset];
        const int ri = pairs[pair_offset + 1];
        bad_ledger |= segments[sample_start + size_t(li)] != segment ||
                      segments[sample_start + size_t(ri)] != segment;
    }
    if (any(bad_ledger, flags)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kBadLedger;
        return;
    }

    if (segment == -1) {
        if (lane == 0) output_status[row] = kOk;
        return;
    }

    const size_t position_base = size_t(row) * context;
    const size_t relation_base = size_t(row) * cap;
    const size_t pair_base = size_t(row) * cap;
    const size_t feature_width = size_t(2 * dv + j);
    const float gate_value = count == 0 ? 0.0f : gate[row];
    bool bad = count > 0 && (!finite_fp32(gate_value) || gate_value < 0.0f || gate_value > 1.0f);
    if (count > 0) {
        for (int dim = lane; dim < j; dim += kThreads) bad |= !finite_fp32(relation_q[size_t(row) * j + size_t(dim)]);
    }
    for (int p = lane; p <= row_position; p += kThreads) {
        const size_t source = sample_start + size_t(p);
        if (segments[source] != segment) continue;
        const float probability = position_weights[position_base + size_t(p)];
        bad |= !finite_fp32(probability) || probability < 0.0f || probability > 1.0f;
        for (int dim = 0; dim < dk; ++dim) {
            bad |= !finite_fp32(q[size_t(row) * dk + size_t(dim)]) ||
                   !finite_fp32(k[source * size_t(dk) + size_t(dim)]);
        }
        for (int dim = 0; dim < dv; ++dim) {
            bad |= !finite_fp32(v[source * size_t(dv) + size_t(dim)]);
        }
    }
    for (int slot = lane; slot < count; slot += kThreads) {
        const float probability = relation_weights[relation_base + size_t(slot)];
        bad |= !finite_fp32(probability) || probability < 0.0f || probability > 1.0f;
        for (size_t c = 0; c < feature_width; ++c) {
            bad |= !finite_fp32(pair_features[(pair_base + size_t(slot)) * feature_width + c]);
        }
        for (int dim = 0; dim < dv; ++dim) {
            bad |= !finite_fp32(pair_values[(pair_base + size_t(slot)) * size_t(dv) + size_t(dim)]);
        }
    }
    for (int dim = lane; dim < dv; dim += kThreads) {
        bad |= !finite_fp32(d_mixed[size_t(row) * size_t(dv) + size_t(dim)]);
    }
    if (any(bad, flags)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kNonfinite;
        return;
    }

    const float inv_dk = __fdiv_rn(1.0f, __fsqrt_rn(float(dk)));
    const float inv_j = __fdiv_rn(1.0f, __fsqrt_rn(float(j)));
    bad = !finite_fp32(inv_dk) || !finite_fp32(inv_j);
    for (int dim = lane; dim < dv; dim += kThreads) {
        float p_read = 0.0f;
        for (int p = 0; p <= row_position; ++p) {
            const size_t source = sample_start + size_t(p);
            if (segments[source] != segment) continue;
            const float term = __fmul_rn(position_weights[position_base + size_t(p)],
                                          v[source * size_t(dv) + size_t(dim)]);
            p_read = __fadd_rn(p_read, term);
            bad |= !finite_fp32(term) || !finite_fp32(p_read);
        }
        float r_read = 0.0f;
        for (int slot = 0; slot < count; ++slot) {
            const float term = __fmul_rn(relation_weights[relation_base + size_t(slot)],
                pair_values[(pair_base + size_t(slot)) * size_t(dv) + size_t(dim)]);
            r_read = __fadd_rn(r_read, term);
            bad |= !finite_fp32(term) || !finite_fp32(r_read);
        }
        const float cotangent = d_mixed[size_t(row) * size_t(dv) + size_t(dim)];
        const float dp = count == 0 ? cotangent : __fmul_rn(cotangent, __fsub_rn(1.0f, gate_value));
        const float dr = count == 0 ? 0.0f : __fmul_rn(cotangent, gate_value);
        position_read[dim] = p_read;
        relation_read[dim] = r_read;
        position_cotangent[dim] = dp;
        relation_cotangent[dim] = dr;
        d_position_value[size_t(row) * size_t(dv) + size_t(dim)] = dp;
        bad |= !finite_fp32(dp) || !finite_fp32(dr);
    }
    if (any(bad, flags)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kNonfinite;
        return;
    }
    __syncthreads();

    // Backpropagate through the mixing sigmoid; the empty ledger stays at zero.
    if (lane == 0 && count > 0) {
        float value = 0.0f;
        for (int dim = 0; dim < dv; ++dim) {
            const float difference = __fsub_rn(relation_read[dim], position_read[dim]);
            value = __fadd_rn(value, __fmul_rn(d_mixed[size_t(row) * size_t(dv) + size_t(dim)], difference));
        }
        const float d_logit = __fmul_rn(__fmul_rn(value, gate_value), __fsub_rn(1.0f, gate_value));
        d_gate_logits[row] = d_logit;
        bad |= !finite_fp32(value) || !finite_fp32(d_logit);
    }

    // Position softmax adjoints and dQ use the same ascending position order.
    for (int p = lane; p <= row_position; p += kThreads) {
        const size_t source = sample_start + size_t(p);
        if (segments[source] != segment) continue;
        float centered_dot = 0.0f;
        for (int dim = 0; dim < dv; ++dim) {
            const float centered = __fsub_rn(v[source * size_t(dv) + size_t(dim)], position_read[dim]);
            const float term = __fmul_rn(position_cotangent[dim], centered);
            centered_dot = __fadd_rn(centered_dot, term);
            bad |= !finite_fp32(centered) || !finite_fp32(term) || !finite_fp32(centered_dot);
        }
        const float score_cotangent = __fmul_rn(position_weights[position_base + size_t(p)], centered_dot);
        d_position_score[position_base + size_t(p)] = score_cotangent;
        bad |= !finite_fp32(score_cotangent);
    }
    if (any(bad, flags)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kNonfinite;
        return;
    }

    for (int dim = lane; dim < dk; dim += kThreads) {
        float value = 0.0f;
        for (int p = 0; p <= row_position; ++p) {
            const size_t source = sample_start + size_t(p);
            if (segments[source] != segment) continue;
            const float score_cotangent = d_position_score[position_base + size_t(p)];
            const float term = __fmul_rn(__fmul_rn(score_cotangent, inv_dk), k[source * size_t(dk) + size_t(dim)]);
            value = __fadd_rn(value, term);
            bad |= !finite_fp32(term) || !finite_fp32(value);
        }
        d_q[size_t(row) * size_t(dk) + size_t(dim)] = value;
    }

    for (int slot = lane; slot < count; slot += kThreads) {
        float centered_dot = 0.0f;
        for (int dim = 0; dim < dv; ++dim) {
            const float centered = __fsub_rn(
                pair_values[(pair_base + size_t(slot)) * size_t(dv) + size_t(dim)], relation_read[dim]);
            const float term = __fmul_rn(relation_cotangent[dim], centered);
            centered_dot = __fadd_rn(centered_dot, term);
            bad |= !finite_fp32(centered) || !finite_fp32(term) || !finite_fp32(centered_dot);
        }
        const float score_cotangent = __fmul_rn(relation_weights[relation_base + size_t(slot)], centered_dot);
        d_relation_score[relation_base + size_t(slot)] = score_cotangent;
        bad |= !finite_fp32(score_cotangent);
        const float pair_weight = relation_weights[relation_base + size_t(slot)];
        for (int dim = 0; dim < dv; ++dim) {
            const float value = __fmul_rn(pair_weight, relation_cotangent[dim]);
            d_pair_value[(pair_base + size_t(slot)) * size_t(dv) + size_t(dim)] = value;
            bad |= !finite_fp32(value);
        }
    }
    if (any(bad, flags)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kNonfinite;
        return;
    }

    for (int dim = lane; dim < j; dim += kThreads) {
        float value = 0.0f;
        for (int slot = 0; slot < count; ++slot) {
            const float score_cotangent = d_relation_score[relation_base + size_t(slot)];
            const float feature = pair_features[(pair_base + size_t(slot)) * feature_width + size_t(2 * dv + dim)];
            const float term = __fmul_rn(__fmul_rn(score_cotangent, inv_j), feature);
            value = __fadd_rn(value, term);
            bad |= !finite_fp32(term) || !finite_fp32(value);
        }
        d_relation_q[size_t(row) * size_t(j) + size_t(dim)] = value;
    }
    if (any(bad, flags)) {
        nan_query_outputs(row, context, dk, dv, j, cap, d_q, d_relation_q, d_gate_logits,
                          d_position_score, d_relation_score, d_pair_value, d_position_value);
        if (lane == 0) output_status[row] = kNonfinite;
    } else if (lane == 0) {
        output_status[row] = kOk;
    }
}

// Second stage runs after host GEMMs:
//   d_pair_features = d_pair_value * pair_value_weight, and
//   d_pair_value_weight = d_pair_value^T * pair_features.
// d_pair_features is [rows,cap,2*dv+j]. This kernel reduces each endpoint row
// independently in fixed query-then-slot order and never uses atomics. Layouts
// are otherwise the same as the query kernel, plus d_position_score,
// d_relation_score, d_position_value [rows,dv], and d_pair_features. Outputs are
// d_k [rows,dk], d_v [rows,dv], d_left/d_right [rows,j], output_status [rows].
// Baseline work per row is O(context*(dk+dv) + context*cap*(dv+j)); across all
// rows this is O(rows*context*(dk+dv+cap*(dv+j))). This deliberately simple
// baseline trades repeated scans for deterministic ownership and bounded scratch.
extern "C" __global__ void cra_read_vjp_endpoints_fp32(
    const float* q, const float* relation_q, const float* left, const float* right,
    const int* segments, const int* pairs, const int* counts,
    const float* position_weights, const float* d_position_score,
    const float* d_relation_score, const float* d_position_value,
    const float* d_pair_features, const int* query_status,
    int rows, int context, int dk, int dv, int j, int cap,
    float* d_k, float* d_v, float* d_left, float* d_right,
    int* output_status
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || rows <= 0 || row >= rows) return;
    const int lane = int(threadIdx.x);
    if (!valid_shape(rows, context, dk, dv, j, cap) || !valid_launch(rows)) {
        if (lane == 0 && threadIdx.y == 0 && threadIdx.z == 0) output_status[row] = kBadShape;
        return;
    }

    const int segment = segments[row];
    const int row_position = row % context;
    const size_t sample_start = size_t(row - row_position);
    if (segment < -1) {
        nan_endpoint_outputs(row, dk, dv, j, d_k, d_v, d_left, d_right);
        if (lane == 0) output_status[row] = kBadLedger;
        return;
    }
    if (segment == -1) {
        zero_endpoint_outputs(row, dk, dv, j, d_k, d_v, d_left, d_right);
        if (lane == 0) output_status[row] = kOk;
        return;
    }

    __shared__ int flags[kThreads];
    bool bad = false;
    int error_code = kOk;
    // A failed query in this segment invalidates the shared endpoint reduction.
    // Check all owning queries before reading their ledger entries.
    for (int query_position = row_position; query_position < context; ++query_position) {
        const size_t query = sample_start + size_t(query_position);
        if (segments[query] == segment && query_status[query] != kOk) {
            error_code = query_status[query];
            bad = true;
            break;
        }
    }
    if (any(bad, flags)) {
        nan_endpoint_outputs(row, dk, dv, j, d_k, d_v, d_left, d_right);
        if (lane == 0) output_status[row] = error_code == kOk ? kNonfinite : error_code;
        return;
    }

    const float inv_dk = __fdiv_rn(1.0f, __fsqrt_rn(float(dk)));
    const float inv_j = __fdiv_rn(1.0f, __fsqrt_rn(float(j)));
    bad = !finite_fp32(inv_dk) || !finite_fp32(inv_j);
    const int total = dk + dv + 2 * j;
    for (int component = lane; component < total; component += kThreads) {
        float value = 0.0f;
        if (component < dk) {
            const int dim = component;
            for (int query_position = row_position; query_position < context; ++query_position) {
                const size_t query = sample_start + size_t(query_position);
                if (segments[query] != segment) continue;
                const float score_cotangent = d_position_score[query * size_t(context) + size_t(row_position)];
                const float query_value = q[query * size_t(dk) + size_t(dim)];
                const float term = __fmul_rn(__fmul_rn(score_cotangent, inv_dk), query_value);
                value = __fadd_rn(value, term);
                bad |= !finite_fp32(score_cotangent) || !finite_fp32(query_value) ||
                       !finite_fp32(term) || !finite_fp32(value);
            }
            d_k[size_t(row) * size_t(dk) + size_t(dim)] = value;
        } else if (component < dk + dv) {
            const int dim = component - dk;
            for (int query_position = row_position; query_position < context; ++query_position) {
                const size_t query = sample_start + size_t(query_position);
                if (segments[query] != segment) continue;
                const float probability = position_weights[query * size_t(context) + size_t(row_position)];
                const float d_read = d_position_value[query * size_t(dv) + size_t(dim)];
                const float term = __fmul_rn(probability, d_read);
                value = __fadd_rn(value, term);
                bad |= !finite_fp32(probability) || !finite_fp32(d_read) || !finite_fp32(term) || !finite_fp32(value);

                const int count = counts[query];
                if (count < 0 || count > cap) {
                    bad = true;
                    continue;
                }
                const size_t query_pair_base = query * size_t(cap);
                const size_t feature_width = size_t(2 * dv + j);
                for (int slot = 0; slot < count; ++slot) {
                    const size_t pair_offset = (query_pair_base + size_t(slot)) * 2;
                    const int li = pairs[pair_offset];
                    const int ri = pairs[pair_offset + 1];
                    // query_status==0 certifies both endpoints were range-checked
                    // by stage one. Recheck local conditions before any use here.
                    if (li < 0 || ri < 0 || li >= context || ri >= context ||
                        li > query_position || ri > query_position || li == ri) {
                        bad = true;
                        continue;
                    }
                    const size_t feature_base = (query_pair_base + size_t(slot)) * feature_width;
                    if (li == row_position) {
                        const float term_pair = d_pair_features[feature_base + size_t(dim)];
                        value = __fadd_rn(value, term_pair);
                        bad |= !finite_fp32(term_pair) || !finite_fp32(value);
                    }
                    if (ri == row_position) {
                        const float term_pair = d_pair_features[feature_base + size_t(dv + dim)];
                        value = __fadd_rn(value, term_pair);
                        bad |= !finite_fp32(term_pair) || !finite_fp32(value);
                    }
                }
            }
            d_v[size_t(row) * size_t(dv) + size_t(dim)] = value;
        } else {
            const bool is_left = component < dk + dv + j;
            const int dim = is_left ? component - dk - dv : component - dk - dv - j;
            const size_t feature_width = size_t(2 * dv + j);
            for (int query_position = row_position; query_position < context; ++query_position) {
                const size_t query = sample_start + size_t(query_position);
                if (segments[query] != segment) continue;
                const int count = counts[query];
                if (count < 0 || count > cap) {
                    bad = true;
                    continue;
                }
                const size_t query_pair_base = query * size_t(cap);
                for (int slot = 0; slot < count; ++slot) {
                    const size_t pair_offset = (query_pair_base + size_t(slot)) * 2;
                    const int li = pairs[pair_offset];
                    const int ri = pairs[pair_offset + 1];
                    if (li < 0 || ri < 0 || li >= context || ri >= context ||
                        li > query_position || ri > query_position || li == ri) {
                        bad = true;
                        continue;
                    }
                    if ((is_left ? li : ri) != row_position) continue;
                    const size_t edge = query_pair_base + size_t(slot);
                    const size_t feature_base = edge * feature_width;
                    const float projected_cotangent = d_pair_features[feature_base + size_t(2 * dv + dim)];
                    const float score_cotangent = d_relation_score[edge];
                    const float rq = relation_q[query * size_t(j) + size_t(dim)];
                    const float score_feature_cotangent = __fmul_rn(__fmul_rn(score_cotangent, inv_j), rq);
                    const float feature_cotangent = __fadd_rn(projected_cotangent, score_feature_cotangent);
                    const int other = is_left ? ri : li;
                    const size_t other_row = sample_start + size_t(other);
                    const float counterpart = is_left
                        ? right[other_row * size_t(j) + size_t(dim)]
                        : left[other_row * size_t(j) + size_t(dim)];
                    const float term = __fmul_rn(feature_cotangent, counterpart);
                    value = __fadd_rn(value, term);
                    bad |= !finite_fp32(projected_cotangent) || !finite_fp32(score_cotangent) ||
                           !finite_fp32(rq) || !finite_fp32(score_feature_cotangent) ||
                           !finite_fp32(feature_cotangent) || !finite_fp32(counterpart) ||
                           !finite_fp32(term) || !finite_fp32(value);
                }
            }
            if (is_left) d_left[size_t(row) * size_t(j) + size_t(dim)] = value;
            else d_right[size_t(row) * size_t(j) + size_t(dim)] = value;
        }
    }
    if (any(bad, flags)) {
        nan_endpoint_outputs(row, dk, dv, j, d_k, d_v, d_left, d_right);
        if (lane == 0) output_status[row] = kNonfinite;
    } else if (lane == 0) {
        output_status[row] = kOk;
    }
}
