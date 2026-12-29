#include <cuda_runtime.h>
#include <stddef.h>

// Compile without fast math, --fmad=false --ftz=false --prec-div=true
// --prec-sqrt=true. The Rust caller bounds every extent before submission.
namespace {
constexpr int kThreads = 128;
constexpr int kMaxRows = 65'536;
constexpr int kMaxContext = 1'024;
constexpr int kMaxWidth = 128;
constexpr int kMaxToken = 4'096;
constexpr int kMaxSlots = 16;

__device__ __forceinline__ bool launch_ok(int rows) {
    return rows > 0 && rows <= kMaxRows && gridDim.x == unsigned(rows) &&
           gridDim.y == 1 && gridDim.z == 1 && blockDim.x == kThreads &&
           blockDim.y == 1 && blockDim.z == 1;
}

__device__ __forceinline__ bool width_ok(int width) {
    return width > 0 && width <= kMaxWidth;
}

__device__ __forceinline__ float invalid() {
    return __uint_as_float(0x7fc00000u);
}

__device__ __forceinline__ bool finite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}
} // namespace

// [rows,width] interleaved rotary pairs. At most one lane counts ordinal;
// position is relative to this segment, not to padding or another sample.
extern "C" __global__ void cra_head_rotate_fp32(
    float* projected, const float* base_query, const int* segments,
    int rows, int context, int width
) {
    if (!launch_ok(rows) || context <= 0 || context > kMaxContext || rows % context != 0 ||
        !width_ok(width) || width % 2 != 0) return;
    const int row = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int segment = segments[row];
    const size_t offset = size_t(row) * width;
    if (segment < 0) {
        if (lane < width) projected[offset + lane] = segment == -1 ? 0.0f : invalid();
        return;
    }
    __shared__ int ordinal;
    if (lane == 0) {
        int count = 0;
        for (int i = row - row % context; i < row; ++i) count += segments[i] == segment;
        ordinal = count;
    }
    __syncthreads();
    const int component = 2 * lane;
    if (component >= width) return;
    const size_t at = offset + component;
    float x = projected[at];
    float y = projected[at + 1];
    if (base_query != nullptr) {
        x = __fadd_rn(x, base_query[at]);
        y = __fadd_rn(y, base_query[at + 1]);
    }
    if (ordinal == 0) {
        projected[at] = x;
        projected[at + 1] = y;
        return;
    }
    const float exponent = __fdiv_rn(float(component), float(width));
    const float theta = __fdiv_rn(float(ordinal), powf(10'000.0f, exponent));
    float sin_theta, cos_theta;
    sincosf(theta, &sin_theta, &cos_theta);
    projected[at] = __fsub_rn(__fmul_rn(x, cos_theta), __fmul_rn(y, sin_theta));
    projected[at + 1] = __fadd_rn(__fmul_rn(x, sin_theta), __fmul_rn(y, cos_theta));
}

extern "C" __global__ void cra_head_seed_fp32(
    const float* projected, const float* slot_ids, const int* segments,
    int rows, int state, int slots, int slot, float* output
) {
    if (!launch_ok(rows) || !width_ok(state) || slots <= 0 || slots > kMaxSlots ||
        slot < 0 || slot >= slots) return;
    const int row = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (lane >= state) return;
    const size_t at = size_t(row) * state + lane;
    const int segment = segments[row];
    if (segment < 0) {
        output[at] = segment == -1 ? 0.0f : invalid();
        return;
    }
    const float sum = __fadd_rn(projected[at], slot_ids[size_t(slot) * state + lane]);
    output[at] = finite(sum) ? tanhf(sum) : invalid();
}

// Pack one slot's [activation,state] and seed row-wise scalar pair-gate bias.
extern "C" __global__ void cra_head_join_fp32(
    const float* activation, const float* state_in, const float* bias,
    const int* segments, int rows, int token, int state, float* joined, float* gate_logits
) {
    if (!launch_ok(rows) || !width_ok(state) || token <= 0 || token > kMaxToken) return;
    const int row = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int segment = segments[row];
    const int width = token + state;
    for (int c = lane; c < width; c += kThreads) {
        float v = 0.0f;
        if (segment >= 0) {
            v = c < token ? activation[size_t(row) * token + c] : state_in[size_t(row) * state + c - token];
        } else if (segment < -1) {
            v = invalid();
        }
        joined[size_t(row) * width + c] = v;
    }
    if (lane == 0) gate_logits[row] = segment >= 0 ? bias[0] : (segment == -1 ? 0.0f : invalid());
}

// Each launch fills exactly one slot in the [rows,slots,width] pool buffers.
extern "C" __global__ void cra_head_pack_pool_fp32(
    const float* key, const float* latest, const int* status,
    int rows, int state, int value, int slots, int slot, float* keys, float* reads, int* statuses
) {
    if (!launch_ok(rows) || !width_ok(state) || !width_ok(value) || slots <= 0 ||
        slots > kMaxSlots || slot < 0 || slot >= slots) return;
    const int row = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const size_t out = size_t(row) * slots + slot;
    if (lane < state) keys[out * state + lane] = key[size_t(row) * state + lane];
    if (lane < value) reads[out * value + lane] = latest[size_t(row) * value + lane];
    if (lane == 0) statuses[out] = status[row];
}
