#include <cuda_runtime.h>
#include <stddef.h>

// Strict FP32 contract: compile with --fmad=false --ftz=false --prec-div=true
// --prec-sqrt=true and without --use_fast_math.
namespace {
constexpr int kThreads = 128;
constexpr int kMaxRows = 65'536;
constexpr int kMaxContext = 1'024;
constexpr int kMaxRopeWidth = 128;
constexpr int kMaxTileStride = 8'192;
constexpr int kMaxReductionOffset = 2'048;

__device__ __forceinline__ bool row_launch_ok(int rows) {
    return rows > 0 && rows <= kMaxRows && gridDim.x == unsigned(rows) &&
           gridDim.y == 1 && gridDim.z == 1 && blockDim.x == kThreads &&
           blockDim.y == 1 && blockDim.z == 1;
}

__device__ __forceinline__ float quiet_nan() {
    return __uint_as_float(0x7fc00000u);
}

__device__ __forceinline__ bool one_dimensional_block() {
    return blockDim.x == kThreads && blockDim.y == 1 && blockDim.z == 1;
}
} // namespace

// Copies or accumulates a row-wise slice. The caller guarantees input/output do
// not alias. A null segment array marks every row active.
extern "C" __global__ void cra_vjp_tile_fp32(
    const float* in, float* out, const int* segments,
    int rows, int width, int in_stride, int in_offset,
    int out_stride, int out_offset, int add
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || row < 0 || row >= rows) return;
    if (!row_launch_ok(rows) || width <= 0 || width > kMaxTileStride ||
        in_stride < width || in_stride > kMaxTileStride ||
        out_stride < width || out_stride > kMaxTileStride ||
        in_offset < 0 || out_offset < 0 || in_offset > in_stride - width ||
        out_offset > out_stride - width) return;

    const int segment = segments == nullptr ? 0 : segments[row];
    const size_t input_base = size_t(row) * size_t(in_stride) + size_t(in_offset);
    const size_t output_base = size_t(row) * size_t(out_stride) + size_t(out_offset);
    const int lane = int(threadIdx.x);
    if (segment < 0) {
        const float value = segment == -1 ? 0.0f : quiet_nan();
        for (int c = lane; c < width; c += kThreads) out[output_base + size_t(c)] = value;
        return;
    }
    for (int c = lane; c < width; c += kThreads) {
        const size_t input_at = input_base + size_t(c);
        const size_t output_at = output_base + size_t(c);
        out[output_at] = add != 0 ? __fadd_rn(out[output_at], in[input_at]) : in[input_at];
    }
}

// Inverts the interleaved rotary transform used by cra_head_rotate_fp32.
extern "C" __global__ void cra_vjp_inverse_rope_fp32(
    float* values, const int* segments, int rows, int context, int width
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || row < 0 || row >= rows) return;
    if (!row_launch_ok(rows) || context <= 0 || context > kMaxContext ||
        rows % context != 0 || width <= 0 || width > kMaxRopeWidth || width % 2 != 0) return;

    const int lane = int(threadIdx.x);
    const int segment = segments[row];
    const size_t offset = size_t(row) * size_t(width);
    if (segment < 0) {
        const float value = segment == -1 ? 0.0f : quiet_nan();
        for (int c = lane; c < width; c += kThreads) values[offset + size_t(c)] = value;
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
    const size_t at = offset + size_t(component);
    const float x = values[at];
    const float y = values[at + 1];
    if (ordinal == 0) {
        values[at] = x;
        values[at + 1] = y;
        return;
    }

    const float exponent = __fdiv_rn(float(component), float(width));
    const float theta = -__fdiv_rn(float(ordinal), powf(10'000.0f, exponent));
    float sin_theta, cos_theta;
    sincosf(theta, &sin_theta, &cos_theta);
    values[at] = __fsub_rn(__fmul_rn(x, cos_theta), __fmul_rn(y, sin_theta));
    values[at + 1] = __fadd_rn(__fmul_rn(x, sin_theta), __fmul_rn(y, cos_theta));
}

// Computes the cotangent of tanh(seed) and zeros padded rows.
extern "C" __global__ void cra_vjp_seed_fp32(
    const float* seed, const float* gradient, const int* segments,
    int rows, int width, float* out
) {
    const int row = int(blockIdx.x);
    if (blockIdx.y != 0 || blockIdx.z != 0 || row < 0 || row >= rows) return;
    if (!row_launch_ok(rows) || width <= 0 || width > kMaxRopeWidth) return;

    const int segment = segments[row];
    const size_t base = size_t(row) * size_t(width);
    const int lane = int(threadIdx.x);
    if (segment < 0) {
        const float value = segment == -1 ? 0.0f : quiet_nan();
        for (int c = lane; c < width; c += kThreads) out[base + size_t(c)] = value;
        return;
    }
    for (int c = lane; c < width; c += kThreads) {
        const size_t at = base + size_t(c);
        const float square = __fmul_rn(seed[at], seed[at]);
        const float derivative = __fsub_rn(1.0f, square);
        out[at] = __fmul_rn(gradient[at], derivative);
    }
}

// Reduces each column in ascending row order with one CTA and no atomics.
extern "C" __global__ void cra_vjp_sum_rows_fp32(
    const float* input, int rows, int width, float* output, int offset, int add
) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || blockIdx.z != 0 ||
        gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || !one_dimensional_block() ||
        rows <= 0 || width <= 0 || width > kThreads || offset < 0 ||
        offset > kMaxReductionOffset) return;

    const int lane = int(threadIdx.x);
    for (int c = lane; c < width; c += kThreads) {
        float sum = 0.0f;
        for (size_t row = 0; row < size_t(rows); ++row) {
            sum = __fadd_rn(sum, input[row * size_t(width) + size_t(c)]);
        }
        const size_t output_at = size_t(offset) + size_t(c);
        output[output_at] = add != 0 ? __fadd_rn(output[output_at], sum) : sum;
    }
}

// Scans the selected input in a host-bounded grid-stride loop. `failed` is
// caller-initialized and is only changed from zero to one on a detected error.
extern "C" __global__ void cra_vjp_check_fp32(
    const float* floats, const int* status, int count, int* failed
) {
    if (!one_dimensional_block() || gridDim.x == 0 || gridDim.y != 1 || gridDim.z != 1 ||
        count < 0 || failed == nullptr || ((floats == nullptr) == (status == nullptr))) return;

    const size_t first = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
    for (size_t i = first; i < size_t(count); i += stride) {
        bool bad;
        if (floats != nullptr) {
            const unsigned bits = __float_as_uint(floats[i]);
            bad = (bits & 0x7f800000u) == 0x7f800000u;
        } else {
            bad = status[i] != 0;
        }
        if (bad) atomicExch(failed, 1);
    }
}
