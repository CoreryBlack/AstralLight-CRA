// Device-resident, flat FP32 AdamW update for the general CRA training path.
// Build trusted PTX with:
//   nvcc --ptx --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
//     crates/cra-gpu/kernels/general_adamw.cu -o general_adamw.ptx
// Do not use --use_fast_math. Host code validates the scalar ABI and extents.
#include <math.h>
#include <stdint.h>

#define CRA_ADAMW_THREADS 256

__device__ __forceinline__ bool cra_adamw_finite64(double x) {
    return (__double_as_longlong(x) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// Scaled sum-of-squares pair (scale, sumsq): ||x|| = scale * sqrt(sumsq).
// Inputs are nonnegative finite magnitudes; branches avoid division by zero.
__device__ __forceinline__ void cra_adamw_lassq_add(
    double* scale, double* sumsq, double magnitude) {
    if (magnitude == 0.0) return;
    if (*scale == 0.0) {
        *scale = magnitude;
        *sumsq = 1.0;
    } else if (*scale < magnitude) {
        const double ratio = __ddiv_rn(*scale, magnitude);
        *sumsq = __dadd_rn(1.0, __dmul_rn(*sumsq, __dmul_rn(ratio, ratio)));
        *scale = magnitude;
    } else {
        const double ratio = __ddiv_rn(magnitude, *scale);
        *sumsq = __dadd_rn(*sumsq, __dmul_rn(ratio, ratio));
    }
}

__device__ __forceinline__ void cra_adamw_lassq_combine(
    double* scale, double* sumsq, double other_scale, double other_sumsq) {
    if (other_scale == 0.0) return;
    if (*scale == 0.0) {
        *scale = other_scale;
        *sumsq = other_sumsq;
    } else if (*scale < other_scale) {
        const double ratio = __ddiv_rn(*scale, other_scale);
        *sumsq = __dadd_rn(other_sumsq, __dmul_rn(*sumsq, __dmul_rn(ratio, ratio)));
        *scale = other_scale;
    } else {
        const double ratio = __ddiv_rn(other_scale, *scale);
        *sumsq = __dadd_rn(*sumsq, __dmul_rn(other_sumsq, __dmul_rn(ratio, ratio)));
    }
}

// First reduction stage: one CTA for each 256-element gradient block. Each
// FP32 input is widened before any square, so FP32 overflow/underflow is avoided.
extern "C" __global__ void cra_general_adamw_norm_partials_fp32(
    const float* gradients,
    uint64_t count,
    double* partials) {
    const int lane = threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * CRA_ADAMW_THREADS;
    __shared__ double scales[CRA_ADAMW_THREADS];
    __shared__ double sumsqs[CRA_ADAMW_THREADS];
    __shared__ int bads[CRA_ADAMW_THREADS];
    double scale = 0.0;
    double sumsq = 1.0;
    int bad = 0;
    for (uint64_t index = uint64_t(blockIdx.x) * CRA_ADAMW_THREADS + lane;
         index < count; index += stride) {
        const float gradient = gradients[index];
        if (!cra_adamw_finite(gradient)) {
            bad = 1;
            continue;
        }
        const double magnitude = fabs(double(gradient));
        cra_adamw_lassq_add(&scale, &sumsq, magnitude);
    }
    scales[lane] = scale;
    sumsqs[lane] = sumsq;
    bads[lane] = bad;
    __syncthreads();
    for (int offset = CRA_ADAMW_THREADS / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            bads[lane] |= bads[lane + offset];
            cra_adamw_lassq_combine(&scales[lane], &sumsqs[lane],
                                    scales[lane + offset], sumsqs[lane + offset]);
        }
        __syncthreads();
    }
    if (lane == 0) {
        if (bads[0]) {
            const double nan = __longlong_as_double(0x7ff8000000000000ULL);
            partials[2 * uint64_t(blockIdx.x)] = nan;
            partials[2 * uint64_t(blockIdx.x) + 1] = nan;
        } else {
            partials[2 * uint64_t(blockIdx.x)] = scales[0];
            partials[2 * uint64_t(blockIdx.x) + 1] = sumsqs[0];
        }
    }
}

// Final reduction stage. It writes norm, FP32 clipping scale widened to f64,
// and status (0 valid / 1 invalid) into a three-element f64 result buffer.
extern "C" __global__ void cra_general_adamw_norm_finish_fp32(
    const double* partials,
    uint64_t block_count,
    double max_grad_norm,
    double* result) {
    const int lane = threadIdx.x;
    double scale = 0.0;
    double sumsq = 1.0;
    int bad = 0;
    for (uint64_t block = lane; block < block_count; block += CRA_ADAMW_THREADS) {
        const double other_scale = partials[2 * block];
        const double other_sumsq = partials[2 * block + 1];
        if (!cra_adamw_finite64(other_scale) || !cra_adamw_finite64(other_sumsq) ||
            other_scale < 0.0 || other_sumsq < 0.0) {
            bad = 1;
            continue;
        }
        cra_adamw_lassq_combine(&scale, &sumsq, other_scale, other_sumsq);
    }
    __shared__ double scales[CRA_ADAMW_THREADS];
    __shared__ double sumsqs[CRA_ADAMW_THREADS];
    __shared__ int bads[CRA_ADAMW_THREADS];
    scales[lane] = scale;
    sumsqs[lane] = sumsq;
    bads[lane] = bad;
    __syncthreads();
    for (int offset = CRA_ADAMW_THREADS / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            bads[lane] |= bads[lane + offset];
            cra_adamw_lassq_combine(&scales[lane], &sumsqs[lane],
                                    scales[lane + offset], sumsqs[lane + offset]);
        }
        __syncthreads();
    }
    if (lane == 0) {
        bool invalid = bads[0] || !cra_adamw_finite64(max_grad_norm) ||
                       max_grad_norm <= 0.0;
        const double norm = scales[0] == 0.0
            ? 0.0
            : __dmul_rn(scales[0], __dsqrt_rn(sumsqs[0]));
        invalid |= !cra_adamw_finite64(norm);
        double clip64 = 1.0;
        if (!invalid && norm > max_grad_norm) {
            clip64 = __ddiv_rn(max_grad_norm, norm);
        }
        // Round toward zero so the FP32 scale cannot exceed the requested
        // norm ratio when the f64 quotient lies between adjacent f32 values.
        const float clip32 = __double2float_rd(clip64);
        invalid |= !cra_adamw_finite64(clip64) || clip64 <= 0.0 ||
                   !cra_adamw_finite(clip32) || (clip64 > 0.0 && clip32 == 0.0f);
        if (invalid) {
            const double nan = __longlong_as_double(0x7ff8000000000000ULL);
            result[0] = nan;
            result[1] = nan;
            result[2] = 1.0;
        } else {
            result[0] = norm;
            result[1] = double(clip32);
            result[2] = 0.0;
        }
    }
}

__device__ __forceinline__ bool cra_adamw_finite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool cra_adamw_element(
    float parameter,
    float gradient,
    float moment1,
    float moment2,
    bool decay,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    float bias1,
    float bias2,
    float clipping_scale,
    float* parameter_next,
    float* moment1_next,
    float* moment2_next) {
    if (!cra_adamw_finite(parameter) || !cra_adamw_finite(gradient) ||
        !cra_adamw_finite(moment1) || !cra_adamw_finite(moment2)) return false;

    // Fixed FP32 operation order; PTX is compiled without contraction.
    const float clipped = __fmul_rn(gradient, clipping_scale);
    const float m = __fadd_rn(__fmul_rn(beta1, moment1),
                              __fmul_rn(__fsub_rn(1.0f, beta1), clipped));
    const float clipped_square = __fmul_rn(clipped, clipped);
    const float v = __fadd_rn(__fmul_rn(beta2, moment2),
                              __fmul_rn(__fsub_rn(1.0f, beta2), clipped_square));
    if (!cra_adamw_finite(clipped) || !cra_adamw_finite(m) ||
        !cra_adamw_finite(v) || v < 0.0f) return false;

    const float corrected_m = __fdiv_rn(m, bias1);
    const float corrected_v = __fdiv_rn(v, bias2);
    if (!cra_adamw_finite(corrected_m) || !cra_adamw_finite(corrected_v) ||
        corrected_v < 0.0f) return false;
    const float denominator = __fadd_rn(__fsqrt_rn(corrected_v), epsilon);
    const float adaptive = __fdiv_rn(corrected_m, denominator);
    const float decay_factor = decay
        ? __fsub_rn(1.0f, __fmul_rn(learning_rate, weight_decay))
        : 1.0f;
    const float decayed = __fmul_rn(decay_factor, parameter);
    const float updated = __fsub_rn(decayed, __fmul_rn(learning_rate, adaptive));
    if (!cra_adamw_finite(denominator) || denominator <= 0.0f ||
        !cra_adamw_finite(adaptive) || !cra_adamw_finite(decay_factor) ||
        !cra_adamw_finite(updated)) return false;

    *parameter_next = updated;
    *moment1_next = m;
    *moment2_next = v;
    return true;
}

// One shared status word. The host clears it on the same stream before this
// read-only pass, then checks it before submitting the optimizer replay.
extern "C" __global__ void cra_general_adamw_preflight_fp32(
    const float* parameters,
    const float* gradients,
    const float* moment1,
    const float* moment2,
    const uint32_t* decay_mask,
    uint64_t count,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    float bias1,
    float bias2,
    float clipping_scale,
    int32_t* status) {
    const uint64_t index = uint64_t(blockIdx.x) * CRA_ADAMW_THREADS + threadIdx.x;
    bool bad = false;
    if (index < count) {
        float p_next, m_next, v_next;
        const bool decay = ((decay_mask[index >> 5] >> (index & 31)) & 1u) != 0;
        bad = !cra_adamw_element(parameters[index], gradients[index], moment1[index],
                                 moment2[index], decay, learning_rate, beta1,
                                 beta2, epsilon, weight_decay, bias1, bias2,
                                 clipping_scale, &p_next, &m_next, &v_next);
    }
    if (bad) atomicExch(status, 1);
}

// Replay only after every preflight CTA reported valid. The arrays stay on the
// device between steps; this kernel is one launch over the packed parameter set.
extern "C" __global__ void cra_general_adamw_commit_fp32(
    float* parameters,
    const float* gradients,
    float* moment1,
    float* moment2,
    const uint32_t* decay_mask,
    uint64_t count,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    float bias1,
    float bias2,
    float clipping_scale) {
    const uint64_t index = uint64_t(blockIdx.x) * CRA_ADAMW_THREADS + threadIdx.x;
    if (index >= count) return;
    float p_next, m_next, v_next;
    // The preflight checked this exact operation sequence. A later asynchronous
    // device fault is reported by a subsequent stream synchronization.
    const bool decay = ((decay_mask[index >> 5] >> (index & 31)) & 1u) != 0;
    if (cra_adamw_element(parameters[index], gradients[index], moment1[index],
                          moment2[index], decay, learning_rate, beta1,
                          beta2, epsilon, weight_decay, bias1, bias2,
                          clipping_scale, &p_next, &m_next, &v_next)) {
        parameters[index] = p_next;
        moment1[index] = m_next;
        moment2[index] = v_next;
    }
}
