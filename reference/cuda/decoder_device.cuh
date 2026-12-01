#pragma once

#ifdef __CUDACC__
__global__ void decoder_fixture(Input* in, Tape* tape, Output* out, AdamWStep* step) {
    evaluate_step(*in, *tape, *out, step);
}

bool checked(cudaError_t error, const char* action) {
    if (error == cudaSuccess) return true;
    std::cerr << action << ": " << cudaGetErrorString(error) << '\n';
    return false;
}

struct DeviceScratch {
    Input* input = nullptr;
    Tape* tape = nullptr;
    Output* output = nullptr;
    AdamWStep* step = nullptr;

    bool release() {
        bool ok = true;
        if (step) ok = checked(cudaFree(step), "free AdamW scratch") && ok;
        if (output) ok = checked(cudaFree(output), "free decoder output") && ok;
        if (tape) ok = checked(cudaFree(tape), "free decoder tape") && ok;
        if (input) ok = checked(cudaFree(input), "free decoder input") && ok;
        step = nullptr;
        output = nullptr;
        tape = nullptr;
        input = nullptr;
        return ok;
    }

    ~DeviceScratch() { release(); }
};

bool run(Input& in, Output& out, AdamWStep* step) {
    cudaDeviceProp prop{};
    if (!checked(cudaGetDeviceProperties(&prop, 0), "query decoder device")) return false;
    if (prop.major != 8 || prop.minor != 0) {
        std::cerr << "expected SM80 on CUDA device 0\n";
        return false;
    }
    DeviceScratch scratch;
    if (!checked(cudaSetDevice(0), "select decoder device") ||
        !checked(cudaDeviceSetLimit(cudaLimitStackSize, 16384), "set decoder stack limit") ||
        !checked(cudaMalloc(&scratch.input, sizeof(Input)), "allocate decoder input") ||
        !checked(cudaMalloc(&scratch.tape, sizeof(Tape)), "allocate decoder tape") ||
        !checked(cudaMalloc(&scratch.output, sizeof(Output)), "allocate decoder output") ||
        (step && !checked(cudaMalloc(&scratch.step, sizeof(AdamWStep)), "allocate AdamW scratch")) ||
        !checked(cudaMemcpy(scratch.input, &in, sizeof(Input), cudaMemcpyHostToDevice), "copy decoder input")) return false;
    decoder_fixture<<<1, 1>>>(scratch.input, scratch.tape, scratch.output, scratch.step);
    const bool ok = checked(cudaGetLastError(), "launch decoder fixture") &&
                    checked(cudaDeviceSynchronize(), "execute decoder fixture") &&
                    checked(cudaMemcpy(&out, scratch.output, sizeof(Output), cudaMemcpyDeviceToHost), "copy decoder output") &&
                    (!step || (checked(cudaMemcpy(step, scratch.step, sizeof(AdamWStep), cudaMemcpyDeviceToHost), "copy AdamW result") &&
                               checked(cudaMemcpy(&in, scratch.input, sizeof(Input), cudaMemcpyDeviceToHost), "copy updated weights")));
    return scratch.release() && ok;
}
constexpr char Backend[] = "cuda-sm80-";
#else
bool run(Input& in, Output& out, AdamWStep* step) {
    auto tape = std::unique_ptr<Tape>(new Tape);
    evaluate_step(in, *tape, out, step);
    return true;
}
constexpr char Backend[] = "host-";
#endif
