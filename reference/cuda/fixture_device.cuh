#pragma once

__global__ void fixed_fixture(Input* in, Tape* t, Output* out) { evaluate(*in, *t, *out); }

bool checked(cudaError_t code, const char* action) {
    if (code == cudaSuccess) return true;
    std::cerr << action << ": " << cudaGetErrorString(code) << '\n';
    return false;
}

struct Scratch {
    Input* in = nullptr;
    Tape* tape = nullptr;
    Output* out = nullptr;
    bool finish() {
        bool ok = true;
        if (out) ok = checked(cudaFree(out), "free fixture output") && ok;
        if (tape) ok = checked(cudaFree(tape), "free reverse tape") && ok;
        if (in) ok = checked(cudaFree(in), "free fixture input") && ok;
        out = nullptr;
        tape = nullptr;
        in = nullptr;
        return ok;
    }
    ~Scratch() { finish(); }
};

bool run_once(const Input& in, Output& out, size_t& live_free, size_t& total) {
    Scratch mem;
    if (!checked(cudaMalloc(&mem.in, sizeof(Input)), "allocate fixture input") ||
        !checked(cudaMalloc(&mem.tape, sizeof(Tape)), "allocate reverse tape") ||
        !checked(cudaMalloc(&mem.out, sizeof(Output)), "allocate fixture output") ||
        !checked(cudaMemcpy(mem.in, &in, sizeof(Input), cudaMemcpyHostToDevice), "copy input")) return false;
    fixed_fixture<<<1, 1>>>(mem.in, mem.tape, mem.out);
    const bool ok = checked(cudaGetLastError(), "launch fixed CRA fixture") &&
                    checked(cudaDeviceSynchronize(), "execute fixed CRA fixture") &&
                    checked(cudaMemGetInfo(&live_free, &total), "sample live device memory") &&
                    checked(cudaMemcpy(&out, mem.out, sizeof(Output), cudaMemcpyDeviceToHost), "copy output");
    return mem.finish() && ok;
}

bool run(const Input& in, Output& out, int repeats) {
    cudaDeviceProp prop{};
    if (!checked(cudaGetDeviceProperties(&prop, 0), "query CUDA device")) return false;
    if (prop.major != 8 || prop.minor != 0) {
        std::cerr << "expected SM80 on CUDA device 0\n";
        return false;
    }
    size_t live_free, total;
    if (!checked(cudaSetDevice(0), "select CUDA device") ||
        !checked(cudaDeviceSetLimit(cudaLimitStackSize, 8192), "bound fixture thread stack") ||
        !run_once(in, out, live_free, total)) return false;
    if (!valid_output(in, out)) return false;
    size_t baseline, total_base;
    if (!checked(cudaMemGetInfo(&baseline, &total_base), "sample warm device baseline")) return false;
    size_t min_free = baseline, min_live = live_free;
    constexpr size_t drift_limit = 4 * 1024 * 1024;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        Output actual;
        size_t reclaimed, total_after;
        if (!run_once(in, actual, live_free, total) ||
            !checked(cudaMemGetInfo(&reclaimed, &total_after), "sample released device memory")) return false;
        if (total != total_base || total_after != total_base ||
            (reclaimed < baseline && baseline - reclaimed > drift_limit)) {
            std::cerr << "device memory changed beyond warm baseline: iteration=" << i
                      << " baseline=" << baseline << " released=" << reclaimed << '\n';
            return false;
        }
        if (!same_output(in, out, actual)) {
            std::cerr << "fixture output changed at repetition " << i << '\n';
            return false;
        }
        if (reclaimed < min_free) min_free = reclaimed;
        if (live_free < min_live) min_live = live_free;
    }
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cerr << "fixture_device=" << prop.name << " warmups=1 repeats=" << repeats
              << " repeat_wall_ms=" << ms << " owned_scratch_bytes=" << sizeof(Input) + sizeof(Tape) + sizeof(Output)
              << " total_bytes=" << total_base << " baseline_free_bytes=" << baseline
              << " min_live_free_bytes=" << min_live << " min_released_free_bytes=" << min_free
              << " drift_limit_bytes=" << drift_limit << '\n';
    return true;
}
