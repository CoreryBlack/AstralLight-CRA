#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEVICE __device__
#define HOST_DEVICE __host__ __device__
#else
#define DEVICE
#define HOST_DEVICE
#endif

#include "fixture_precision.cuh"

namespace {
using precision::Real;
constexpr int D = 4, K = 4, V = 2, H = 3, J = 3, Pool = 2, Slots = 3, Heads = 2;
constexpr int Rows = 8, MaxRounds = 2, MaxPairs = 8;
constexpr int MaxReads = 2 * Rows * Heads * MaxRounds * Slots;
constexpr int MaxTrace = MaxReads * (Rows + MaxPairs + 1 + V + H) + 2 * Rows * Heads * (Slots + V);
constexpr int MaxLeaves = 512, MaxNodes = 1 << 18;

#include "fixture_tape.cuh"
#include "fixed_attention.cuh"

struct Input {
    int lengths[2], rounds, pair, shortlist, cap, leaves;
    int replay_reads;
    Selection replay[MaxReads];
    Real rope;
    DEVICE const Selection* scheduled(int index) const { return replay_reads ? &replay[index] : nullptr; }
    long long segment[2 * Rows];
    Real cotangent[2 * Rows * D], values[MaxLeaves];
#ifdef CRA_FIXTURE_BF16
    Real halfway[2] = {1.00390625f, 1.01171875f};
#endif
};

struct Output {
    static constexpr bool RecordTrace = true, RecordDiagnostics = false;
    int trace_count, read_count, projections, nodes, bf16_casts;
    int shadow_nodes, shadow_projections;
    Real increments[2 * Rows * D], trace[MaxTrace], gradients[MaxLeaves];
    Selection reads[MaxReads];
};

DEVICE void evaluate_pass(const Input& in, Tape& t, Output& out, bool quantize, bool reverse) {
    t.count = t.bf16_casts = 0;
    t.overflow = false;
    t.quantize = quantize;
#ifdef CRA_FIXTURE_BF16
    // Read the two halfway values at runtime so the device cannot constant-fold the witness.
    const volatile Real* halfway = in.halfway;
    if (quantize && (precision::round_operand(halfway[0]) != 1.0f ||
        precision::round_operand(halfway[1]) != 1.015625f)) {
        out.nodes = -1;
        return;
    }
#endif
    t.push(0);
    for (int i = 0; i < in.leaves; ++i) t.push(in.values[i]);
    int next = 1 + D * (in.lengths[0] + in.lengths[1]);
    const Weights weights[Heads] = {Weights(next, in.pair), Weights(next, in.pair)};
    out.trace_count = out.read_count = out.projections = 0;
    int start = 0;
    for (int sample = 0; sample < 2; ++sample) {
        Projection rows[Heads][Rows];
        for (int row = 0; row < in.lengths[sample]; ++row) {
            const int offset = (start + row) * D;
            const long long segment = in.segment[start + row];
            for (int d = 0; d < D; ++d) out.increments[offset + d] = 0;
            if (segment == -1) continue;
            int prefix[Rows], n = 0;
            for (int i = 0; i <= row; ++i)
                if (in.segment[start + i] == segment) prefix[n++] = i;
            Vec<D> x;
            for (int d = 0; d < D; ++d) x[d] = 1 + offset + d;
            Vec<Heads * V> merged;
            for (int h = 0; h < Heads; ++h) {
                const auto v = read_head(t, out, in, weights[h], rows[h], prefix, n, x);
                for (int i = 0; i < V; ++i) merged[h * V + i] = v[i];
            }
            const auto y = t.project<D>(next, merged);
            for (int d = 0; d < D; ++d) {
                out.increments[offset + d] = t.val(y[d]);
                t.nodes[y[d]].grad = in.cotangent[offset + d];
            }
        }
        start += in.lengths[sample];
    }
    if (reverse && !t.overflow) t.backward();
    if (reverse)
        for (int i = 0; i < in.leaves; ++i) out.gradients[i] = t.nodes[i + 1].grad;
    out.nodes = t.overflow ? 0 : t.count;
    out.bf16_casts = t.bf16_casts;
}

DEVICE void evaluate(Input& in, Tape& t, Output& out) {
    out.shadow_nodes = out.shadow_projections = 0;
#ifdef CRA_FIXTURE_FP32_SELECTION
    // Keep the complete FP32 state ancestry, not just the final sort.
    // Reuse the tape and output slots across passes; save only pair IDs.
    evaluate_pass(in, t, out, false, false);
    if (out.nodes <= 0) return;
    out.shadow_nodes = out.nodes;
    out.shadow_projections = out.projections;
    in.replay_reads = out.read_count;
    for (int i = 0; i < out.read_count; ++i) in.replay[i] = out.reads[i];
    evaluate_pass(in, t, out, true, true);
    in.replay_reads = 0;
#elif defined(CRA_FIXTURE_BF16)
    evaluate_pass(in, t, out, true, true);
#else
    evaluate_pass(in, t, out, false, true);
#endif
}

bool valid_output(const Input& in, const Output& out) {
    auto finite = [](const Real* values, int n) {
        for (int i = 0; i < n; ++i) if (!std::isfinite(values[i])) return false;
        return true;
    };
    if (out.nodes <= 0) {
        std::cerr << (out.nodes == 0 ? "fixed CRA reverse tape exhausted\n" : "BF16 rounding witness failed\n");
        return false;
    }
    if (out.trace_count < 0 || out.trace_count > MaxTrace || out.read_count < 0 || out.read_count > MaxReads ||
        !finite(out.increments, (in.lengths[0] + in.lengths[1]) * D) ||
        !finite(out.trace, out.trace_count) || !finite(out.gradients, in.leaves)) {
        std::cerr << "invalid fixed CRA fixture output\n";
        return false;
    }
    for (int i = 0; i < out.read_count; ++i) {
        if (out.reads[i].count < 0 || out.reads[i].count > in.cap) {
            std::cerr << "invalid fixed CRA relation count\n";
            return false;
        }
    }
    return true;
}

bool same_output(const Input& in, const Output& a, const Output& b) {
    if (!valid_output(in, b) || a.nodes != b.nodes || a.projections != b.projections ||
        a.shadow_nodes != b.shadow_nodes || a.shadow_projections != b.shadow_projections ||
        a.bf16_casts != b.bf16_casts || a.trace_count != b.trace_count || a.read_count != b.read_count) return false;
    const auto equal = [](const Real* a, const Real* b, int count) {
        for (int i = 0; i < count; ++i) if (a[i] != b[i]) return false;
        return true;
    };
    for (int i = 0; i < a.read_count; ++i) {
        if (a.reads[i].count != b.reads[i].count) return false;
        for (int j = 0; j < a.reads[i].count; ++j) {
            const Pair p = a.reads[i].pairs[j], q = b.reads[i].pairs[j];
            if (p.left != q.left || p.right != q.right) return false;
        }
    }
    return equal(a.increments, b.increments, (in.lengths[0] + in.lengths[1]) * D) &&
           equal(a.trace, b.trace, a.trace_count) && equal(a.gradients, b.gradients, in.leaves);
}

#ifdef __CUDACC__
#include "fixture_device.cuh"
constexpr char BackendPrefix[] = "cuda-sm80-";
#else
bool run(Input& in, Output& out, int repeats) {
    auto tape = std::unique_ptr<Tape>(new Tape);
    evaluate(in, *tape, out);
    if (!valid_output(in, out)) return false;
    for (int i = 0; i < repeats; ++i) {
        Output actual;
        evaluate(in, *tape, actual);
        if (!same_output(in, out, actual)) {
            std::cerr << "fixture output changed at repetition " << i << '\n';
            return false;
        }
    }
    return true;
}
constexpr char BackendPrefix[] = "host-";
#endif

bool read_replay(Input& in, std::istream& s) {
    s >> std::ws;
    if (s.eof()) return !s.bad();
#ifdef CRA_FIXTURE_FP32_SELECTION
    // P3 must produce its own FP32 indices, never accept an external schedule.
    (void)in;
    return false;
#else
    std::string tag;
    if (!(s >> tag >> in.replay_reads) || tag != "replay" || in.replay_reads < 0 || in.replay_reads > MaxReads)
        return false;
    int start = 0, read = 0;
    for (int sample = 0; sample < 2; ++sample) {
        for (int row = 0; row < in.lengths[sample]; ++row) {
            const auto segment = in.segment[start + row];
            if (segment == -1) continue;
            for (int i = 0; i < Heads * Slots * in.rounds; ++i) {
                if (read >= in.replay_reads) return false;
                auto& list = in.replay[read++];
                if (!(s >> list.count) || list.count < 0 || list.count > in.cap || (!in.pair && list.count))
                    return false;
                for (int j = 0; j < list.count; ++j) {
                    auto& [l, r] = list.pairs[j];
                    if (!(s >> l >> r) || l == r || l < 0 || r < 0 || l > row || r > row ||
                        in.segment[start + l] != segment || in.segment[start + r] != segment) return false;
                    for (int k = 0; k < j; ++k)
                        if (list.pairs[k].left == l && list.pairs[k].right == r) return false;
                }
            }
        }
        start += in.lengths[sample];
    }
    s >> std::ws;
    return read == in.replay_reads && s.eof() && !s.bad();
#endif
}

bool read_input(Input& in) {
    auto& s = std::cin;
    if (!(s >> in.lengths[0] >> in.lengths[1] >> in.rounds >> in.rope >> in.pair >> in.shortlist >> in.cap)) return false;
    for (int len : in.lengths) if (len < 1 || len > Rows) return false;
    if (in.rounds < 1 || in.rounds > MaxRounds || !std::isfinite(in.rope) ||
        (in.rope != 0 && in.rope <= 1) || (in.pair != 0 && in.pair != 1) ||
        in.shortlist < 1 || in.shortlist > Rows || in.cap < 1 || in.cap > MaxPairs) return false;
    const int rows = in.lengths[0] + in.lengths[1];
    for (int i = 0; i < rows; ++i)
        if (!(s >> in.segment[i]) || in.segment[i] < -1 || in.segment[i] > 0xffffffffLL) return false;
    for (int i = 0; i < rows * D; ++i)
        if (!(s >> in.cotangent[i]) || !std::isfinite(in.cotangent[i])) return false;
    int cursor = 1 + rows * D;
    for (int h = 0; h < Heads; ++h) { const Weights w(cursor, in.pair); (void)w; }
    in.leaves = cursor - 1 + D * Heads * V;
    if (in.leaves > MaxLeaves) return false;
    for (int i = 0; i < in.leaves; ++i)
        if (!(s >> in.values[i]) || !std::isfinite(in.values[i])) return false;
    return read_replay(in, s);
}

void print(const Real* values, int n) {
    std::cout << n;
    for (int i = 0; i < n; ++i) std::cout << ' ' << values[i];
    std::cout << '\n';
}
} // namespace

int repeat_count() {
    const char* start = std::getenv("CRA_FIXED_REPEATS");
    if (!start) return 1;
    const char* end = start;
    while (*end) ++end;
    int count;
    const auto parsed = std::from_chars(start, end, count);
    return parsed.ec == std::errc{} && parsed.ptr == end && count >= 1 && count <= 64 ? count : 0;
}

int main() {
    const int repeats = repeat_count();
    if (!repeats) {
        std::cerr << "CRA_FIXED_REPEATS must be in 1..64\n";
        return 2;
    }
    Input in{};
    if (!read_input(in)) {
        std::cerr << "invalid fixed CRA fixture\n";
        return 2;
    }
    Output out;
    if (!run(in, out, repeats)) return 3;
    if (out.shadow_projections)
        std::cerr << "selection_shadow_projections=" << out.shadow_projections
                  << " selection_shadow_tape_nodes=" << out.shadow_nodes << '\n';
    std::cout << std::setprecision(std::numeric_limits<Real>::max_digits10);
    std::cout << BackendPrefix << precision::Name << ' ' << out.nodes << ' ' << out.projections << '\n';
    print(out.increments, (in.lengths[0] + in.lengths[1]) * D);
    print(out.trace, out.trace_count);
    std::cout << out.read_count;
    for (int i = 0; i < out.read_count; ++i) {
        const Selection& r = out.reads[i];
        std::cout << ' ' << r.count;
        for (int j = 0; j < r.count; ++j) std::cout << ' ' << r.pairs[j].left << ' ' << r.pairs[j].right;
    }
    std::cout << '\n';
    print(out.gradients, in.leaves);
    std::cout << out.bf16_casts << '\n';
    return std::cout ? 0 : 5;
}
