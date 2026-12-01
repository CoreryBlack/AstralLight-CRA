#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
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
constexpr int D = 8, K = 4, V = 4, H = 4, J = 3, Pool = 4, Slots = 3, Heads = 2;
constexpr int Rows = 9, Blocks = 4, Ffn = 16, Vocab = 29, MaxPairs = 4;
constexpr int MaxLeaves = 4800, MaxNodes = 1 << 20;
constexpr int MaxReads = 3 * 2 * Rows * Heads * 2 * Slots;
constexpr Real Rope = 10000, Epsilon = Real(1e-5);

#include "fixture_tape.cuh"
#include "fixed_attention.cuh"

struct Block {
    Id norm_attn, norm_ffn, output, gate, up, down;
    Weights heads[Heads];
};

struct Row { int token; long long segment; };
#include "decoder_diagnostics.cuh"

struct Input {
    int arm, length[2], leaves;
    bool trace;
#if defined(CRA_FIXTURE_BF16)
    int replay_reads;
    Selection replay[MaxReads];
#endif
    bool decay[MaxLeaves];
    Row batch[2][Rows];
    Id embedding, final_norm;
    Block blocks[Blocks];
    Real values[MaxLeaves];
};

struct Output {
    static constexpr bool RecordTrace = false, RecordDiagnostics = true;
    int nodes, stages, read_count, sample_reads[2], projections, casts, shadow_projections;
    Diagnostics diagnostics;
    Real loss, logits[2][Rows][Vocab], gradients[MaxLeaves];
    int targets[2][Rows];
    Selection reads[MaxReads];
};

struct FixedControl {
    bool pair = true;
    int rounds = 2, shortlist = 3, cap = MaxPairs;
    Real rope = Rope;
    const Input& input;
    DEVICE const Selection* scheduled(int index) const {
#if defined(CRA_FIXTURE_BF16)
        return input.replay_reads ? &input.replay[index] : nullptr;
#else
        (void)index;
        return nullptr;
#endif
    }
};

HOST_DEVICE bool selected(int block) { return block != 2; }

DEVICE Vec<D> rms(Tape& tape, const Vec<D>& x, Id weights) {
    const Id sum = tape.dot(x, x);
    const Real inv = 1 / precision::root(tape.val(sum) / D + Epsilon);
    const Id scale = tape.push(inv, sum, 0, -Real(0.5) * inv * inv * inv / D);
    Vec<D> y;
    for (int i = 0; i < D; ++i) y[i] = tape.mul(tape.mul(x[i], weights + i), scale);
    return y;
}

DEVICE int prefix_for(const Row* sample, int row, int (&prefix)[Rows]) {
    int count = 0;
    for (int i = 0; i <= row; ++i)
        if (sample[i].segment == sample[row].segment) prefix[count++] = i;
    return count;
}

DEVICE Vec<V> dense_head(Tape& t, const Weights& w, Projection* rows,
                         const int* prefix, int count, const Vec<D>& x) {
    Projection& current = rows[prefix[count - 1]];
    current.key = t.project<K>(w.key, x);
    current.value = t.project<V>(w.value, x);
    auto q = t.project<K>(w.query, x);
    t.rope(current.key, count - 1, Rope);
    t.rope(q, count - 1, Rope);
    Id scores[Rows];
    for (int i = 0; i < count; ++i)
        scores[i] = t.scale(t.dot(q, rows[prefix[i]].key), 1 / precision::root(K));
    t.softmax(scores, count);
    Vec<V> value{};
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < V; ++j)
            value[j] = t.add(value[j], t.mul(scores[i], rows[prefix[i]].value[j]));
    return value;
}

DEVICE void stage(Tape& t, Output& out, const Input& in, int sample_index, int block_index,
                  bool cra, Vec<D>* state) {
    const auto& block = in.blocks[block_index];
    const auto& sample = in.batch[sample_index];
    const int length = in.length[sample_index];
    const FixedControl control{true, 2, 3, MaxPairs, Rope, in};
    Projection cache[Heads][Rows];
    for (int row = 0; row < length; ++row) {
        if (sample[row].token < 0) continue;
        int prefix[Rows];
        const int count = prefix_for(sample, row, prefix);
        const auto x = rms(t, state[row], block.norm_attn);
        Vec<D> merged;
        for (int head = 0; head < Heads; ++head) {
            if (out.diagnostics.enabled) out.diagnostics.at = {sample_index, block_index + 1, row, head};
            const auto pooled = cra
                ? read_head(t, out, control, block.heads[head], cache[head], prefix, count, x)
                : dense_head(t, block.heads[head], cache[head], prefix, count, x);
            for (int i = 0; i < V; ++i) merged[head * V + i] = pooled[i];
        }
        const auto attention = t.project<D>(block.output, merged);
        for (int i = 0; i < D; ++i) state[row][i] = t.add(state[row][i], attention[i]);
        const auto f = rms(t, state[row], block.norm_ffn);
        const auto g = t.project<Ffn>(block.gate, f);
        const auto up = t.project<Ffn>(block.up, f);
        Vec<Ffn> hidden;
        for (int i = 0; i < Ffn; ++i) hidden[i] = t.mul(t.mul(t.sigmoid(g[i]), g[i]), up[i]);
        const auto delta = t.project<D>(block.down, hidden);
        for (int i = 0; i < D; ++i) state[row][i] = t.add(state[row][i], delta[i]);
    }
}

DEVICE int target(const Row* sample, int length, int row) {
    if (sample[row].token >= 0)
        for (int i = row + 1; i < length; ++i)
            if (sample[i].segment == sample[row].segment) return sample[i].token;
    return -1;
}

DEVICE Real seed_loss(Tape& t, const Vec<Vocab>& logits, int label, Real inv_count) {
    Real max = t.val(logits[0]);
    for (int i = 1; i < Vocab; ++i) max = precision::maximum(max, t.val(logits[i]));
    Real p[Vocab], sum = 0;
    for (int i = 0; i < Vocab; ++i) {
        p[i] = precision::exponent(t.val(logits[i]) - max);
        sum += p[i];
    }
    for (int i = 0; i < Vocab; ++i) t.nodes[logits[i]].grad = (p[i] / sum - (i == label)) * inv_count;
    return precision::logarithm(sum) + (max - t.val(logits[label]));
}

DEVICE void evaluate_pass(const Input& in, Tape& t, Output& out, bool quantize, bool reverse, bool trace) {
    t.count = t.bf16_casts = 0;
    t.overflow = false;
    t.quantize = quantize;
    out.diagnostics.enabled = trace;
    out.diagnostics.head_count = 0;
    t.push(0);
    for (int i = 0; i < in.leaves; ++i) t.push(in.values[i]);
    out.nodes = out.read_count = out.projections = 0;
    out.stages = Blocks + (in.arm == 1 ? 3 : 0);
    int targets = 0;
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < in.length[s]; ++i) {
            out.targets[s][i] = target(in.batch[s], in.length[s], i);
            targets += out.targets[s][i] >= 0;
        }
    if (!targets) return;
    out.loss = 0;
    const Real inv_count = Real(1) / targets;
    for (int s = 0; s < 2; ++s) {
        const auto& sample = in.batch[s];
        const int initial_reads = out.read_count;
        Vec<D> state[Rows]{};
        for (int i = 0; i < in.length[s]; ++i)
            if (sample[i].token >= 0)
                for (int d = 0; d < D; ++d) state[i][d] = in.embedding + sample[i].token * D + d;
        for (int b = 0; b < Blocks; ++b) {
            const int executions = in.arm == 1 && selected(b) ? 2 : 1;
            for (int e = 0; e < executions; ++e)
                stage(t, out, in, s, b, in.arm == 2 && selected(b), state);
        }
        out.sample_reads[s] = out.read_count - initial_reads;
        for (int i = 0; i < in.length[s]; ++i) {
            Vec<Vocab> logits{};
            if (sample[i].token >= 0)
                logits = t.project<Vocab>(in.embedding, rms(t, state[i], in.final_norm));
            for (int j = 0; j < Vocab; ++j) out.logits[s][i][j] = t.val(logits[j]);
            if (reverse && out.targets[s][i] >= 0 && !t.overflow)
                out.loss += seed_loss(t, logits, out.targets[s][i], inv_count);
        }
    }
    if (t.overflow) return;
    if (reverse) {
        out.loss *= inv_count;
        t.backward();
        for (int i = 0; i < in.leaves; ++i) out.gradients[i] = t.nodes[i + 1].grad;
    }
    out.casts = t.bf16_casts;
    out.nodes = t.count;
}

DEVICE void evaluate(Input& in, Tape& t, Output& out) {
    out.shadow_projections = 0;
#ifdef CRA_FIXTURE_FP32_SELECTION
    // A full independent state trajectory must precede the mixed pass.
    evaluate_pass(in, t, out, false, false, false);
    if (!out.nodes) return;
    out.shadow_projections = out.projections;
    in.replay_reads = out.read_count;
    for (int i = 0; i < out.read_count; ++i) in.replay[i] = out.reads[i];
    evaluate_pass(in, t, out, true, true, in.trace);
    in.replay_reads = 0;
#elif defined(CRA_FIXTURE_BF16)
    evaluate_pass(in, t, out, true, true, in.trace);
#else
    evaluate_pass(in, t, out, false, true, in.trace);
#endif
}

#include "decoder_adamw.cuh"
#include "decoder_device.cuh"

struct Leaf { Id* id; int elements; bool decay; };

std::map<std::string, Leaf> inventory(Input& in) {
    std::map<std::string, Leaf> leaves;
    auto add = [&](const std::string& name, Id& id, int n, bool matrix = true) {
        leaves.emplace(name, Leaf{&id, n, matrix});
    };
    add("embedding.weight", in.embedding, Vocab * D);
    add("final_norm", in.final_norm, D, false);
    for (int b = 0; b < Blocks; ++b) {
        Block& w = in.blocks[b];
        const std::string base = "block." + std::to_string(b + 1);
        add(base + ".attention_norm", w.norm_attn, D, false);
        add(base + ".ffn_norm", w.norm_ffn, D, false);
        add(base + ".attention.output", w.output, D * D);
        add(base + ".ffn.gate", w.gate, Ffn * D);
        add(base + ".ffn.up", w.up, Ffn * D);
        add(base + ".ffn.down", w.down, D * Ffn);
        for (int h = 0; h < Heads; ++h) {
            Weights& a = w.heads[h];
            const std::string head = base + ".attention.head." + std::to_string(h);
            add(head + ".query", a.query, K * D);
            add(head + ".key", a.key, K * D);
            add(head + ".value", a.value, V * D);
            if (in.arm != 2 || !selected(b)) continue;
            add(head + ".slot.0.embedding", a.slot_ids, H, false);
            // The following two slots are adjacent to slot 0 in lexicographic ABI order.
            for (int s = 1; s < Slots; ++s)
                leaves.emplace(head + ".slot." + std::to_string(s) + ".embedding", Leaf{nullptr, H, false});
            add(head + ".state_query", a.state_query, K * H);
            add(head + ".slot_initial", a.init, H * D);
            add(head + ".pair_left", a.left, J * K);
            add(head + ".pair_right", a.right, J * K);
            add(head + ".pair_query", a.pair_query, J * (D + H));
            add(head + ".pair_value", a.pair_value, V * (2 * V + J));
            add(head + ".pair_gate", a.pair_gate, D + H);
            add(head + ".pair_bias", a.pair_bias, 1, false);
            add(head + ".write_gate", a.write_gate, H * (D + H + V));
            add(head + ".write_delta", a.delta, H * V);
            add(head + ".write_bias", a.write_bias, H, false);
            add(head + ".pool_input", a.pool_input, Pool * D);
            add(head + ".pool_state", a.pool_state, Pool * H);
        }
    }
    return leaves;
}

#if defined(CRA_FIXTURE_BF16) && !defined(CRA_FIXTURE_FP32_SELECTION)
bool load_replay(Input& in, std::istream& s) {
    std::string tag;
    if (!(s >> tag >> in.replay_reads) || tag != "replay" || in.replay_reads < 1 ||
        in.replay_reads > MaxReads || in.arm != 2) return false;
    int n = 0;
    for (int sample = 0; sample < 2; ++sample) {
        const auto& rows = in.batch[sample];
        for (int b = 0; b < Blocks; ++b) {
            if (!selected(b)) continue;
            for (int row = 0; row < in.length[sample]; ++row) {
                if (rows[row].token < 0) continue;
                for (int i = 0; i < Heads * 2 * Slots; ++i) {
                    if (n >= in.replay_reads) return false;
                    auto& list = in.replay[n++];
                    if (!(s >> list.count) || list.count < 0 || list.count > MaxPairs) return false;
                    for (int j = 0; j < list.count; ++j) {
                        auto& p = list.pairs[j];
                        if (!(s >> p.left >> p.right) || p.left == p.right || p.left < 0 || p.right < 0 ||
                            p.left > row || p.right > row || rows[p.left].segment != rows[row].segment ||
                            rows[p.right].segment != rows[row].segment) return false;
                        for (int k = 0; k < j; ++k)
                            if (list.pairs[k].left == p.left && list.pairs[k].right == p.right) return false;
                    }
                }
            }
        }
    }
    return n == in.replay_reads;
}
#endif

bool load(Input& in) {
    auto& s = std::cin;
    if (!(s >> in.arm >> in.length[0] >> in.length[1]) || in.arm < 0 || in.arm > 2) return false;
    for (int sample = 0; sample < 2; ++sample) {
        if (in.length[sample] < 1 || in.length[sample] > Rows) return false;
        for (int i = 0; i < in.length[sample]; ++i) {
            Row& row = in.batch[sample][i];
            if (!(s >> row.token >> row.segment) || row.token < -1 || row.token >= Vocab ||
                row.segment < -1 || row.segment > 0xffffffffLL || (row.token == -1) != (row.segment == -1))
                return false;
        }
    }
    const auto leaves = inventory(in);
    size_t count;
    if (!(s >> count) || count != leaves.size()) return false;
    for (const auto& [name, leaf] : leaves) {
        std::string supplied;
        int n;
        if (!(s >> supplied >> n) || supplied != name || n != leaf.elements || n > MaxLeaves - in.leaves) return false;
        if (leaf.id) *leaf.id = in.leaves + 1;
        for (int i = 0; i < n; ++i) {
            in.decay[in.leaves] = leaf.decay;
            Real& value = in.values[in.leaves++];
            if (!(s >> value) || !std::isfinite(value)) return false;
        }
    }
    s >> std::ws;
#if defined(CRA_FIXTURE_BF16) && !defined(CRA_FIXTURE_FP32_SELECTION)
    if (!s.eof()) {
        if (!load_replay(in, s)) return false;
        s >> std::ws;
    }
#endif
    return s.eof() && !s.bad();
}

bool emit(const Input& in, const Output& out) {
    if (out.nodes <= 0 || !std::isfinite(out.loss)) return false;
    const int rows = in.length[0] + in.length[1];
    std::cout << std::setprecision(std::numeric_limits<Real>::max_digits10);
    std::cout << Backend << precision::Name << ' ' << out.nodes << ' ' << out.stages << '\n' << rows * Vocab;
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < in.length[s]; ++i)
            for (Real x : out.logits[s][i]) std::cout << ' ' << x;
    std::cout << '\n' << rows;
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < in.length[s]; ++i) std::cout << ' ' << out.targets[s][i];
    std::cout << '\n' << out.loss << '\n' << in.leaves;
    for (int i = 0; i < in.leaves; ++i) std::cout << ' ' << out.gradients[i];
    std::cout << "\n2\n";
    int offset = 0;
    for (int count : out.sample_reads) {
        std::cout << count;
        for (int i = 0; i < count; ++i) {
            const auto& r = out.reads[offset++];
            std::cout << ' ' << r.count;
            for (int j = 0; j < r.count; ++j) std::cout << ' ' << r.pairs[j].left << ' ' << r.pairs[j].right;
        }
        std::cout << '\n';
    }
    return std::cout.good();
}
} // namespace

int main(int argc, char** argv) {
    const bool want_step = argc == 2 && std::string(argv[1]) == "--one-step";
    const bool want_trace = argc == 2 && std::string(argv[1]) == "--trace";
    if (argc != 1 && !want_step && !want_trace) {
        std::cerr << "expected no arguments, --one-step or --trace\n";
        return 2;
    }
    Input in{};
    in.trace = want_trace;
    if (!load(in)) { std::cerr << "invalid bounded decoder input\n"; return 2; }
    std::unique_ptr<AdamWStep> step(want_step ? new AdamWStep : nullptr);
    Output out;
    if (!run(in, out, step.get()) || (step && !step->valid) || !emit(in, out)) {
        std::cerr << "bounded decoder evaluation failed\n";
        return 3;
    }
    if (step) {
        std::cout << "adamw-step1 " << step->norm << ' ' << step->clip << ' ' << in.leaves << '\n';
        for (const Real* values : {in.values, step->first, step->second}) {
            for (int i = 0; i < in.leaves; ++i) std::cout << values[i] << ' ';
            std::cout << '\n';
        }
        if (!emit(in, step->after)) return 3;
    }
    if (want_trace)
        emit_diagnostics(out.diagnostics, out.read_count, out.casts, out.projections, out.shadow_projections);
    return std::cout.good() ? 0 : 3;
}
