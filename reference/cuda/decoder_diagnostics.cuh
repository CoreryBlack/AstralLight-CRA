#pragma once

constexpr int MaxHeadTraces = MaxReads / (2 * Slots);

struct Location { int sample, block, row, head; };

struct HeadTrace {
    Location at;
    Real query[K], key[K], value[V], pooled[V];
};

struct ReadTrace {
    int count, prefix[Rows], ranks[2][Rows];
    Real scores[2][Rows];
    Real query[K], relation_query[J], position[V], relation[V], gate, mixed[V], state[H];
};

struct Diagnostics {
    bool enabled;
    Location at;
    int head_count;
    HeadTrace heads[MaxHeadTraces];
    ReadTrace rounds[MaxReads];

    template<int N>
    DEVICE static void copy(const Tape& t, const Vec<N>& src, Real (&dst)[N]) {
        for (int i = 0; i < N; ++i) dst[i] = t.val(src[i]);
    }

    DEVICE void rank(const Tape& t, int index, const Vec<J>& q, const Projection* rows,
                     const int* prefix, int count) {
        if (!enabled) return;
        ReadTrace& r = rounds[index];
        r.count = count;
        for (int i = 0; i < count; ++i) r.prefix[i] = prefix[i];
        copy(t, q, r.relation_query);
        for (int role = 0; role < 2; ++role)
            role_ranks(t, q, rows, prefix, count, role == 0, r.ranks[role], r.scores[role]);
    }

    DEVICE void round(const Tape& t, int index, const Vec<K>& q, const Vec<V>& position,
                      const Vec<V>& relation, Id gate, const Vec<V>& mixed, const Vec<H>& state) {
        if (!enabled) return;
        ReadTrace& r = rounds[index];
        copy(t, q, r.query);
        copy(t, position, r.position);
        copy(t, relation, r.relation);
        r.gate = t.val(gate);
        copy(t, mixed, r.mixed);
        copy(t, state, r.state);
    }

    DEVICE void head(const Tape& t, const Projection& current, const Vec<K>& base, const Vec<V>& pooled) {
        if (!enabled) return;
        HeadTrace& h = heads[head_count++];
        h.at = at;
        copy(t, base, h.query);
        copy(t, current.key, h.key);
        copy(t, current.value, h.value);
        copy(t, pooled, h.pooled);
    }
};

void emit_values(const Real* values, int count) {
    for (int i = 0; i < count; ++i) std::cout << ' ' << values[i];
}

void emit_diagnostics(const Diagnostics& diag, int reads, int casts, int projections, int shadow) {
    std::cout << "trace-v1 " << diag.head_count << ' ' << reads << ' ' << casts << ' '
              << projections << ' ' << shadow << '\n';
    for (int i = 0; i < diag.head_count; ++i) {
        const HeadTrace& h = diag.heads[i];
        std::cout << h.at.sample << ' ' << h.at.block << ' ' << h.at.row << ' ' << h.at.head;
        emit_values(h.query, K);
        emit_values(h.key, K);
        emit_values(h.value, V);
        emit_values(h.pooled, V);
        std::cout << '\n';
        for (int j = 0; j < 2 * Slots; ++j) {
            const ReadTrace& r = diag.rounds[i * (2 * Slots) + j];
            std::cout << j / Slots << ' ' << j % Slots << ' ' << r.count;
            for (int k = 0; k < r.count; ++k) std::cout << ' ' << r.prefix[k];
            for (int role = 0; role < 2; ++role) {
                for (int k = 0; k < r.count; ++k) std::cout << ' ' << r.ranks[role][k];
                emit_values(r.scores[role], r.count);
            }
            emit_values(r.query, K);
            emit_values(r.relation_query, J);
            emit_values(r.position, V);
            emit_values(r.relation, V);
            std::cout << ' ' << r.gate;
            emit_values(r.mixed, V);
            emit_values(r.state, H);
            std::cout << '\n';
        }
    }
}
