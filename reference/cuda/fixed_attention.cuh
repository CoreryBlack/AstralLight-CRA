#pragma once

struct Weights {
    Id query, key, value, state_query, init, slot_ids, write_gate, write_bias, delta, pool_input, pool_state;
    Id left, right, pair_query, pair_value, pair_gate, pair_bias;

    Weights() = default;

    HOST_DEVICE Weights(int& p, bool pair) {
        query = p; p += K * D;
        key = p; p += K * D;
        value = p; p += V * D;
        state_query = p; p += K * H;
        init = p; p += H * D;
        slot_ids = p; p += Slots * H;
        write_gate = p; p += H * (D + H + V);
        write_bias = p; p += H;
        delta = p; p += H * V;
        pool_input = p; p += Pool * D;
        pool_state = p; p += Pool * H;
        if (pair) {
            left = p; p += J * K;
            right = p; p += J * K;
            pair_query = p; p += J * (D + H);
            pair_value = p; p += V * (2 * V + J);
            pair_gate = p; p += D + H;
            pair_bias = p++;
        }
    }
};

struct Pair { int left, right; };
struct Selection { int count; Pair pairs[MaxPairs]; };

struct Projection { Vec<K> key; Vec<V> value; Vec<J> left, right; };

DEVICE void role_ranks(const Tape& tape, const Vec<J>& q, const Projection* rows,
                       const int* prefix, int n, bool left, int* rank, Real* observed = nullptr) {
    Real scores[Rows];
    for (int i = 0; i < n; ++i) {
        const Projection& p = rows[prefix[i]];
        scores[i] = tape.score(q, left ? p.left : p.right);
        if (observed) observed[i] = scores[i];
        int j = i;
        // Stable insertion preserves prefix order on exact ties.
        for (; j > 0 && scores[i] > scores[rank[j - 1]]; --j) rank[j] = rank[j - 1];
        rank[j] = i;
    }
}

DEVICE Selection select_pairs(const Tape& tape, const Vec<J>& q, const Projection* rows,
                             const int* prefix, int n, int shortlist, int cap) {
    int left[Rows], right[Rows];
    role_ranks(tape, q, rows, prefix, n, true, left);
    role_ranks(tape, q, rows, prefix, n, false, right);
    const int end = n < shortlist ? n : shortlist;
    Selection selected{};
    for (int sum = 0; sum < 2 * end - 1; ++sum) {
        for (int l = 0; l < end; ++l) {
            const int r = sum - l;
            if (r < 0 || r >= end || left[l] == right[r]) continue;
            selected.pairs[selected.count++] = {prefix[left[l]], prefix[right[r]]};
            if (selected.count == cap) return selected;
        }
    }
    return selected;
}

template<class Output>
DEVICE void trace(const Tape& tape, Output& out, const Id* values, int n) {
    if constexpr (Output::RecordTrace)
        for (int i = 0; i < n; ++i) out.trace[out.trace_count++] = tape.val(values[i]);
}

template<class Input, class Output>
DEVICE Vec<V> attend(Tape& t, Output& out, const Input& in, const Weights& w,
                     const Projection* rows, const int* prefix, int n,
                     const Vec<D>& x, const Vec<K>& base, Vec<H>& state) {
    auto q = t.project<K>(w.state_query, state);
    for (int k = 0; k < K; ++k) q[k] = t.add(q[k], base[k]);
    t.rope(q, n - 1, in.rope);
    Id pw[Rows];
    for (int i = 0; i < n; ++i) pw[i] = t.scale(t.dot(q, rows[prefix[i]].key), 1 / precision::root(K));
    t.softmax(pw, n);
    Vec<V> read{};
    for (int i = 0; i < n; ++i)
        for (int v = 0; v < V; ++v)
            read[v] = t.add(read[v], t.mul(pw[i], rows[prefix[i]].value[v]));

    const auto xs = concat(x, state);
    Selection& selected = out.reads[out.read_count++];
    Id rw[MaxPairs], gate = 0;
    const auto position = read;
    Vec<V> relation_read{};
    if (in.pair) {
        const auto rq = t.project<J>(w.pair_query, xs);
        if constexpr (Output::RecordDiagnostics)
            out.diagnostics.rank(t, out.read_count - 1, rq, rows, prefix, n);
        const Selection* scheduled = in.scheduled(out.read_count - 1);
        selected = scheduled ? *scheduled : select_pairs(t, rq, rows, prefix, n, in.shortlist, in.cap);
        if (selected.count) {
            Vec<V> values[MaxPairs];
            for (int i = 0; i < selected.count; ++i) {
                const Pair p = selected.pairs[i];
                const Projection& l = rows[p.left];
                const Projection& r = rows[p.right];
                Vec<J> relation;
                for (int j = 0; j < J; ++j) relation[j] = t.mul(l.left[j], r.right[j]);
                rw[i] = t.scale(t.dot(rq, relation), 1 / precision::root(J));
                values[i] = t.project<V>(w.pair_value, concat(concat(l.value, r.value), relation));
            }
            t.softmax(rw, selected.count);
            gate = t.sigmoid(t.add(t.project<1>(w.pair_gate, xs)[0], w.pair_bias));
            const Id complement = t.add(t.push(1), t.scale(gate, -1));
            for (int v = 0; v < V; ++v) {
                Id rel = 0;
                for (int i = 0; i < selected.count; ++i)
                    rel = t.add(rel, t.mul(rw[i], values[i][v]));
                relation_read[v] = rel;
                read[v] = t.add(t.mul(complement, read[v]), t.mul(gate, rel));
            }
        }
    } else {
        selected.count = 0;
    }
    const auto write = t.project<H>(w.write_gate, concat(xs, read));
    const auto delta = t.project<H>(w.delta, read);
    for (int h = 0; h < H; ++h) {
        const Id g = t.sigmoid(t.add(write[h], w.write_bias + h));
        state[h] = t.add(state[h], t.mul(g, delta[h]));
    }
    if constexpr (Output::RecordDiagnostics)
        out.diagnostics.round(t, out.read_count - 1, q, position, relation_read, gate, read, state);
    trace(t, out, pw, n);
    trace(t, out, rw, selected.count);
    trace(t, out, &gate, 1);
    trace(t, out, read.id, V);
    trace(t, out, state.id, H);
    return read;
}

template<class Input, class Output>
DEVICE Vec<V> read_head(Tape& t, Output& out, const Input& in, const Weights& w,
                        Projection* rows, const int* prefix, int n, const Vec<D>& x) {
    Projection& current = rows[prefix[n - 1]];
    current.key = t.project<K>(w.key, x);
    t.rope(current.key, n - 1, in.rope);
    current.value = t.project<V>(w.value, x);
    if (in.pair) {
        current.left = t.project<J>(w.left, current.key);
        current.right = t.project<J>(w.right, current.key);
    }
    ++out.projections;
    const auto init = t.project<H>(w.init, x);
    const auto base = t.project<K>(w.query, x);
    Vec<H> state[Slots];
    Vec<V> latest[Slots];
    for (int s = 0; s < Slots; ++s)
        for (int h = 0; h < H; ++h)
            state[s][h] = t.tanh(t.add(init[h], w.slot_ids + s * H + h));
    for (int r = 0; r < in.rounds; ++r)
        for (int s = 0; s < Slots; ++s)
            latest[s] = attend(t, out, in, w, rows, prefix, n, x, base, state[s]);

    const auto pq = t.project<Pool>(w.pool_input, x);
    Id posterior[Slots];
    for (int s = 0; s < Slots; ++s) posterior[s] = t.dot(pq, t.project<Pool>(w.pool_state, state[s]));
    t.softmax(posterior, Slots);
    Vec<V> pooled{};
    for (int s = 0; s < Slots; ++s)
        for (int v = 0; v < V; ++v)
            pooled[v] = t.add(pooled[v], t.mul(posterior[s], latest[s][v]));
    if constexpr (Output::RecordDiagnostics) out.diagnostics.head(t, current, base, pooled);
    trace(t, out, posterior, Slots);
    trace(t, out, pooled.id, V);
    return pooled;
}
