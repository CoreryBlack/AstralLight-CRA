#pragma once

using Id = int;

template<int N>
struct Vec {
    Id id[N];
    DEVICE Id& operator[](int i) { return id[i]; }
    DEVICE Id operator[](int i) const { return id[i]; }
};

template<int N, int M>
DEVICE Vec<N + M> concat(const Vec<N>& a, const Vec<M>& b) {
    Vec<N + M> joined;
    for (int i = 0; i < N; ++i) joined[i] = a[i];
    for (int i = 0; i < M; ++i) joined[N + i] = b[i];
    return joined;
}

struct Node {
    Real value, grad;
    Id a, b;
    Real da, db;
};

struct Tape {
    Node nodes[MaxNodes];
    int count, bf16_casts;
    bool overflow, quantize;

    DEVICE Id push(Real value, Id a = 0, Id b = 0, Real da = 0, Real db = 0) {
        if (count == MaxNodes) {
            overflow = true;
            return 0;
        }
        nodes[count] = {value, 0, a, b, da, db};
        return count++;
    }

    DEVICE Real val(Id a) const { return nodes[a].value; }
    DEVICE Id add(Id a, Id b) { return push(val(a) + val(b), a, b, 1, 1); }
    DEVICE Id mul(Id a, Id b) { return push(val(a) * val(b), a, b, val(b), val(a)); }
    DEVICE Id scale(Id a, Real s) { return push(val(a) * s, a, 0, s); }
    DEVICE Id exp(Id a, Real max) {
        const Real v = precision::exponent(val(a) - max);
        return push(v, a, 0, v);
    }
    DEVICE Id div(Id a, Id b) {
        const Real inv = 1 / val(b);
        const Real v = val(a) * inv;
        return push(v, a, b, inv, -v * inv);
    }
    DEVICE Id sigmoid(Id a) {
        const Real x = val(a);
        const Real e = precision::exponent(-precision::magnitude(x));
        const Real v = (x < 0 ? e : 1) / (1 + e);
        return push(v, a, 0, v * (1 - v));
    }
    DEVICE Id tanh(Id a) {
        const Real v = precision::hyperbolic(val(a));
        return push(v, a, 0, 1 - v * v);
    }
    DEVICE void backward() {
        for (Id i = count - 1; i > 0; --i) {
            const Node& n = nodes[i];
            if (n.grad == 0) continue;
            if (n.a) nodes[n.a].grad += n.grad * n.da;
            if (n.b) nodes[n.b].grad += n.grad * n.db;
        }
    }

    template<int N>
    DEVICE Id dot(const Vec<N>& a, const Vec<N>& b) {
        Id sum = 0;
        for (int i = 0; i < N; ++i) sum = add(sum, mul(a[i], b[i]));
        return sum;
    }
    template<int N>
    DEVICE Real score(const Vec<N>& a, const Vec<N>& b) const {
        Real sum = 0;
        for (int i = 0; i < N; ++i) sum += val(a[i]) * val(b[i]);
        return sum;
    }
    template<int R, int C>
    DEVICE Vec<R> project(Id first, const Vec<C>& x) {
#ifdef CRA_FIXTURE_BF16
        Vec<C> rounded = x;
        if (quantize)
            for (int c = 0; c < C; ++c) rounded[c] = cast_bf16(x[c]);
#else
        const auto& rounded = x;
#endif
        Vec<R> y;
        for (int r = 0; r < R; ++r) {
            y[r] = 0;
            for (int c = 0; c < C; ++c) {
                Id weight = first + r * C + c;
#ifdef CRA_FIXTURE_BF16
                if (quantize) weight = cast_bf16(weight);
#endif
                y[r] = add(y[r], mul(weight, rounded[c]));
            }
        }
        return y;
    }
#ifdef CRA_FIXTURE_BF16
    DEVICE Id cast_bf16(Id id) {
        ++bf16_casts;
        // Use a straight-through cast in the VJP, with rounded matvec operands.
        return push(precision::round_operand(val(id)), id, 0, 1);
    }
#endif
    DEVICE void softmax(Id* logits, int count) {
        // A common constant shift cancels from the softmax Jacobian.
        Real max = val(logits[0]);
        for (int i = 1; i < count; ++i) max = precision::maximum(max, val(logits[i]));
        Id sum = 0;
        for (int i = 0; i < count; ++i) {
            logits[i] = exp(logits[i], max);
            sum = add(sum, logits[i]);
        }
        for (int i = 0; i < count; ++i) logits[i] = div(logits[i], sum);
    }
    DEVICE void rope(Vec<K>& x, int ordinal, Real base) {
        if (base == 0) return;
        for (int i = 0; i < K; i += 2) {
            const Real angle = ordinal / precision::power(base, Real(i) / K);
            const Real s = precision::sine(angle), c = precision::cosine(angle);
            const Id a = x[i], b = x[i + 1];
            x[i] = add(scale(a, c), scale(b, -s));
            x[i + 1] = add(scale(a, s), scale(b, c));
        }
    }
};
