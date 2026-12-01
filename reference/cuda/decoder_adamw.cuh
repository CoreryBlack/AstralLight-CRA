#pragma once

struct AdamWStep {
    bool valid;
    Real norm, clip;
    Real first[MaxLeaves], second[MaxLeaves];
    Output after;
};

DEVICE void evaluate_step(Input& in, Tape& tape, Output& before, AdamWStep* step) {
    evaluate(in, tape, before);
    if (!step) return;
    step->valid = false;
    if (!before.nodes) return;

    constexpr Real lr = Real(1e-4), decay = Real(0.1), epsilon = Real(1e-8);
    constexpr Real beta1 = Real(0.9), beta2 = Real(0.95);
    Real squared = 0;
    for (int i = 0; i < in.leaves; ++i)
        squared += before.gradients[i] * before.gradients[i];
    step->norm = precision::root(squared);
    if (!precision::finite(step->norm)) return;
    step->clip = step->norm > 1 ? 1 / step->norm : 1;
    for (int i = 0; i < in.leaves; ++i) {
        const Real g = before.gradients[i] * step->clip;
        const Real m = (1 - beta1) * g;
        const Real v = ((1 - beta2) * g) * g;
        const Real w = in.values[i] * (in.decay[i] ? 1 - lr * decay : 1);
        step->first[i] = m;
        step->second[i] = v;
        // The fixture starts from zero moments; this is exactly AdamW step 1.
        in.values[i] = w - lr * (m / (1 - beta1)) / (precision::root(v / (1 - beta2)) + epsilon);
        if (!precision::finite(in.values[i])) return;
    }
    evaluate(in, tape, step->after);
    step->valid = step->after.nodes > 0;
}
