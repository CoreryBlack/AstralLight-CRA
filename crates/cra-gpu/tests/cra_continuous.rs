#![cfg(unix)]

#[path = "cra_continuous/oracle.rs"]
mod oracle;
use oracle::{
    Fixture, ReadCotangent, formal_width_fixture, forward, pool_latest, small_fixture, vjp,
};

fn row(x: &[f64], r: usize, width: usize) -> &[f64] {
    &x[r * width..(r + 1) * width]
}
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[test]
fn fixed_ids_analytic_read_matches_finite_difference() {
    let f = small_fixture();
    let m = forward(&f).unwrap();
    let query = 2;
    let c = ReadCotangent {
        mixed_read: vec![0.20, -0.31, 0.4],
    };
    let v = vjp(&f, &m, query, &c).unwrap();
    let objective = |f: &Fixture| {
        dot(
            &forward(f).unwrap().reads[query]
                .as_ref()
                .unwrap()
                .mixed_read,
            &c.mixed_read,
        )
    };
    type Perturb = fn(&mut Fixture, usize, f64);
    let checks: [(&[f64], usize, Perturb); 8] = [
        (&v.dq, query * f.key_width, |f, j, h| f.q[j] += h),
        (&v.dk, 0, |f, j, h| f.k[j] += h),
        (&v.dv, 0, |f, j, h| f.v[j] += h),
        (&v.d_relation_q, query * f.relation_width, |f, j, h| {
            f.relation_q[j] += h
        }),
        (&v.d_left, 0, |f, j, h| f.left[j] += h),
        (&v.d_right, 0, |f, j, h| f.right[j] += h),
        (&v.d_pair_value_w, 0, |f, j, h| f.pair_value_w.data[j] += h),
        (&[v.d_gate], query, |f, j, h| f.gate_logits[j] += h),
    ];
    for (values, start, perturb) in checks {
        for (k, want) in values.iter().enumerate() {
            let (mut p, mut n) = (f.clone(), f.clone());
            perturb(&mut p, start + k, 1e-5);
            perturb(&mut n, start + k, -1e-5);
            let num = (objective(&p) - objective(&n)) / 2e-5;
            assert!(
                (num - want).abs() < 1e-8,
                "coordinate {}: {num} vs {want}",
                start + k
            );
        }
    }
    assert_eq!(v.d_gate, v.d_gate_bias);
    assert!(v.dk[3 * f.key_width..].iter().all(|&x| x == 0.0));
}

mod device {
    use super::*;
    use cra_gpu::{
        CraRead, CraSlots, Device, DeviceBuffer, Element, Gemm, PairKernel, PairOutput, PairShape,
        PoolInput, PoolOutput, PoolShape, PoolVjp, ReadInput, ReadOutput, ReadShape, WriteInput,
        WriteOutput, WriteVjp,
    };
    use std::ffi::CString;

    fn down<T: Element + Default>(b: &DeviceBuffer<T>) -> Vec<T> {
        let mut out = vec![T::default(); b.len()];
        b.download(&mut out).unwrap();
        out
    }
    fn up(d: &Device, x: &[f64]) -> DeviceBuffer<f32> {
        d.upload(&x.iter().map(|&v| v as f32).collect::<Vec<_>>())
            .unwrap()
    }
    fn load(var: &str) -> CString {
        CString::new(std::fs::read(std::env::var_os(var).unwrap()).unwrap()).unwrap()
    }
    fn close(label: &str, actual: &[f32], expected: &[f64]) -> f64 {
        assert_eq!(actual.len(), expected.len(), "{label}");
        let mut max = f64::MIN_POSITIVE;
        for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
            let difference = (f64::from(x) - y).abs();
            assert!(
                x.is_finite() && difference <= 2e-5 + 1e-4 * y.abs(),
                "{label}[{i}]: {x} vs {y}, error={difference:e}"
            );
            max = max.max(difference);
        }
        max
    }

    #[test]
    #[ignore = "requires approved SM80 and trusted CRA GPU PTX"]
    fn cra_continuous_exact_pair_and_local_vjp() {
        let d = Device::open_with_budget(0, 8 * 1024 * 1024).unwrap();
        assert_eq!(d.compute_capability(), (8, 0));
        let mut stream = d.stream().unwrap();
        let mut gemm = Gemm::new(&stream).unwrap();
        // SAFETY: only use hash-checked PTX compiled from this repository's audited source.
        let (pairs, reads, reverse, slots) = unsafe {
            (
                PairKernel::load(&d, &load("CRA_GPU_PAIR_PTX")).unwrap(),
                CraRead::load(&d, &load("CRA_GPU_READ_PTX")).unwrap(),
                cra_gpu::CraReadVjp::load(&d, &load("CRA_GPU_READ_VJP_PTX")).unwrap(),
                CraSlots::load(&d, &load("CRA_GPU_SLOT_PTX")).unwrap(),
            )
        };
        for mut f in [small_fixture(), formal_width_fixture()] {
            let n = f.rows();
            let k = f.key_width;
            let v = f.value_width;
            let j = f.relation_width;
            let h = f.state_width;
            let context = f.context;
            let cap = 4;
            let segments = f
                .segment_ids
                .iter()
                .map(|s| s.map_or(-1, |x| x as i32))
                .collect::<Vec<_>>();
            let ds = d.upload(&segments).unwrap();
            let (dq, dk, dv, dr, dl, dh, dw) = (
                up(&d, &f.q),
                up(&d, &f.k),
                up(&d, &f.v),
                up(&d, &f.relation_q),
                up(&d, &f.left),
                up(&d, &f.right),
                up(&d, &f.pair_value_w.data),
            );
            let logits = up(
                &d,
                &f.gate_logits
                    .iter()
                    .map(|&x| x + f.gate_bias)
                    .collect::<Vec<_>>(),
            );
            let ps = PairShape {
                batch: f.batch,
                context,
                width: j,
                shortlist: 3,
                pair_cap: cap,
            };
            let mut proposal = PairOutput::allocate(&d, ps).unwrap();
            let rs = ReadShape {
                rows: n,
                context,
                key: k,
                value: v,
                relation: j,
                cap,
            };
            let mut result = ReadOutput::allocate(&d, rs).unwrap();
            pairs
                .launch(&mut stream, ps, &dr, &dl, &dh, &ds, &mut proposal)
                .unwrap();
            let input = ReadInput {
                q: &dq,
                k: &dk,
                v: &dv,
                relation_q: &dr,
                left: &dl,
                right: &dh,
                gate_logits: &logits,
                pair_weight: &dw,
                segments: &ds,
                pairs: &proposal,
            };
            reads
                .forward(&stream, &mut gemm, rs, input, &mut result)
                .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(down(&proposal.status), vec![0; n]);
            assert_eq!(down(&result.status), vec![0; n]);
            let ledger = down(&proposal.pairs);
            f.pair_counts = down(&proposal.pair_counts)
                .into_iter()
                .map(|x| x as usize)
                .collect();
            for r in 0..n {
                assert!(f.pair_counts[r] <= cap);
                let start = r / context * context;
                f.pairs[r] = (0..f.pair_counts[r])
                    .map(|p| {
                        let off = (r * cap + p) * 2;
                        let left = ledger[off] as usize;
                        let right = ledger[off + 1] as usize;
                        assert_ne!(left, right);
                        oracle::PairRef {
                            left: f.reference_ids[start + left],
                            right: f.reference_ids[start + right],
                        }
                    })
                    .collect();
            }
            let reference = forward(&f).unwrap();
            let (mut pos, mut rel, mut gates, mut mixed) = (
                vec![0.0; n * context],
                vec![0.0; n * cap],
                vec![0.0; n],
                vec![0.0; n * v],
            );
            for (r, tr) in reference.reads.iter().enumerate() {
                let Some(tr) = tr else { continue };
                for (&i, &p) in tr.candidates.iter().zip(&tr.position_weights) {
                    pos[r * context + i % context] = p;
                }
                for (j, p) in tr.pair_traces.iter().enumerate() {
                    rel[r * cap + j] = p.weight;
                }
                gates[r] = tr.mix_gate;
                mixed[r * v..(r + 1) * v].copy_from_slice(&tr.mixed_read);
            }
            let errors = [
                close(
                    "position probabilities",
                    &down(&result.position_weights),
                    &pos,
                ),
                close(
                    "relation probabilities",
                    &down(&result.relation_weights),
                    &rel,
                ),
                close("mix", &down(&result.gate), &gates),
                close("mixed read", &down(&result.mixed), &mixed),
            ];
            let read_seed = (0..n * v)
                .map(|i| (0.41 * i as f64).cos() * 0.19)
                .collect::<Vec<_>>();
            let mut adj = cra_gpu::ReadGradients::allocate(&d, rs).unwrap();
            reverse
                .backward(
                    &stream,
                    &mut gemm,
                    rs,
                    input,
                    &result,
                    &up(&d, &read_seed),
                    &mut adj,
                )
                .unwrap();
            assert_eq!(down(&adj.query_status), vec![0; n]);
            assert_eq!(down(&adj.endpoint_status), vec![0; n]);
            let mut want = [
                vec![0.0; n * k],
                vec![0.0; n * k],
                vec![0.0; n * v],
                vec![0.0; n * j],
                vec![0.0; n * j],
                vec![0.0; n * j],
                vec![0.0; n],
                vec![0.0; f.pair_value_w.data.len()],
            ];
            for (r, tr) in reference.reads.iter().enumerate() {
                if tr.is_none() {
                    continue;
                }
                let g = vjp(
                    &f,
                    &reference,
                    r,
                    &ReadCotangent {
                        mixed_read: row(&read_seed, r, v).into(),
                    },
                )
                .unwrap();
                want[0][r * k..(r + 1) * k].copy_from_slice(&g.dq);
                want[3][r * j..(r + 1) * j].copy_from_slice(&g.d_relation_q);
                want[6][r] = g.d_gate;
                for (index, values) in [
                    (1, g.dk),
                    (2, g.dv),
                    (4, g.d_left),
                    (5, g.d_right),
                    (7, g.d_pair_value_w),
                ] {
                    for (x, y) in want[index].iter_mut().zip(values) {
                        *x += y;
                    }
                }
            }
            let gate_adj = down(&adj.gate_logits);
            for (r, &count) in f.pair_counts.iter().enumerate() {
                if count == 0 {
                    assert_eq!(gate_adj[r].to_bits(), 0, "empty relation ledger at row {r}");
                }
            }
            let read_vjp_max = [
                ("q", down(&adj.q)),
                ("k", down(&adj.k)),
                ("v", down(&adj.v)),
                ("relation q", down(&adj.relation_q)),
                ("left endpoint", down(&adj.left)),
                ("right endpoint", down(&adj.right)),
                ("gate logits", gate_adj),
                ("pair value weight", down(&adj.pair_weight)),
            ]
            .into_iter()
            .zip(want.iter())
            .map(|((label, actual), expected)| {
                close(&format!("read VJP {label} {k}/{v}/{j}"), &actual, expected)
            })
            .fold(0.0_f64, f64::max);
            eprintln!(
                "SM80 projected CRA {k}/{v}/{j}: {} gradient scalars; read VJP max={read_vjp_max:e}",
                want.iter().map(Vec::len).sum::<usize>()
            );
            let mut states = Vec::new();
            let mut latest = Vec::new();
            let mut status = Vec::new();
            let pool_w = oracle::Dense::new(
                2,
                h,
                (0..2 * h).map(|i| (i as f64 * 0.31).sin() * 0.1).collect(),
            )
            .unwrap();
            let state = up(&d, &f.state);
            let mut st = f.state.clone();
            let mut max_vjp = 0.0_f64;
            for round in 0..2 {
                let mut raw = vec![0.0; n * h];
                let mut delta = raw.clone();
                let mut next = raw.clone();
                for (r, &segment) in segments.iter().enumerate() {
                    if segment < 0 {
                        continue;
                    }
                    let read = row(&mixed, r, v);
                    let features = [row(&st, r, h), read].concat();
                    let g = f.write_gate_w.apply(&features).unwrap();
                    let change = f.delta_w.apply(read).unwrap();
                    for c in 0..h {
                        let i = r * h + c;
                        raw[i] = g[c] + f.write_gate_bias[c];
                        delta[i] = change[c];
                        next[i] = st[i] + sigmoid(raw[i]) * change[c];
                    }
                }
                let raw_d = up(&d, &raw);
                let delta_d = up(&d, &delta);
                let mut out = WriteOutput::allocate(&d, n, h).unwrap();
                let input = || WriteInput {
                    state: states.last().map_or(&state, |s: &WriteOutput| &s.next),
                    logits: &raw_d,
                    delta: &delta_d,
                    segments: &ds,
                    status: states.last().map_or(&result.status, |s| &s.status),
                };
                slots.write(&stream, n, h, input(), &mut out).unwrap();
                assert_eq!(down(&out.status), vec![0; n]);
                close("write next", &down(&out.next), &next);
                if round == 0 {
                    let expected = reference
                        .states
                        .iter()
                        .flat_map(|r| r.clone().unwrap_or_else(|| vec![0.0; h]))
                        .collect::<Vec<_>>();
                    close("independent write oracle", &down(&out.next), &expected);
                }
                let seed = (0..n * h)
                    .map(|i| (i as f64).sin() * 0.2)
                    .collect::<Vec<_>>();
                let ds0 = up(&d, &seed);
                let mut adj = WriteVjp::allocate(&d, n, h).unwrap();
                slots
                    .write_vjp(&stream, (n, h), input(), &out, &ds0, &mut adj)
                    .unwrap();
                assert_eq!(down(&adj.status), vec![0; n]);
                let grad: [Vec<f64>; 3] = std::array::from_fn(|which| {
                    (0..n * h)
                        .map(|i| {
                            if segments[i / h] < 0 {
                                return 0.0;
                            }
                            let g = sigmoid(raw[i]);
                            seed[i]
                                * match which {
                                    0 => 1.0,
                                    1 => g * (1.0 - g) * delta[i],
                                    _ => g,
                                }
                        })
                        .collect()
                });
                for (a, b) in [
                    (&adj.state, &grad[0]),
                    (&adj.logits, &grad[1]),
                    (&adj.delta, &grad[2]),
                ] {
                    max_vjp = max_vjp.max(close("write VJP", &down(a), b));
                }
                st = next;
                states.push(out);
            }
            let mut query = Vec::new();
            let mut keys = Vec::new();
            let mut w = Vec::new();
            let mut p = Vec::new();
            for (r, &seg) in segments.iter().enumerate() {
                let q = [0.2, -0.3];
                query.extend(q);
                let a = row(&st, r, h).to_vec();
                let b = a.iter().map(|x| -0.5 * x).collect::<Vec<_>>();
                keys.extend(pool_w.apply(&a).unwrap());
                keys.extend(pool_w.apply(&b).unwrap());
                let l = row(&mixed, r, v).to_vec();
                let m = l.iter().map(|x| -2.0 * x).collect::<Vec<_>>();
                let (ws, y) = if seg < 0 {
                    (vec![0.0; 2], vec![0.0; v])
                } else {
                    pool_latest(&[a, b], &[l.clone(), m.clone()], &q, &pool_w).unwrap()
                };
                w.extend(ws);
                p.extend(y);
                latest.extend(l);
                latest.extend(m);
                status.extend([0_i32; 2]);
            }
            let (qu, ke, la, ss) = (
                up(&d, &query),
                up(&d, &keys),
                up(&d, &latest),
                d.upload(&status).unwrap(),
            );
            let shape = PoolShape {
                rows: n,
                slots: 2,
                key: 2,
                value: v,
            };
            let mut output = PoolOutput::allocate(&d, shape).unwrap();
            let mut grad = PoolVjp::allocate(&d, shape).unwrap();
            let pi = || PoolInput {
                query: &qu,
                keys: &ke,
                latest: &la,
                segments: &ds,
                slot_status: &ss,
            };
            slots.pool(&stream, shape, pi(), &mut output).unwrap();
            assert_eq!(down(&output.status), vec![0; n]);
            close("pool weights", &down(&output.weights), &w);
            close("pooled", &down(&output.pooled), &p);
            let seed = vec![0.3; n * v];
            let seed_d = up(&d, &seed);
            slots
                .pool_vjp(&stream, shape, pi(), &output, &seed_d, &mut grad)
                .unwrap();
            assert_eq!(down(&grad.status), vec![0; n]);
            let mut expected = vec![0.0; n * 2 * v];
            let mut ke_grad = vec![0.0; n * 4];
            let mut q_grad = vec![0.0; n * 2];
            for r in 0..n {
                for s in 0..2 {
                    let g = w[2 * r + s]
                        * dot(
                            row(&seed, r, v),
                            &row(&latest, 2 * r + s, v)
                                .iter()
                                .zip(row(&p, r, v))
                                .map(|(a, b)| a - b)
                                .collect::<Vec<_>>(),
                        );
                    for d in 0..2 {
                        ke_grad[4 * r + 2 * s + d] = g * query[2 * r + d];
                        q_grad[2 * r + d] += g * keys[4 * r + 2 * s + d];
                    }
                    for c in 0..v {
                        expected[(r * 2 + s) * v + c] = w[r * 2 + s] * seed[r * v + c];
                    }
                }
            }
            max_vjp = max_vjp.max(close("pool latest VJP", &down(&grad.latest), &expected));
            max_vjp = max_vjp.max(close("pool key VJP", &down(&grad.keys), &ke_grad));
            max_vjp = max_vjp.max(close("pool query VJP", &down(&grad.query), &q_grad));

            let failed = segments.iter().rposition(|&segment| segment >= 0).unwrap();
            assert!(failed >= n / 2);
            let mut invalid_slots = status;
            invalid_slots[failed * shape.slots + 1] = 17;
            let invalid_slots = d.upload(&invalid_slots).unwrap();
            let invalid = || PoolInput {
                slot_status: &invalid_slots,
                ..pi()
            };
            slots.pool(&stream, shape, invalid(), &mut output).unwrap();
            let mut expected_status = vec![0; n];
            expected_status[failed] = 17;
            assert_eq!(down(&output.status), expected_status);
            slots
                .pool_vjp(&stream, shape, invalid(), &output, &seed_d, &mut grad)
                .unwrap();
            assert_eq!(down(&grad.status), expected_status);
            for (actual, expected, width) in [
                (down(&grad.query), q_grad, shape.key),
                (down(&grad.keys), ke_grad, shape.slots * shape.key),
                (down(&grad.latest), expected, shape.slots * shape.value),
            ] {
                for (r, values) in actual.chunks_exact(width).enumerate() {
                    if r == failed {
                        assert!(values.iter().all(|v| v.is_nan()));
                    } else {
                        close("unaffected pool gradient", values, row(&expected, r, width));
                    }
                }
            }
            eprintln!(
                "SM80 projected CRA {k}/{v}/{j}: rows={n} independent forward max={errors:?} write/pool VJP max={max_vjp:e}"
            );
        }
    }
}
