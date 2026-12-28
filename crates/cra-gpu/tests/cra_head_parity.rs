#![cfg(unix)]

use cra_gpu::{
    CraRead, CraSlots, Device, DeviceBuffer, Element, FixedHead, FixedHeadOps, FixedHeadShape,
    FixedHeadTape, FixedHeadWeights, Gemm, PairKernel,
};
use cra_reference::{
    FixedConfig, FixedLayer, HeadWeights, Matrix, PairWeights, PoolWeights, SampleTrace, Token,
    WriteWeights,
};
use std::ffi::CString;

struct Fixture {
    shape: FixedHeadShape,
    activation: Vec<f32>,
    segments: Vec<i32>,
    weights: [Vec<f32>; 17],
}

impl Fixture {
    fn new(token: usize, head: usize, state: usize, relation: usize, seed: u32) -> Self {
        let (slots, rounds, context, rows) = (3, 2, 8, 16);
        let shape = FixedHeadShape {
            rows,
            context,
            token,
            head,
            state,
            relation,
            shortlist: 3,
            cap: 5,
            slots,
            rounds,
        };
        let mut rng = seed;
        let mut values = |n, amplitude| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 17;
                    rng ^= rng << 5;
                    ((rng >> 8) as f32 / 8_388_608.0 - 1.0) * amplitude
                })
                .collect()
        };
        let dims = [
            (head, token),
            (head, token),
            (head, token),
            (head, state),
            (state, token),
            (slots, state),
            (relation, head),
            (relation, head),
            (relation, token + state),
            (head, 2 * head + relation),
            (1, token + state),
            (1, 1),
            (state, token + state + head),
            (state, 1),
            (state, head),
            (state, token),
            (state, state),
        ];
        let weights = dims.map(|(r, c)| values(r * c, 1.3 / (c as f32).sqrt()));
        let mut activation = values(rows * token, 0.9);
        let segments = vec![
            10, 10, -1, 11, 10, 11, 10, -1, 10, -1, 10, 11, 11, 10, 10, 11,
        ];
        for (i, &segment) in segments.iter().enumerate() {
            if segment == -1 {
                activation[i * token..(i + 1) * token].fill(f32::NAN);
            }
        }
        Self {
            shape,
            activation,
            segments,
            weights,
        }
    }

    fn reference(&self) -> Vec<SampleTrace> {
        let (layer, tokens) = self.reference_inputs();
        layer
            .forward(&tokens.chunks_exact(self.shape.context).collect::<Vec<_>>())
            .unwrap()
    }

    fn reference_inputs(&self) -> (FixedLayer, Vec<Token>) {
        let s = self.shape;
        let (d, k, h, j) = (s.token, s.head, s.state, s.relation);
        let as_f64 = |x: &[f32]| x.iter().copied().map(f64::from).collect::<Vec<_>>();
        let mat = |id: usize, r, c| Matrix::new(r, c, as_f64(&self.weights[id])).unwrap();
        let head = HeadWeights {
            query: mat(0, k, d),
            key: mat(1, k, d),
            value: mat(2, k, d),
            state_query: mat(3, k, h),
            init: mat(4, h, d),
            slot_ids: self.weights[5].chunks_exact(h).map(as_f64).collect(),
            pair: Some(PairWeights {
                left: mat(6, j, k),
                right: mat(7, j, k),
                query: mat(8, j, d + h),
                value: mat(9, k, 2 * k + j),
                gate: mat(10, 1, d + h),
                gate_bias: f64::from(self.weights[11][0]),
                shortlist: s.shortlist,
                max_pairs: s.cap,
            }),
            write: WriteWeights {
                gate: mat(12, h, d + h + k),
                gate_bias: as_f64(&self.weights[13]),
                delta: mat(14, h, k),
            },
            pool: PoolWeights {
                input: mat(15, h, d),
                state: mat(16, h, h),
            },
        };
        let mut output = vec![0.0; d * k];
        for i in 0..d.min(k) {
            output[i * k + i] = 1.0;
        }
        let layer = FixedLayer::new(
            FixedConfig {
                rounds: s.rounds,
                rope_base: Some(10_000.0),
            },
            vec![head],
            Matrix::new(d, k, output).unwrap(),
        )
        .unwrap();
        let tokens = self
            .segments
            .iter()
            .zip(self.activation.chunks_exact(d))
            .map(|(&seg, x)| {
                if seg < 0 {
                    Token::Padding
                } else {
                    Token::Valid {
                        segment: seg as u32,
                        activation: as_f64(x),
                    }
                }
            })
            .collect::<Vec<_>>();
        (layer, tokens)
    }
}

#[path = "cra_head_parity/reverse.rs"]
mod reverse;

#[test]
fn reference_fixture_exercises_state_dependent_reranking() {
    for f in [
        Fixture::new(6, 4, 3, 2, 50391),
        Fixture::new(512, 64, 64, 32, 9271),
    ] {
        let reference = f.reference();
        let mut different_reads = 0;
        let mut different_ledgers = 0;
        for sample in &reference {
            for row in &sample.tokens {
                if let Some(h) = row.heads.first() {
                    for (first, second) in h.rounds[0].iter().zip(&h.rounds[1]) {
                        different_ledgers += usize::from(first.pairs != second.pairs);
                        different_reads += usize::from(
                            first
                                .mixed_read
                                .iter()
                                .zip(&second.mixed_read)
                                .any(|(x, y)| (x - y).abs() > 1e-4),
                        );
                    }
                }
            }
        }
        assert!(
            different_reads > 0,
            "fixture must detect a stale round-2 read"
        );
        assert!(
            different_ledgers > 0,
            "fixture must detect a stale round-2 ledger"
        );
    }
}

fn load(var: &str) -> CString {
    CString::new(std::fs::read(std::env::var_os(var).unwrap()).unwrap()).unwrap()
}

fn down<T: Element + Default>(buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut result = vec![T::default(); buffer.len()];
    buffer.download(&mut result).unwrap();
    result
}

fn close(actual: &[f32], expected: &[f64], label: &str) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}");
    actual
        .iter()
        .zip(expected)
        .enumerate()
        .map(|(i, (&a, &e))| {
            let error = (f64::from(a) - e).abs();
            assert!(
                a.is_finite() && error <= 2e-5 + 1e-4 * e.abs(),
                "{label}[{i}]: {a} vs {e}, error={error:e}"
            );
            error
        })
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "requires approved SM80 and trusted fixed-head PTX"]
fn fixed_head_two_rounds_matches_reference() {
    let device = Device::open_with_budget(0, 32 * 1024 * 1024).unwrap();
    assert_eq!(device.compute_capability(), (8, 0));
    let mut stream = device.stream().unwrap();
    let mut gemm = Gemm::new(&stream).unwrap();
    // SAFETY: the device runner supplies only hash-verified, matching PTX modules.
    let (head, pair, read, slots) = unsafe {
        (
            FixedHead::load(&device, &load("CRA_GPU_HEAD_PTX")).unwrap(),
            PairKernel::load(&device, &load("CRA_GPU_PAIR_PTX")).unwrap(),
            CraRead::load(&device, &load("CRA_GPU_READ_PTX")).unwrap(),
            CraSlots::load(&device, &load("CRA_GPU_SLOT_PTX")).unwrap(),
        )
    };
    for f in [
        Fixture::new(6, 4, 3, 2, 50391),
        Fixture::new(512, 64, 64, 32, 9271),
    ] {
        let s = f.shape;
        let reference = f.reference();
        let tokens = reference.iter().flat_map(|b| &b.tokens).collect::<Vec<_>>();
        let x = device.upload(&f.activation).unwrap();
        let segments = device.upload(&f.segments).unwrap();
        let w = f.weights.map(|b| device.upload(&b).unwrap());
        let weights = FixedHeadWeights {
            query: &w[0],
            key: &w[1],
            value: &w[2],
            state_query: &w[3],
            init: &w[4],
            slot_ids: &w[5],
            left: &w[6],
            right: &w[7],
            relation_query: &w[8],
            pair_weight: &w[9],
            pair_gate: &w[10],
            pair_bias: &w[11],
            write_gate: &w[12],
            write_bias: &w[13],
            write_delta: &w[14],
            pool_query: &w[15],
            pool_state: &w[16],
        };
        let mut tape = FixedHeadTape::allocate(&device, s).unwrap();
        assert!(tape.round(0, 0).is_none());
        head.forward(
            &mut stream,
            &mut gemm,
            FixedHeadOps {
                pair: &pair,
                read: &read,
                slots: &slots,
            },
            &x,
            &segments,
            weights,
            &mut tape,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let zero = vec![0; s.rows];
        let mut error = 0.0_f64;
        for r in 0..s.rounds {
            for slot in 0..s.slots {
                let tr = tape.round(r, slot).unwrap();
                for status in [&tr.pairs.status, &tr.read.status, &tr.write.status] {
                    assert_eq!(down(status), zero, "round={r} slot={slot}");
                }
                let ledger = down(&tr.pairs.pairs);
                let counts = down(&tr.pairs.pair_counts);
                let mut want_pairs = vec![-1; 2 * s.rows * s.cap];
                let (mut pos, mut rel, mut gate, mut mixed, mut state) = (
                    vec![0.0; s.rows * s.context],
                    vec![0.0; s.rows * s.cap],
                    vec![0.0; s.rows],
                    vec![0.0; s.rows * s.head],
                    vec![0.0; s.rows * s.state],
                );
                for (i, token) in tokens.iter().enumerate() {
                    let gold = token.heads.first().map(|h| &h.rounds[r][slot]);
                    assert_eq!(counts[i] as usize, gold.map_or(0, |g| g.pairs.len()));
                    let Some(g) = gold else { continue };
                    for (&p, &v) in g.positions.iter().zip(&g.position_weights) {
                        pos[i * s.context + p] = v;
                    }
                    for (p, &(a, b)) in g.pairs.iter().enumerate() {
                        let off = 2 * (i * s.cap + p);
                        want_pairs[off..off + 2].copy_from_slice(&[a as i32, b as i32]);
                    }
                    rel[i * s.cap..i * s.cap + g.pairs.len()].copy_from_slice(&g.pair_weights);
                    gate[i] = g.mix_gate;
                    mixed[i * s.head..(i + 1) * s.head].copy_from_slice(&g.mixed_read);
                    state[i * s.state..(i + 1) * s.state].copy_from_slice(&g.state_after);
                }
                assert_eq!(ledger, want_pairs, "round={r} slot={slot} ordered pairs");
                for (actual, expected, label) in [
                    (&tr.read.position_weights, pos, "position probability"),
                    (&tr.read.relation_weights, rel, "relation probability"),
                    (&tr.read.gate, gate, "mixing gate"),
                    (&tr.read.mixed, mixed, "mixed read"),
                    (&tr.write.next, state, "written state"),
                ] {
                    error = error.max(close(
                        &down(actual),
                        &expected,
                        &format!("{r}/{slot}: {label}"),
                    ));
                }
            }
        }
        let output = tape.output();
        assert_eq!(down(&output.status), zero);
        let (mut pooled, mut weights) = (vec![0.0; s.rows * s.head], vec![0.0; s.rows * s.slots]);
        for (i, token) in tokens.iter().enumerate() {
            let Some(g) = token.heads.first() else {
                continue;
            };
            pooled[i * s.head..(i + 1) * s.head].copy_from_slice(&g.pooled);
            weights[i * s.slots..(i + 1) * s.slots].copy_from_slice(&g.pool_weights);
        }
        error = error.max(close(
            &down(&output.weights),
            &weights,
            "terminal pool weights",
        ));
        error = error.max(close(
            &down(&output.pooled),
            &pooled,
            "terminal pooled read",
        ));
        eprintln!(
            "SM80 fixed head {}/{}/{}/{}: {} rows, {} rounds, {} slots, max abs error={error:e}",
            s.token, s.head, s.state, s.relation, s.rows, s.rounds, s.slots
        );
    }
}
