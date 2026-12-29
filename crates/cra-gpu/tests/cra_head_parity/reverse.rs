use super::{Fixture, close, down, load};
use cra_gpu::{
    CraRead, CraReadVjp, CraSlots, Device, FixedHead, FixedHeadGradients, FixedHeadOps,
    FixedHeadTape, FixedHeadVjp, FixedHeadWeights, Gemm, PairKernel,
};
use cra_reference::FixedVjp;

const WATCHED_ROW: usize = 4;

fn loss_seed(fixture: &Fixture, sparse: bool) -> Vec<f32> {
    let shape = fixture.shape;
    (0..shape.rows * shape.head)
        .map(|i| {
            if !sparse || i / shape.head == WATCHED_ROW {
                ((i % 7) as f32 - 2.5) * 0.13
            } else {
                0.0
            }
        })
        .collect()
}

fn reference(fixture: &Fixture, gradient: &[f32]) -> FixedVjp {
    let s = fixture.shape;
    let (layer, tokens) = fixture.reference_inputs();
    let grad = gradient
        .chunks_exact(s.head)
        .map(|row| {
            let mut seed = vec![0.0; s.token];
            for (d, &value) in seed.iter_mut().zip(row) {
                *d = f64::from(value);
            }
            seed
        })
        .collect::<Vec<_>>();
    layer
        .vjp(
            &tokens.chunks_exact(s.context).collect::<Vec<_>>(),
            &grad.chunks_exact(s.context).collect::<Vec<_>>(),
        )
        .unwrap()
}

fn assert_isolated<T: Copy + Default + PartialEq + std::fmt::Debug>(
    fixture: &Fixture,
    values: &[T],
) {
    let shape = fixture.shape;
    for (i, row) in values.chunks_exact(shape.token).enumerate() {
        if i > WATCHED_ROW || fixture.segments[i] != fixture.segments[WATCHED_ROW] {
            assert_eq!(row, vec![T::default(); shape.token], "unreachable row {i}");
        }
    }
}

#[test]
fn reference_reverse_has_all_parameters_and_causal_support() {
    let f = Fixture::new(6, 4, 3, 2, 50391);
    let dense = reference(&f, &loss_seed(&f, false));
    assert_eq!(dense.parameters.len(), 18);
    assert!(
        dense
            .parameters
            .values()
            .all(|g| g.iter().any(|x| x.abs() > 1e-8))
    );
    let sparse = reference(&f, &loss_seed(&f, true));
    let dx = sparse
        .inputs
        .into_iter()
        .flatten()
        .flatten()
        .collect::<Vec<_>>();
    assert_isolated(&f, &dx);
    assert!(dx[..f.shape.token].iter().any(|x| x.abs() > 1e-6));
}

#[test]
#[ignore = "requires approved SM80 and trusted forward and reverse PTX"]
fn fixed_head_reverse_matches_reference() {
    let d = Device::open_with_budget(0, 32 * 1024 * 1024).unwrap();
    assert_eq!(d.compute_capability(), (8, 0));
    let mut stream = d.stream().unwrap();
    let mut gemm = Gemm::new(&stream).unwrap();
    // SAFETY: the runner supplies hash-verified PTX with the matching ABI.
    let (head, pair, read, slots, vjp, read_vjp) = unsafe {
        (
            FixedHead::load(&d, &load("CRA_GPU_HEAD_PTX")).unwrap(),
            PairKernel::load(&d, &load("CRA_GPU_PAIR_PTX")).unwrap(),
            CraRead::load(&d, &load("CRA_GPU_READ_PTX")).unwrap(),
            CraSlots::load(&d, &load("CRA_GPU_SLOT_PTX")).unwrap(),
            FixedHeadVjp::load(&d, &load("CRA_GPU_HEAD_VJP_PTX")).unwrap(),
            CraReadVjp::load(&d, &load("CRA_GPU_READ_VJP_PTX")).unwrap(),
        )
    };
    let f = Fixture::new(6, 4, 3, 2, 50391);
    let s = f.shape;
    let x = d.upload(&f.activation).unwrap();
    let seg = d.upload(&f.segments).unwrap();
    let w = f.weights.each_ref().map(|b| d.upload(b).unwrap());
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
    let mut tape = FixedHeadTape::allocate(&d, s).unwrap();
    let mut grad = FixedHeadGradients::allocate(&d, s).unwrap();
    head.forward(
        &mut stream,
        &mut gemm,
        FixedHeadOps {
            pair: &pair,
            read: &read,
            slots: &slots,
        },
        &x,
        &seg,
        weights,
        &mut tape,
    )
    .unwrap();
    assert!(grad.activation().is_none());
    for sparse in [false, true] {
        let seed = loss_seed(&f, sparse);
        let expected = reference(&f, &seed);
        let gpu_seed = d.upload(&seed).unwrap();
        vjp.backward(
            &stream, &mut gemm, &slots, &read_vjp, &x, &seg, weights, &tape, &gpu_seed, &mut grad,
        )
        .unwrap();
        let dx = down(grad.activation().unwrap());
        let expected_dx = expected
            .inputs
            .into_iter()
            .flatten()
            .flatten()
            .collect::<Vec<_>>();
        let mut max = close(&dx, &expected_dx, "head activation VJP");
        let mut checked = dx.len();
        for (name, buffer) in grad.parameters().unwrap() {
            let expected_grad = &expected.parameters[&format!("h0.{name}")];
            max = max.max(close(&down(buffer), expected_grad, name));
            checked += expected_grad.len();
        }
        for (row, &segment) in dx.chunks_exact(s.token).zip(&f.segments) {
            if segment == -1 {
                assert!(row.iter().all(|&v| v == 0.0));
            }
        }
        if sparse {
            assert_isolated(&f, &dx);
        }
        eprintln!(
            "SM80 fixed head reverse sparse={sparse} parameter_tensors=17 compared={checked} max_abs_error={max:e}"
        );
    }
    let invalid = d.upload(&vec![f32::NAN; s.rows * s.head]).unwrap();
    assert!(
        vjp.backward(
            &stream, &mut gemm, &slots, &read_vjp, &x, &seg, weights, &tape, &invalid, &mut grad
        )
        .is_err()
    );
    assert!(grad.activation().is_none());
    assert!(grad.parameters().is_none());
    eprintln!("SM80 fixed head reverse rejects active nonfinite seeds and invalidates old results");
}
