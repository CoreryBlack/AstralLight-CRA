use cra_general::train::ports::PairRule;
use cra_structure::{
    Any, batch,
    discover::{joint::JointFile, network::Graph, policy::Arm, *},
};
fn learner() -> Plastic {
    Plastic::new(
        Family::Prior,
        11,
        Some(Graph::new(Arm::Locked.anchor().unwrap(), 45)),
    )
}
fn evidence() -> Evidence {
    // Deliberately unrelated to decimal arithmetic.
    let mut e = Evidence::default();
    for c in 0..2 {
        for i in 0..7 {
            e.history.push([c, i, 1, 0, (3 * i + c) % 7, i % 2]);
            e.history.push([c, i, 0, 1, (4 * i + 1) % 7, 1]);
        }
    }
    e
}
#[test]
fn same_deployment_same_bytes_and_no_update_at_inference() -> Any<()> {
    let mut f = learner();
    let obs = evidence();
    let stream = batch(5, &[6, 2, 3, 0, 6, 3, 7, 11, 6, 3])?;
    let before = f.base.weights();
    for _ in 0..3 {
        f.train_pair(&obs, &stream, &[0, 7], 0.003, PairRule::Mean)?;
    }
    let Encoder::Cra(t, _, _) = &f.base else {
        panic!()
    };
    assert_eq!(t.step_count(), 3);
    assert_eq!(f.age, 3);
    assert_ne!(before, f.base.weights());
    let (v, signals) = f.calibrate(&obs);
    let file = f.picture(Some(v.read.clone()));
    assert_eq!(file.sizes()[0], 2175);
    let b = bincode::serialize(&file)?;
    let m: JointFile = bincode::deserialize(&b)?;
    let net = m.open()?;
    let q = Query {
        context: 0,
        frames: vec![[3, 1], [2, 6], [0, 1]],
    };
    let correct = v.predict(&signals, &q, Intervention::Original).0;
    let a = net.recall(&stream, 40)?;
    assert_eq!(correct, net.predict(&q, Intervention::Original)?);
    assert_eq!(a, net.recall(&stream, 40)?);
    assert_eq!(correct, net.predict(&q, Intervention::Original)?);
    assert_eq!(b, bincode::serialize(&f.picture(Some(v.read)))?);
    Ok(())
}
#[test]
fn joint_rejects_invalid_targets_before_any_parameter_changes() -> Any<()> {
    let mut f = learner();
    let before = f.base.state();
    let graph = f.graph.as_ref().unwrap().params.clone();
    let x = batch(5, &[1, 7, 2, 3, 1])?;
    assert!(
        f.train_pair(&evidence(), &x, &[500], 0.003, PairRule::Mean)
            .is_err()
    );
    assert!(f.preserve_and_learn(&[0.; 1], &x, &[5], 1., 0.003).is_err());
    assert_eq!(f.base.state(), before);
    assert_eq!(graph, f.graph.unwrap().params);
    assert_eq!(f.age, 0);
    Ok(())
}
#[test]
fn a_missed_read_cannot_be_rescued_by_a_fallback() -> Any<()> {
    let f = learner();
    let (v, _) = f.calibrate(&evidence());
    let mut file = f.picture(Some(v.read));
    let s = [6, 2, 3, 0, 6].repeat(64);
    let x = batch(5, &s)?;
    let bias = file.weights.get_mut("lm_head.bias").unwrap();
    bias[14] = 1e6;
    let net = file.clone().open()?;
    let compound = net.compose(0, &x, 40, Intervention::Original)?;
    assert_eq!(compound.inputs, vec![14; 64]);
    assert!(compound.outputs.is_none());
    assert!(
        net.compose(0, &batch(5, &s[..15])?, 40, Intervention::Original)
            .is_err()
    );
    assert!(net.recall(&x, 0).is_err());
    let bias = file.weights.get_mut("lm_head.bias").unwrap();
    bias[14] = 0.;
    bias[1] = 1e6;
    let net = file.open()?;
    let composed = net.compose(0, &x, 40, Intervention::Original)?;
    let direct = net.predict(
        &Query {
            context: 0,
            frames: vec![[1, 1]; 32],
        },
        Intervention::Original,
    )?;
    assert_eq!(composed.inputs, vec![1; 64]);
    assert_eq!(composed.outputs.unwrap(), direct);
    assert_eq!(net.recall(&x, 40)?.0, composed.inputs);
    Ok(())
}
#[test]
fn freezing_an_interface_keeps_graph_and_checks_dimensions() -> Any<()> {
    let mut f = learner();
    let trace = f.base.signals();
    let old = f.graph.as_ref().unwrap().params.clone();
    let s = batch(5, &[1, 8, 6, 3, 1])?;
    for _ in 0..3 {
        f.preserve_and_learn(&trace, &s, &[8], 1., 0.003)?;
    }
    assert_eq!(&old, &f.graph.as_ref().unwrap().params);
    let (v, _) = f.calibrate(&evidence());
    let mut m = f.picture(Some(v.read));
    let graph = bincode::serialize(&m.read)?;
    assert!(m.refine_trace(&[], 10).is_err());
    let changes = m.refine_trace(&trace, 8)?;
    assert!(changes.best_norm < changes.residuals[0]);
    assert_eq!(graph, bincode::serialize(&m.read)?);
    let mut invalid = m.clone();
    invalid.weights.values_mut().next().unwrap()[0] = f64::NAN;
    assert!(invalid.open().is_err());
    let mut invalid = m.clone();
    invalid.key = 1;
    assert!(invalid.open().is_err());
    let mut invalid = m.clone();
    invalid.weights.pop_first();
    assert!(invalid.open().is_err());
    Ok(())
}
