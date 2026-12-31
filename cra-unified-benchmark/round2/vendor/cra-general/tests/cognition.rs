//! A two-switch environment. No number parser, school archive or grader.
use Term::{Literal, Slot};
use cra_general::cognition::{
    Agenda, Body, Catalog, Evidence, Fault, Graph, Host, Link, Outcome, Phase, Term,
};

struct Switches(usize);

impl Host<bool> for Switches {
    fn enter(&mut self, _: usize, _: [bool; 2]) -> Outcome<()> {
        self.0 = self.0.checked_sub(1).ok_or(Fault::Exhausted)?;
        Ok(())
    }
    fn leaf(&mut self, _: usize, [left, right]: [bool; 2]) -> Outcome<bool> {
        Ok(left && !right)
    }
    fn test(&mut self, left: bool, right: bool) -> bool {
        left != right
    }
    fn stream(&self, bit: bool) -> Outcome<(bool, Vec<bool>)> {
        Ok((false, vec![bit, true]))
    }
}
fn gate(left: Term<bool>, right: Term<bool>) -> Term<bool> {
    Term::Call {
        unit: 0,
        port: 0,
        args: [Box::new(left), Box::new(right)],
    }
}

#[test]
fn only_ready_links_compete_for_priority() -> Outcome<()> {
    let link = |left, right| Link {
        unit: 0,
        port: 0,
        left,
        right,
    };
    let links = [link(0, 1), link(2, 3), link(4, 5), link(6, 6)];
    let serial = Agenda::serial(4);
    let priority = Agenda::new(vec![0.1, 0.2, 0.4, 0.3])?;
    let run = |a: &Agenda| a.execute(&[true, false, false, true], &links, |_, [a, b]| Ok(a && !b));
    let expected = run(&serial)?;
    let actual = run(&priority)?;
    assert_eq!(expected.order, [0, 1, 2, 3]);
    assert_eq!(actual.order, [1, 0, 2, 3]);
    assert_eq!(actual.choices, 1);
    assert_eq!(actual.slots, expected.slots);
    assert_eq!(Agenda::new(vec![-0.1]), Err(Fault::Invalid));
    assert_eq!(Agenda::new(vec![f64::NAN]), Err(Fault::Invalid));
    Ok(())
}

#[test]
fn reuse_requires_matching_identity_and_order_not_equal_values() {
    let catalog = Catalog::new(vec![Body::Leaf]).unwrap();
    let terms = [
        gate(Slot(0), Slot(1)),
        gate(Slot(0), Slot(1)),
        gate(Slot(1), Slot(0)),
        gate(Slot(2), Slot(1)),
    ];
    let graph = Graph::compile(3, &terms).unwrap();
    assert_eq!(graph.roots(), [3, 3, 4, 5]);
    assert_eq!((graph.unshared(), graph.links().len()), (4, 3));
    let mut h = Switches(3);
    let run = graph
        .run(&catalog, &mut h, &Agenda::serial(3), &[true, false, true])
        .unwrap();
    assert_eq!(&run.slots[3..], &[true, false, true]);
    assert_eq!(h.0, 0);
    assert_eq!(
        graph.run(&catalog, &mut h, &Agenda::serial(3), &[false, true, true]),
        Err(Fault::Exhausted)
    );
}

#[test]
fn a_missing_dependency_is_distinct_from_execution_failure() {
    let catalog = Catalog::new(vec![Body::Leaf]).unwrap();
    let rule = Term::Select {
        test: [Box::new(Slot(0)), Box::new(Slot(1))],
        yes: Box::new(Slot(2)),
        no: Box::new(gate(Slot(1), Slot(0))),
    };
    let mut h = Switches(1);
    assert_eq!(
        catalog.evaluate(&mut h, &rule, &[true, false]),
        Err(Fault::Missing(2))
    );
    assert_eq!(
        catalog.evaluate(&mut h, &rule, &[true, false, true]),
        Ok(true)
    );
    assert_eq!(catalog.evaluate(&mut h, &rule, &[false, false]), Ok(false));
    assert_eq!(
        catalog.evaluate(&mut h, &rule, &[false, false]),
        Err(Fault::Exhausted)
    );
    assert!(Graph::compile(3, [&rule]).is_err());
    assert!(Catalog::new(vec![Body::Emit(vec![gate(Slot(0), Slot(1))])]).is_err());
    let cyclic = [Link {
        unit: 0,
        port: 0,
        left: 0,
        right: 2,
    }];
    assert_eq!(Agenda::serial(2).plan(&cyclic), Err(Fault::Invalid));
}

#[test]
fn repeated_actions_read_a_snapshot_and_detect_no_progress() {
    let pair = [Slot(1), Slot(0)];
    let catalog = Catalog::new(vec![
        Body::Scan {
            axis: 0,
            start: vec![Slot(0), Literal(false)],
            alternate: None,
            step: vec![Slot(3), Slot(2)],
        },
        Body::Share {
            source: 0,
            axis: 1,
            alternate: None,
        },
        Body::Iterate {
            test: pair.clone(),
            finish: Slot(1),
            update: pair,
            limit: 2,
        },
    ])
    .unwrap();
    let mut h = Switches(3);
    assert_eq!(catalog.run(&mut h, 0, [false, true]), Ok([true, false]));
    assert_eq!(catalog.run(&mut h, 1, [false, true]), Ok([false, false]));
    assert_eq!(catalog.run(&mut h, 2, [false, false]), Err(Fault::Stalled));
}

#[test]
fn pending_evidence_survives_restart_and_cannot_verify_itself() {
    type Observations = Evidence<u8, Vec<u8>>;
    let mut ev = Observations::new(2, 1).unwrap();
    let propose = |xs: &[u8]| -> Outcome<Vec<u8>> { Ok(xs.to_vec()) };
    let check = |xs: &[u8], h: &Vec<u8>, ys: &[u8]| -> Outcome<bool> {
        assert_eq!(xs, h);
        assert_eq!(ys, [9]);
        Ok(false)
    };
    assert_eq!(ev.receive(1, propose, check), Ok(Phase::Collecting));
    assert_eq!(
        ev.receive(4, |_| Err(Fault::Exhausted), check),
        Err(Fault::Exhausted)
    );
    assert_eq!(ev.examples(), [1]);
    assert_eq!(ev.receive(2, propose, check), Ok(Phase::Reviewing));
    let mut restored: Observations =
        serde_json::from_slice(&serde_json::to_vec(&ev).unwrap()).unwrap();
    assert_eq!(
        restored.receive(3, propose, |_, _, _| Err(Fault::Exhausted)),
        Err(Fault::Exhausted)
    );
    assert!(restored.checks().is_empty());
    assert_eq!(restored.receive(9, propose, check), Ok(Phase::Rejected));
    assert_eq!(restored.receive(1, propose, check), Err(Fault::Invalid));
    assert_eq!(restored.examples(), [1, 2]);
}
