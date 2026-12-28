use super::*;

fn trained() -> Result<Decoder> {
    let mut m = model()?
        .with_span_grouping(true)?
        .with_role_writes(true)?
        .with_flexible_spans(true)?
        .with_role_prior(true)?
        .with_supported_routes(true)?
        .with_route_cost(0.2)?;
    let p = m.spans.as_mut().unwrap();
    for _ in 0..32 {
        for &q in b"ABCDEF" {
            observe(p, &batch(b"A1B2C3D4E5F6", q), 0.8, 1);
        }
    }
    m.weights
        .tensor_mut("verify.weight")
        .unwrap()
        .data_mut()
        .fill(0.);
    m.weights
        .tensor_mut("verify.bias")
        .unwrap()
        .data_mut()
        .fill(1.);
    Ok(m)
}

#[test]
fn fixed_columns_never_supply_the_query_or_answer() -> Result<()> {
    let original = trained()?;
    assert!(!original.record_pairs());
    let m = original.clone().with_record_pairs(true)?;
    let p = m.spans.as_ref().unwrap();
    let compact = b"A2B1C4D3E6F5";
    let mut expected = original.session();
    expected.prefill(&[], compact)?;
    let scores = expected.byte(b'D')?;
    assert!(expected.decision().unwrap().merged);
    for frame in [
        b"A:2;B:1;C:4;D:3;E:6;F:5;".as_slice(),
        "A→2。B→1。C→4。D→3。E→6。F→5。".as_bytes(),
        b"(A,2)(B,1)(C,4)(D,3)(E,6)(F,5)",
    ] {
        assert!(original.spans.as_ref().unwrap().transfer(frame).is_none());
        assert_eq!(
            super::super::records::pairs(frame).as_deref(),
            Some(compact.as_slice())
        );
        let plan = p.transfer(frame).unwrap();
        assert_eq!(plan.select(b'D', 0).unwrap().1, compact);
        assert!(plan.select(b':', 0).is_none());
        for i in 0..=frame.len() {
            let mut s = m.session();
            s.prefill(&[], &frame[..i])?;
            s.prefill(&[], &frame[i..])?;
            check(&scores, &s.byte(b'D')?);
            let act = s.decision().unwrap();
            assert!(act.transferred && act.merged);
        }
        for q in [b'D', b'X'] {
            let mut a = m.session();
            let mut b = m.session();
            a.prefill_eager(&[], frame)?;
            for &byte in frame {
                b.prefill_byte(byte)?;
            }
            check(&a.byte(q)?, &b.byte(q)?);
            assert_eq!(a.decision(), b.decision());
            let mut c = m.session();
            c.prefill(&[], frame)?;
            assert_eq!(c.deferred_rows(), frame.len());
            let mut d = m.session();
            d.prefill_eager(&[], frame)?;
            check(&c.byte(q)?, &d.byte(q)?);
            assert_eq!(c.decision(), d.decision());
            assert_eq!(c.decision().unwrap().merged, q == b'D');
            check(&c.byte(b'.')?, &d.byte(b'.')?);
        }
    }
    Ok(())
}

#[test]
fn malformed_or_unsupported_rows_cannot_synthesize_a_match() -> Result<()> {
    let m = trained()?.with_record_pairs(true)?;
    let p = m.spans.as_ref().unwrap();
    for frame in [
        b"A:2;B:1;C:4;D:3".as_slice(),
        b"A:2;B:1;C:4;",
        b"A:2;B:1;C:4;D:3!",
        b"A:1;B:1;C:1;D:1;",
        b"A:1;A:2;A:3;A:4;",
        b"A:1;B:2;C:3;D:\xff;",
        b"Q:1;R:2;S:3;T:4;",
        b"ordinary prose with a few extra blanks",
    ] {
        assert!(p.transfer(frame).is_none(), "{frame:?}");
    }
    let conflict = p.transfer(b"A:2;B:1;C:4;D:3;A:1;").unwrap();
    assert!(conflict.select(b'A', 0).is_none());
    assert!(conflict.select(b'B', 0).is_some());
    assert!(!super::super::records::possible(
        &[],
        b"The creature came out of the sea."
    ));
    assert!(model()?.with_record_pairs(true).is_err());
    let restored = Decoder::from_json(&m.to_json()?)?;
    assert!(restored.record_pairs());
    assert!(!m.clone().with_supported_routes(false)?.record_pairs());
    assert!(!m.clone().with_role_prior(false)?.record_pairs());
    assert!(!m.clone().with_flexible_spans(false)?.record_pairs());
    let mut bad: serde_json::Value = serde_json::from_str(&m.to_json()?).unwrap();
    bad["spans"]["supported_only"] = serde_json::json!(false);
    assert!(Decoder::from_json(&bad.to_string()).is_err());
    Ok(())
}

#[test]
fn shared_index_preserves_scores_independence_and_retry() -> Result<()> {
    let m = trained()?.with_record_pairs(true)?;
    let snapshot = m.to_json()?;
    let prepared = m.prepare_inference(true)?;
    assert_eq!(prepared.role_bytes(), 256 * (16 + 8) * 8);
    assert_eq!(m.prepare_inference(false)?.role_bytes(), 0);
    assert_eq!(prepared.decoder().to_json()?, snapshot);
    for policy in [m.default_policy(), Policy::Always, Policy::Off] {
        let mut cached = prepared.routed_session(policy)?;
        let mut reference = m.routed_session(policy)?;
        for prefix in [
            b"A1B2C3D4E5F6".as_slice(),
            b"D:1;A:3;B:2;C:4;",
            b"B2C4D1E6A3F5",
            b"A3A4D1E6",
            b"No records here.",
        ] {
            for q in [b'B', b'A', b'!'] {
                cached.reset();
                reference.reset();
                cached.prefill(&[], prefix)?;
                reference.prefill(&[], prefix)?;
                let mut other = prepared.session();
                other.prefill(&[], b"F3E1D2C5A4B6")?;
                other.byte(b'F')?;
                for id in [q, b'?', b'.'] {
                    check(&cached.byte(id)?, &reference.byte(id)?);
                    let a = cached.decision();
                    let b = reference.decision();
                    assert_eq!(
                        a.map(|d| (d.slot_writes, d.merged, d.ambiguous)),
                        b.map(|d| (d.slot_writes, d.merged, d.ambiguous))
                    );
                    assert_eq!(cached.cached_bytes(), reference.cached_bytes());
                }
            }
        }
    }
    Ok(())
}
