use std::fs::OpenOptions;

use serde::Serialize;

use super::*;

// This is a separate behavior envelope, not the same-precision oracle gate.
const BEHAVIOR_FORWARD: Tolerance = Tolerance {
    abs: 0.015,
    rel: 0.02,
};
const BEHAVIOR_GRADIENT: Tolerance = Tolerance {
    abs: 0.01,
    rel: 0.05,
};
const HEAD_FIELDS: [&str; 4] = [
    "query_projection",
    "key_after_rope",
    "value_projection",
    "pooled_read",
];
const ROUND_FIELDS: [&str; 7] = [
    "query_after_rope",
    "relation_query",
    "position_read",
    "relation_read",
    "gate",
    "mixed_read",
    "state_after_write",
];

#[derive(Debug, PartialEq, Serialize)]
struct Role {
    order: Vec<usize>,
    scores_in_prefix_order: Vec<f64>,
    adjacent_score_gaps: Vec<f64>,
}

#[derive(Debug, PartialEq, Serialize)]
struct Round {
    round: usize,
    slot: usize,
    prefix: Vec<usize>,
    ranks: [Role; 2],
    values: [Vec<f64>; 7],
}

#[derive(Debug, PartialEq, Serialize)]
struct Head {
    location: [usize; 4], // sample, one-based block, row, zero-based head
    values: [Vec<f64>; 4],
    reads: Vec<Round>,
}

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Trace {
    casts: usize,
    cra_kv_projection_reads: usize,
    shadow_cra_kv_projection_reads: usize,
    heads: Vec<Head>,
}

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct SlotNorm {
    location: [usize; 4],
    round: usize,
    slot: usize,
    pub(super) l2: f64,
}

impl Trace {
    pub(super) fn state_norms(&self) -> Vec<SlotNorm> {
        self.heads
            .iter()
            .flat_map(|head| {
                head.reads.iter().map(|read| SlotNorm {
                    location: head.location,
                    round: read.round,
                    slot: read.slot,
                    l2: read.values[6].iter().map(|v| v * v).sum::<f64>().sqrt(),
                })
            })
            .collect()
    }
}

struct Mode {
    binary: PathBuf,
    tag: String,
}

impl Mode {
    fn new(id: &str, suffix: &str) -> Self {
        let binary = PathBuf::from(env::var_os(format!("CRA_DECODER_{id}")).unwrap());
        let tag = env::var(format!("CRA_DECODER_{id}_BACKEND")).unwrap();
        assert!(binary.is_file());
        assert!(tag == format!("host-{suffix}") || tag == format!("cuda-sm80-{suffix}"));
        Self { binary, tag }
    }

    fn trace(&self, case: &Case, input: &Input, request: &str) -> (Output, Trace) {
        let label = format!("{}/{}", case.arm, self.tag);
        let raw = run_program(&self.binary, &label, request, &["--trace"]);
        let result = raw
            .split_at(
                raw.windows(b"trace-v1 ".len())
                    .position(|w| w == b"trace-v1 ")
                    .unwrap(),
            )
            .0;
        assert_eq!(result, run(&self.binary, &label, request));
        parse_trace(&raw, &label, &self.tag, case, &input.batch)
    }
}

pub(super) fn parse_trace(
    raw: &[u8],
    label: &str,
    tag: &str,
    case: &Case,
    batch: &Batch,
) -> (Output, Trace) {
    let (result, trace) = std::str::from_utf8(raw)
        .unwrap()
        .split_once("trace-v1 ")
        .unwrap();
    let output = parse(result.as_bytes(), label, tag, case, batch);
    let mut t = Tokens {
        rest: trace.split_ascii_whitespace(),
        label,
        index: 0,
    };
    let reads = output.pairs.iter().map(Vec::len).sum::<usize>();
    let rounds = CONFIG.rounds * CONFIG.slots;
    assert_eq!(reads % rounds, 0);
    let heads = reads / rounds;
    t.count("trace heads", heads);
    t.count("trace reads", reads);
    let casts = t.number("BF16 operand casts");
    assert_eq!(casts > 0, tag.contains("bf16"));
    let cra_kv_projection_reads = t.number("CRA K/V projections");
    assert_eq!(cra_kv_projection_reads, heads);
    let shadow_cra_kv_projection_reads = t.number("shadow CRA K/V projections");
    assert_eq!(
        shadow_cra_kv_projection_reads,
        if tag.ends_with("fp32-selection") {
            heads
        } else {
            0
        }
    );
    let mut head_traces = Vec::new();
    if case.id == 2 {
        for (sample, rows) in batch.iter().enumerate() {
            for block in CONFIG.selected {
                for (row, token) in rows.iter().enumerate() {
                    let Some(token) = token else {
                        continue;
                    };
                    let prefix = (0..=row)
                        .filter(|&i| rows[i].is_some_and(|r| r.segment == token.segment))
                        .collect::<Vec<_>>();
                    for head in 0..CONFIG.heads {
                        let location = [sample, block, row, head];
                        for index in location {
                            t.count("trace location", index);
                        }
                        let values = trace_values(&mut t, [4, 4, 4, 4]);
                        let reads = (0..rounds)
                            .map(|i| {
                                let (round, slot) = (i / CONFIG.slots, i % CONFIG.slots);
                                t.count("round", round);
                                t.count("slot", slot);
                                t.count("prefix length", prefix.len());
                                for &index in &prefix {
                                    t.count("prefix row", index);
                                }
                                let ranks = std::array::from_fn(|_| {
                                    let order: Vec<usize> =
                                        (0..prefix.len()).map(|_| t.number("rank index")).collect();
                                    let mut indices = order.clone();
                                    indices.sort_unstable();
                                    assert_eq!(indices, (0..prefix.len()).collect::<Vec<_>>());
                                    let scores: Vec<f64> = (0..prefix.len())
                                        .map(|_| t.finite("endpoint score"))
                                        .collect();
                                    let adjacent_score_gaps: Vec<_> = order
                                        .windows(2)
                                        .map(|p| {
                                            let gap = scores[p[0]] - scores[p[1]];
                                            assert!(gap > 0.0 || (gap == 0.0 && p[0] < p[1]));
                                            gap
                                        })
                                        .collect();
                                    Role {
                                        order,
                                        scores_in_prefix_order: scores,
                                        adjacent_score_gaps,
                                    }
                                });
                                Round {
                                    round,
                                    slot,
                                    prefix: prefix.clone(),
                                    ranks,
                                    values: trace_values(&mut t, [4, 3, 4, 4, 1, 4, 4]),
                                }
                            })
                            .collect();
                        head_traces.push(Head {
                            location,
                            values,
                            reads,
                        });
                    }
                }
            }
        }
    }
    assert_eq!(head_traces.len(), heads);
    assert!(t.rest.next().is_none());
    (
        output,
        Trace {
            casts,
            cra_kv_projection_reads,
            shadow_cra_kv_projection_reads,
            heads: head_traces,
        },
    )
}

fn trace_values<const N: usize>(t: &mut Tokens<'_>, sizes: [usize; N]) -> [Vec<f64>; N] {
    sizes.map(|n| (0..n).map(|_| t.finite("trace value")).collect())
}

#[derive(Default, Serialize)]
struct ErrorStats {
    n: usize,
    max_abs: f64,
    outside: usize,
}

fn error(got: &[f64], want: &[f64], tol: Tolerance) -> ErrorStats {
    assert_eq!(got.len(), want.len());
    let mut stats = ErrorStats {
        n: got.len(),
        ..ErrorStats::default()
    };
    for (&a, &b) in got.iter().zip(want) {
        let e = (a - b).abs();
        stats.max_abs = stats.max_abs.max(e);
        stats.outside += usize::from(e > tol.abs + tol.rel * b.abs());
    }
    stats
}

fn differences<const N: usize>(
    a: &[Vec<f64>; N],
    b: &[Vec<f64>; N],
    names: [&str; N],
) -> BTreeMap<String, ErrorStats> {
    names
        .into_iter()
        .zip(a.iter().zip(b))
        .map(|(n, (x, y))| (n.into(), error(x, y, BEHAVIOR_FORWARD)))
        .collect()
}

fn replay_request(mut request: String, pairs: &PairLists) -> String {
    writeln!(
        request,
        "replay {}",
        pairs.iter().map(Vec::len).sum::<usize>()
    )
    .unwrap();
    for list in pairs.iter().flatten() {
        write!(request, "{}", list.len()).unwrap();
        for [l, r] in list {
            write!(request, " {l} {r}").unwrap();
        }
        request.push('\n');
    }
    request
}

fn rejects_replay(mode: &Mode, request: &str) {
    let mut child = Command::new(&mode.binary)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let written = child.stdin.take().unwrap().write_all(request.as_bytes());
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(2),
        "{} accepted a disallowed replay",
        mode.tag
    );
    assert!(output.stdout.is_empty());
    assert_eq!(output.stderr, b"invalid bounded decoder input\n");
    if let Err(error) = written {
        assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe);
    }
}

fn shortlisted(r: &Round, role: usize) -> Vec<usize> {
    r.ranks[role]
        .order
        .iter()
        .take(CONFIG.shortlist)
        .map(|&i| r.prefix[i])
        .collect()
}

fn ranked_cross(r: &Round) -> Vec<(usize, usize, [usize; 2])> {
    let [l, r] = [shortlisted(r, 0), shortlisted(r, 1)];
    let mut cross = Vec::new();
    for (i, &left) in l.iter().enumerate() {
        for (j, &right) in r.iter().enumerate() {
            if left != right {
                cross.push((i + j, i, [left, right]));
            }
        }
    }
    cross.sort_unstable();
    cross
}

fn check_ranked_cross(round: &Round, pairs: &[[usize; 2]]) {
    let ranked = ranked_cross(round)
        .iter()
        .take(CONFIG.pair_cap)
        .map(|x| x.2)
        .collect::<Vec<_>>();
    assert_eq!(ranked, pairs);
}

fn set_eq<T: Ord + Clone>(a: &[T], b: &[T]) -> bool {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    a.sort_unstable();
    b.sort_unstable();
    a == b
}

fn named_errors(input: &Input, got: &[f64], want: &[f64]) -> BTreeMap<String, ErrorStats> {
    let mut end = 0;
    input
        .leaves
        .iter()
        .map(|(name, leaf)| {
            let start = end;
            end += leaf.values.len();
            (
                name.clone(),
                error(&got[start..end], &want[start..end], BEHAVIOR_GRADIENT),
            )
        })
        .collect()
}

#[test]
#[ignore = "requires matched P1/P2/P3 fixture executables and explicit backend tags"]
fn decoder_precision_counterfactual() {
    let modes = [
        Mode::new("P1", "f32"),
        Mode::new("P2", "bf16"),
        Mode::new("P3", "bf16-fp32-selection"),
    ];
    assert!(
        modes
            .iter()
            .all(|mode| mode.tag.starts_with("host-") == modes[0].tag.starts_with("host-"))
    );
    let mut records = BTreeMap::new();
    for case in &CASES {
        let input: Input = serde_json::from_str(case.input_json).unwrap();
        let request = encode(case, &input, &input.batch);
        let [(fp32, base), (bf16, auto), (p3, fixed)] =
            modes.each_ref().map(|m| m.trace(case, &input, &request));
        assert_eq!(fp32.targets, bf16.targets);
        assert_eq!(fp32.targets, p3.targets);
        assert_eq!(
            fp32.pairs, p3.pairs,
            "P3 must use the complete independent FP32 schedule"
        );
        assert_eq!(
            auto.casts, fixed.casts,
            "each retained pair has identical arithmetic count"
        );
        if case.id == 2 {
            let scheduled = replay_request(request.clone(), &fp32.pairs);
            rejects_replay(&modes[2], &scheduled);
            let mut invalid = fp32.pairs.clone();
            let first = invalid.iter_mut().flatten().flatten().next().unwrap();
            first[1] = first[0];
            rejects_replay(&modes[1], &replay_request(request, &invalid));
            let (replay, replay_trace) = modes[1].trace(case, &input, &scheduled);
            assert_eq!(p3.pairs, replay.pairs);
            assert_eq!(p3.logits, replay.logits);
            assert_eq!(p3.gradients, replay.gradients);
            assert_eq!(p3.mean_loss, replay.mean_loss);
            assert_eq!(fixed.heads, replay_trace.heads);
        } else {
            assert_eq!(p3.logits, bf16.logits);
            assert_eq!(p3.gradients, bf16.gradients);
            assert_eq!(p3.mean_loss, bf16.mean_loss);
        }
        let base_pairs = fp32.pairs.iter().flatten().collect::<Vec<_>>();
        let auto_pairs = bf16.pairs.iter().flatten().collect::<Vec<_>>();
        let mut differences_by_head = Vec::new();
        let mut pair_membership_changed = 0;
        let mut pair_order_changed = 0;
        let mut overlap = 0;
        let mut pair_count = 0;
        let mut shortlist_changed = [0; 2];
        let mut shortlist_reordered = [0; 2];
        let mut cross_rank_changed = 0;
        let mut read_index = 0;
        for ((b, a), f) in base.heads.iter().zip(&auto.heads).zip(&fixed.heads) {
            assert_eq!(b.location, a.location);
            assert_eq!(b.location, f.location);
            let mut reads = Vec::new();
            for ((br, ar), fr) in b.reads.iter().zip(&a.reads).zip(&f.reads) {
                let (bp, ap) = (base_pairs[read_index], auto_pairs[read_index]);
                check_ranked_cross(br, bp);
                check_ranked_cross(ar, ap);
                let pair_members_changed = !set_eq(bp, ap);
                pair_membership_changed += usize::from(pair_members_changed);
                pair_order_changed += usize::from(bp != ap && !pair_members_changed);
                pair_count += bp.len();
                overlap += bp.iter().filter(|p| ap.contains(p)).count();
                for role in 0..2 {
                    let (l, r) = (shortlisted(br, role), shortlisted(ar, role));
                    shortlist_changed[role] += usize::from(!set_eq(&l, &r));
                    shortlist_reordered[role] += usize::from(l != r && set_eq(&l, &r));
                }
                let (base_cross, auto_cross, fixed_cross) =
                    (ranked_cross(br), ranked_cross(ar), ranked_cross(fr));
                cross_rank_changed += usize::from(base_cross != auto_cross);
                reads.push(serde_json::json!({
                    "round": br.round, "slot": br.slot,
                    "pairs_fp32": bp, "pairs_autonomous": ap,
                    "rank_sum_fp32": base_cross, "rank_sum_bf16": auto_cross,
                    "rank_sum_bf16_fixed_state_counterfactual": fixed_cross,
                    "fixed_vs_fp32": differences(&fr.values, &br.values, ROUND_FIELDS),
                    "auto_vs_fixed": differences(&ar.values, &fr.values, ROUND_FIELDS),
                    "state_l2": ([br, ar, fr].map(|r| r.values[6].iter().map(|v| v * v).sum::<f64>().sqrt())),
                }));
                read_index += 1;
            }
            differences_by_head.push(serde_json::json!({
                "location": b.location,
                "fixed_vs_fp32": differences(&f.values, &b.values, HEAD_FIELDS),
                "auto_vs_fixed": differences(&a.values, &f.values, HEAD_FIELDS),
                "reads": reads,
            }));
        }
        assert_eq!(read_index, base_pairs.len());
        let mut envelopes = BTreeMap::new();
        for (key, got, want) in [
            ("fixed_vs_fp32", &p3, &fp32),
            ("auto_vs_fixed", &bf16, &p3),
            ("auto_vs_fp32", &bf16, &fp32),
        ] {
            let logits = error(&got.logits, &want.logits, BEHAVIOR_FORWARD);
            let loss = error(&[got.mean_loss], &[want.mean_loss], BEHAVIOR_FORWARD);
            let grads = error(&got.gradients, &want.gradients, BEHAVIOR_GRADIENT);
            let status = if logits.outside + loss.outside + grads.outside == 0 {
                "WITHIN_ENVELOPE"
            } else if key == "auto_vs_fixed" {
                "COUNTERFACTUAL_EFFECT"
            } else {
                "NUMERICAL_DRIFT"
            };
            eprintln!(
                "{} {key} {status}: max logits={:.8e} loss={:.8e} gradient={:.8e}, outside={}/{}/{}",
                case.arm,
                logits.max_abs,
                loss.max_abs,
                grads.max_abs,
                logits.outside,
                loss.outside,
                grads.outside
            );
            envelopes.insert(key, serde_json::json!({"status": status, "logits": logits, "loss": loss, "gradients": grads, "by_tensor": named_errors(&input, &got.gradients, &want.gradients)}));
        }
        let discrete = if pair_membership_changed + pair_order_changed > 0 {
            "DISCRETE_SELECTION_DRIFT"
        } else {
            "EXACT_PAIR_LISTS"
        };
        eprintln!(
            "{} {discrete}: lists={read_index} members_changed={pair_membership_changed} order_only={pair_order_changed} overlap={overlap}/{pair_count} shortlist_member_changes={shortlist_changed:?} shortlist_reorders={shortlist_reordered:?} rank_sum_changes={cross_rank_changed}",
            case.arm
        );
        records.insert(case.arm, serde_json::json!({
            "envelopes": envelopes, "discrete_status": discrete,
            "pair_lists": read_index, "membership_changed": pair_membership_changed, "order_only": pair_order_changed,
            "pair_overlap": overlap, "pair_count": pair_count,
            "shortlist_membership_changed": shortlist_changed, "shortlist_reordered": shortlist_reordered,
            "ranked_cross_changed": cross_rank_changed, "trace_differences": differences_by_head,
            "fp32": base, "autonomous": auto, "fixed_fp32_pairs": fixed,
        }));
    }
    if let Some(path) = env::var_os("CRA_DECODER_DIAGNOSTICS_OUT") {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap();
        serde_json::to_writer(file, &serde_json::json!({
            "modes": modes.each_ref().map(|m| &m.tag),
            "head_location_fields": ["sample", "block_1based", "row", "head"],
            "roles": ["left", "right"], "head_values": HEAD_FIELDS, "round_values": ROUND_FIELDS,
            "behavior_tolerances": {"forward": [BEHAVIOR_FORWARD.abs, BEHAVIOR_FORWARD.rel], "gradient": [BEHAVIOR_GRADIENT.abs, BEHAVIOR_GRADIENT.rel]},
            "arms": records,
        })).unwrap();
    }
}
