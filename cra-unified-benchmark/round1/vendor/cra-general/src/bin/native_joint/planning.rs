//! Composition probe. Only the scorer and the explicitly named oracle
//! receive the ordered test program and the actual image class.
use super::*;
use cra_general::{
    multimodal::{
        Knowledge, Policy,
        planning::{Budget, Example, Planner, Search},
    },
    relation::CompiledReader,
};
use serde::Serialize;

const TAGS: [[u8; 2]; 4] = [*b"qx", *b"Fp", *b"gu", *b"WT"];
const BUDGET: Budget = Budget {
    trials: 6,
    hops: 36,
};
const NAMES: [&str; 12] = [
    "direct",
    "proposal",
    "random",
    "shortest",
    "ranked_3",
    "ranked",
    "plausible",
    "random_wide",
    "recover",
    "random_recover",
    "exhaustive",
    "oracle",
];
const RECOVERY: Budget = Budget {
    trials: 40,
    hops: 192,
};
const WIDE: Budget = Budget {
    trials: 16,
    hops: 96,
};
const GROUPS: [&str; 7] = [
    "identity", "single", "pair", "triple", "missing", "blind", "corrupt",
];
type Table = [[usize; 4]; 3];

fn draw(rng: &mut SplitMix64, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

fn world(rng: &mut SplitMix64) -> Table {
    let mut table = [[0, 1, 2, 3]; 3];
    for row in &mut table {
        shuffle(row, rng);
    }
    table
}
fn answer(table: &Table, program: &[usize], start: usize) -> usize {
    program.iter().fold(start, |s, &r| table[r][s])
}

fn encode(table: &Table, rng: &mut SplitMix64) -> Any<(Tensor, Tensor)> {
    let mut keys = Tensor::zeros(vec![12, 7])?;
    let mut values = Tensor::zeros(vec![12, 4])?;
    let mut ids: Vec<_> = (0..12).collect();
    shuffle(&mut ids, rng);
    for (i, j) in ids.into_iter().enumerate() {
        keys.data_mut()[i * 7 + j / 3] = 1.;
        keys.data_mut()[i * 7 + 4 + j % 3] = 1.;
        values.data_mut()[i * 4 + table[j % 3][j / 3]] = 1.;
    }
    Ok((keys, values))
}

fn example(rng: &mut SplitMix64, path: &[usize], table: Table) -> Any<Example> {
    let start = draw(rng, 4);
    let end = answer(&table, path, start);
    let (keys, values) = encode(&table, rng)?;
    Ok(Example {
        keys,
        values,
        start,
        end,
    })
}

struct Task {
    cues: [u8; 3],
    examples: Vec<Example>,
    keys: Tensor,
    values: Tensor,
}

fn task(
    rng: &mut SplitMix64,
    path: &[usize],
    condition: &str,
    query: &Table,
    training: &[Table],
) -> Any<Task> {
    let mut cues = [0; 3];
    for (i, c) in cues.iter_mut().enumerate() {
        *c = TAGS[path.get(i).copied().unwrap_or(3)][draw(rng, 2)];
    }
    shuffle(&mut cues, rng);
    match condition {
        "missing" => cues[draw(rng, 3)] = b'?',
        "blind" => cues.fill(b'?'),
        "corrupt" => cues[draw(rng, 3)] = TAGS[3][draw(rng, 2)],
        _ => {}
    }
    let mut used = vec![*query];
    let mut examples = Vec::new();
    while examples.len() < 5 {
        let table = world(rng);
        if used.contains(&table) || training.contains(&table) {
            continue;
        }
        used.push(table);
        examples.push(example(rng, path, table)?);
    }
    let (keys, values) = encode(query, rng)?;
    Ok(Task {
        cues,
        examples,
        keys,
        values,
    })
}

fn raw_merge(reader: &CompiledReader, t: &Task, path: &[usize], row: &mut [f64]) -> Any<usize> {
    if path.is_empty() {
        return Ok(0);
    }
    let mut steps = Vec::new();
    for &r in path {
        let mut op = Tensor::zeros(vec![3])?;
        op.data_mut()[r] = 1.;
        steps.push(op);
    }
    Knowledge {
        reader,
        keys: &t.keys,
        values: &t.values,
        alphabet: b"0123",
        steps: &steps,
    }
    .merge(row, 1. / 256.)?;
    Ok(path.len())
}

#[derive(Default, Serialize)]
struct Stats {
    n: usize,
    correct: usize,
    exact: usize,
    abstain: usize,
    false_accept: usize,
    fix: usize,
    harm: usize,
    proposals: usize,
    trials: usize,
    widened: usize,
    checks: usize,
    hops: usize,
    final_hops: usize,
    ms: f64,
}

fn best(row: &[f64]) -> usize {
    (0..256).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap()
}

fn score(
    reader: &CompiledReader,
    planner: &Planner<'_>,
    t: &Task,
    base: &[f64],
    hidden: &[usize],
    target: usize,
    random: u64,
    stats: &mut [Stats],
) -> Any<()> {
    let initial = best(base) == target;
    let offset = stats[0].n % NAMES.len();
    for shift in 0..NAMES.len() {
        let index = (offset + shift) % NAMES.len();
        let s = &mut stats[index];
        let mut row = base.to_vec();
        let now = Instant::now();
        let (exact, accepted) = match NAMES[index] {
            "direct" => (hidden.is_empty(), true),
            "proposal" => {
                let path = planner.first_proposal(&t.cues)?;
                s.proposals += planner.catalog_size();
                s.final_hops += raw_merge(reader, t, path, &mut row)?;
                (path == hidden, true)
            }
            "oracle" => {
                s.final_hops += raw_merge(reader, t, hidden, &mut row)?;
                (true, true)
            }
            name => {
                let mode = match name {
                    "random" => Search::Random(BUDGET, random),
                    "shortest" => Search::Shortest(BUDGET),
                    "ranked_3" => Search::Ranked(Budget {
                        trials: 3,
                        hops: 24,
                    }),
                    "ranked" => Search::Ranked(BUDGET),
                    "plausible" => Search::Plausible(WIDE),
                    "random_wide" => Search::Random(WIDE, random),
                    "recover" => Search::Recover(RECOVERY),
                    "random_recover" => Search::Random(RECOVERY, random),
                    "exhaustive" => Search::Exhaustive,
                    _ => unreachable!(),
                };
                let result = planner.search(&t.cues, &t.examples, mode)?;
                s.proposals += result.proposals;
                s.trials += result.trials;
                s.widened += usize::from(result.widened);
                s.hops += result.hops;
                s.checks += result.checks;
                if let Some(plan) = result.plan {
                    s.final_hops += plan.merge(reader, b"0123", &t.keys, &t.values, &mut row)?;
                    (plan.relations() == hidden, true)
                } else {
                    (false, false)
                }
            }
        };
        s.ms += now.elapsed().as_secs_f64() * 1000.;
        let correct = best(&row) == target;
        s.n += 1;
        s.correct += usize::from(correct);
        s.exact += usize::from(exact);
        s.abstain += usize::from(!accepted);
        s.false_accept += usize::from(accepted && !exact);
        s.fix += usize::from(correct && !initial);
        s.harm += usize::from(!correct && initial);
    }
    Ok(())
}

pub(super) fn probe(data: &Data, dir: &Path) -> Any<()> {
    let reader = CompiledReader::from_json(&fs::read_to_string(
        "experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json",
    )?)?;
    let mut ids = Vec::new();
    let cycle = [0, 1, 3, 2];
    for row in data.dev.chunks_exact(10) {
        for i in 0..4 {
            ids.extend([row[cycle[i]], row[cycle[(i + 1) % 4]]]);
        }
    }
    for seed in [101, 211, 307, 401] {
        let model = Decoder::from_json(&fs::read_to_string(
            dir.join(format!("adaptive-{seed}.json")),
        )?)?;
        let mut train_rng = SplitMix64::new(0x152810 ^ seed);
        let mut train = Vec::new();
        let mut training = Vec::new();
        for (op, tags) in TAGS.iter().enumerate() {
            let path = if op == 3 { vec![] } else { vec![op] };
            for &cue in tags {
                for _ in 0..6 {
                    let table = world(&mut train_rng);
                    training.push(table);
                    train.push((cue, example(&mut train_rng, &path, table)?));
                }
            }
        }
        shuffle(&mut train, &mut train_rng);
        let now = Instant::now();
        let mut planner = Planner::new(&reader, 3)?;
        for (cue, example) in &train {
            planner.observe(*cue, example)?;
        }
        let train_ms = now.elapsed().as_secs_f64() * 1000.;
        let mut rng = SplitMix64::new(0x885102 ^ seed);
        let mut totals: Vec<[Stats; NAMES.len()]> =
            (0..GROUPS.len()).map(|_| Default::default()).collect();
        let mut decode_ms = 0.;
        for chunk in ids.chunks_exact(B) {
            let (batch, labels) = data.vision(chunk, true);
            let now = Instant::now();
            let output = model.routed(&batch, Policy::default())?;
            decode_ms += now.elapsed().as_secs_f64() * 1000.;
            for (base, label) in output.logits.data().chunks_exact(256).zip(labels) {
                for (group, stats) in totals.iter_mut().enumerate() {
                    let hidden: Vec<_> = (0..group.min(3)).map(|_| draw(&mut rng, 3)).collect();
                    let query = loop {
                        let q = world(&mut rng);
                        if !training.contains(&q) {
                            break q;
                        }
                    };
                    let t = task(&mut rng, &hidden, GROUPS[group], &query, &training)?;
                    let target = 48 + answer(&query, &hidden, (label - b'0') as usize);
                    score(
                        &reader,
                        &planner,
                        &t,
                        base,
                        &hidden,
                        target,
                        rng.next_u64(),
                        stats,
                    )?;
                }
            }
        }
        println!(
            "{}",
            json!({"seed":seed,"train_examples":train.len(),"train_reader_hops":train.len()*3,"train_ms":train_ms,"decode_ms_per_group":decode_ms,"images_per_group":ids.len()})
        );
        for (name, stats) in GROUPS.iter().zip(totals) {
            for (mode, s) in NAMES.iter().zip(stats) {
                println!(
                    "{}",
                    json!({"seed":seed,"group":name,"mode":mode,"stats":s})
                );
            }
        }
    }
    Ok(())
}
