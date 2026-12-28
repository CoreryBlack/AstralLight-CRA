//! Bounded hypothesis elimination. Only infer rules from permitted observations.
//! Certification is a one-bit acceptance gate, never a way to search the answer table.
use crate::{
    Archive, World,
    baselines::Exposure,
    judge::Dialogue,
    language::{Chapter, Level, ORDERS, Rule, Transform, candidates},
};
use anyhow::{Result, ensure};
use cra_general::rng::SplitMix64;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub enum Strategy {
    Disagreement,
    Random(u64),
}
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub enum Status {
    Verified,
    Reconfirmed,
    MissingParents,
    Ambiguous,
    Contradicted,
    Rejected,
}
#[derive(Debug, Serialize)]
pub struct Probe {
    pub question: Exposure,
    pub before: usize,
    pub after: usize,
    pub initial_guess: u8,
}
#[derive(Debug, Serialize)]
pub struct Decision {
    pub symbol: u8,
    pub distinct_functions: usize,
    pub after_example: usize,
    pub retained: usize,
    pub outcome: Status,
    pub revoked: Vec<u8>,
    pub rule: Option<Rule>,
}
#[derive(Debug, Serialize)]
pub struct Journal {
    pub strategy: Strategy,
    pub budget: u8,
    pub examples: [Exposure; 5],
    pub probes: Vec<Probe>,
    pub decisions: Vec<Decision>,
    pub rule_evaluations: usize,
    pub partitions: usize,
    pub proof_calls: usize,
    pub prior_audits: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub expansions: Vec<Expansion>,
}
#[derive(Debug, Serialize)]
pub struct Expansion {
    pub symbol: u8,
    pub origin: &'static str,
    pub programs: usize,
    pub observations_reused: usize,
    pub surviving: usize,
}

impl Journal {
    pub fn transcript(&self) -> Vec<Exposure> {
        self.examples
            .into_iter()
            .chain(self.probes.iter().map(|p| p.question))
            .collect()
    }
}

struct Candidate {
    rule: Rule,
    outputs: [u8; 64],
}
fn hypotheses(
    chapter: &Chapter,
    op: u8,
    evaluations: &mut usize,
    library: &[[u8; 2]],
) -> Vec<Candidate> {
    let mut choices = Vec::new();
    let mut grammar = candidates(op);
    if op < 3 {
        for &pair in library {
            grammar.extend(ORDERS.map(|sources| {
                Rule::Primitive(Transform {
                    sources,
                    level: Level::Pair(pair),
                })
            }));
        }
    }
    for rule in grammar {
        let mut outputs = [0; 64];
        for (x, y) in outputs.iter_mut().enumerate() {
            *y = chapter.predict(rule, x as u8).expect("parents checked");
        }
        *evaluations += 64;
        // Algebraically equivalent expressions are one concept. Retain one witness.
        if !choices.iter().any(|c: &Candidate| c.outputs == outputs) {
            choices.push(Candidate { rule, outputs });
        }
    }
    choices
}

/// Context-only control with the identical inductive bias and observations.
/// Only a prediction closure escapes. It cannot be passed to Archive::save.
pub(crate) fn without_proof(
    rows: &[Exposure],
    evaluations: &mut usize,
    library: &[[u8; 2]],
) -> impl Fn(u8, &[u8]) -> Option<u8> + use<> {
    let mut guessed = Chapter::default();
    for op in 0..5u8 {
        if op >= 3 && guessed.0[..op as usize].iter().any(Option::is_none) {
            break;
        }
        let mut options = hypotheses(&guessed, op, evaluations, library);
        for row in rows.iter().filter(|r| r.op == op) {
            options.retain(|h| h.outputs[row.input as usize] == row.output);
        }
        if let [one] = &options[..] {
            guessed.0[op as usize] = Some(one.rule);
        }
    }
    move |x, path| {
        path.iter().try_fold(x, |state, &op| {
            guessed.predict(guessed.0[op as usize]?, state)
        })
    }
}

fn select(
    choices: &[Candidate],
    asked: &[bool; 64],
    rng: &mut Option<SplitMix64>,
    journal: &mut Journal,
) -> Option<u8> {
    let eligible: Vec<u8> = (0..64u8)
        .filter(|&x| x % 4 != 3 && !asked[x as usize])
        .collect();
    if eligible.is_empty() {
        return None;
    }
    if let Some(random) = rng {
        return Some(eligible[random.next_u64() as usize % eligible.len()]);
    }
    // Uniform prior over semantically distinct functions. Minimize expected
    // surviving version-space size (sum of squared bucket sizes divided by N).
    let mut best = choices.len() * choices.len();
    let mut arg = None;
    for x in eligible {
        let mut bins = [0usize; 64];
        for c in choices {
            bins[c.outputs[x as usize] as usize] += 1;
        }
        journal.partitions += choices.len();
        let remaining = bins.iter().map(|v| v * v).sum();
        if remaining < best {
            best = remaining;
            arg = Some(x);
        }
    }
    arg
}

impl Archive {
    /// No training. Updates a copy and commits only after the complete dialogue
    /// validates. Contradicted or unresolved rules and their descendants retire.
    pub fn inspect(&mut self, world: &World, strategy: Strategy, budget: u8) -> Result<Journal> {
        self.inspect_using(world, strategy, budget, &[])
    }
    pub(crate) fn inspect_using(
        &mut self,
        world: &World,
        strategy: Strategy,
        budget: u8,
        library: &[[u8; 2]],
    ) -> Result<Journal> {
        self.session(world, strategy, budget, library, false)
    }
    /// Start with the base grammar. An observed contradiction can trigger
    /// reuse and then synthesis, without a second pass through the teacher.
    pub fn reconstruct(&mut self, world: &World, budget: u8) -> Result<Journal> {
        let library = self.level_programs(1 - world.id())?;
        self.session(world, Strategy::Disagreement, budget, &library, true)
    }
    pub(crate) fn session(
        &mut self,
        world: &World,
        strategy: Strategy,
        budget: u8,
        library: &[[u8; 2]],
        adaptive: bool,
    ) -> Result<Journal> {
        ensure!(
            library.len() <= 49 && library.iter().flatten().all(|&n| n < 7),
            "invalid library"
        );
        ensure!(budget <= 16, "question budget exceeds protocol");
        let mut next = self.chapters[world.id() as usize].clone();
        let log = investigate(
            &mut next,
            &mut world.dialogue(budget),
            strategy,
            budget,
            library,
            adaptive,
        )?;
        next.validate()?;
        self.chapters[world.id() as usize] = next;
        Ok(log)
    }
}

fn investigate(
    book: &mut Chapter,
    teacher: &mut impl Dialogue,
    strategy: Strategy,
    budget: u8,
    library: &[[u8; 2]],
    adaptive: bool,
) -> Result<Journal> {
    let examples = teacher.examples();
    let mut log = Journal {
        strategy,
        budget,
        examples,
        probes: vec![],
        decisions: vec![],
        rule_evaluations: 0,
        partitions: 0,
        proof_calls: 0,
        prior_audits: 0,
        expansions: vec![],
    };
    let mut random = match strategy {
        Strategy::Disagreement => None,
        Strategy::Random(seed) => Some(SplitMix64::new(seed)),
    };
    for (index, initial) in examples.into_iter().enumerate() {
        let op = index as u8;
        ensure!(
            initial.op == op
                && initial.world == examples[0].world
                && initial.input < 64
                && initial.input % 4 != 3
                && initial.output < 64,
            "unexpected textbook"
        );
        // Only a previously persisted definition is eligible for this check.
        // An audit is recorded separately from a proof of a newly inferred rule.
        if let Some(previous) = book.0[index] {
            let old = std::array::from_fn(|i| {
                book.predict(previous, i as u8).expect("validated parents")
            });
            log.rule_evaluations += 64;
            if old[initial.input as usize] == initial.output {
                log.prior_audits += 1;
                if teacher.audit(op, &old)? {
                    log.decisions.push(Decision {
                        symbol: op,
                        distinct_functions: 1,
                        after_example: 1,
                        retained: 1,
                        outcome: Status::Reconfirmed,
                        revoked: vec![],
                        rule: Some(previous),
                    });
                    continue;
                }
            }
        }
        let ready = op < 3 || book.0[..index].iter().all(Option::is_some);
        let mut options = if ready {
            hypotheses(
                book,
                op,
                &mut log.rule_evaluations,
                if adaptive { &[] } else { library },
            )
        } else {
            vec![]
        };
        let distinct_functions = options.len();
        options.retain(|s| s.outputs[initial.input as usize] == initial.output);
        let after_example = options.len();
        let mut asked = [false; 64];
        asked[initial.input as usize] = true;
        let mut observations = vec![initial];
        let mut tried_old = library.is_empty();
        let mut tried_all = false;
        loop {
            if adaptive && op < 3 && options.is_empty() && !tried_all {
                let all;
                let (programs, origin) = if !tried_old {
                    tried_old = true;
                    (library, "verified_source")
                } else {
                    tried_all = true;
                    all = (0..7)
                        .flat_map(|i| (0..7).map(move |j| [i, j]))
                        .collect::<Vec<_>>();
                    (all.as_slice(), "all_pairs")
                };
                options = hypotheses(book, op, &mut log.rule_evaluations, programs);
                options.retain(|s| {
                    observations
                        .iter()
                        .all(|r| s.outputs[r.input as usize] == r.output)
                });
                log.expansions.push(Expansion {
                    symbol: op,
                    origin,
                    programs: programs.len(),
                    observations_reused: observations.len(),
                    surviving: options.len(),
                });
                continue;
            }
            if options.len() <= 1 || log.probes.len() >= budget as usize {
                break;
            }
            let Some(x) = select(&options, &asked, &mut random, &mut log) else {
                break;
            };
            let initial_guess = options[0].outputs[x as usize];
            let before = options.len();
            let row = teacher.ask(op, x)?;
            ensure!(
                (row.world, row.op, row.input) == (initial.world, op, x) && row.output < 64,
                "misbound reply"
            );
            asked[x as usize] = true;
            observations.push(row);
            options.retain(|s| s.outputs[x as usize] == row.output);
            log.probes.push(Probe {
                question: row,
                before,
                after: options.len(),
                initial_guess,
            });
        }
        let outcome = match &options[..] {
            [] if !ready => Status::MissingParents,
            [] => Status::Contradicted,
            [candidate] => {
                log.proof_calls += 1;
                if teacher.check(op, &candidate.outputs)? {
                    Status::Verified
                } else {
                    Status::Rejected
                }
            }
            _ => Status::Ambiguous,
        };
        let rule = (outcome == Status::Verified).then(|| options[0].rule);
        let revoked = if book.0[index] != rule {
            book.revoke(op)
        } else {
            vec![]
        };
        book.0[index] = rule;
        log.decisions.push(Decision {
            symbol: op,
            distinct_functions,
            after_example,
            retained: options.len(),
            outcome,
            revoked,
            rule,
        });
    }
    let width = if adaptive {
        42 + (42 + 6 * library.len()) + (42 + 6 * 49)
    } else {
        42 + 6 * library.len()
    };
    ensure!(
        log.proof_calls <= 5
            && log.prior_audits <= 5
            && log.rule_evaluations <= 64 * (3 * width + 2 * 6 + 5)
            && log.partitions <= 48 * width * (budget as usize + 5)
            && log.probes.len() <= budget as usize,
        "unaccounted acquisition cost"
    );
    Ok(log)
}
