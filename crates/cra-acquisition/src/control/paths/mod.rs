//! V7. Separate observations of values and interventions on occurrences.
//! No precedence tables, rule enumeration or V6 planner in the learner.
use super::*;
mod graph;
mod lab;
use graph::ContextKey;
pub use graph::{Controller, Graph, Run};
pub use lab::{Lab, fixture};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Clamp {
    pub position: usize,
    pub value: i64,
}
pub trait Environment {
    fn observe(&mut self, q: &str, force: Option<Clamp>) -> Result<Number>;
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub question: String,
    pub force: Option<Clamp>,
    pub observed: String,
    pub predictions: [String; 2],
    pub alternatives: [Vec<usize>; 2],
}
#[derive(Debug, Serialize)]
pub struct Lesson {
    pub evidence: Vec<Evidence>,
    pub local_cases: usize,
    pub continue_after_win: Vec<String>,
    pub unresolved: usize,
    pub interventions: usize,
    pub answer_collisions: usize,
    #[serde(skip)]
    controller: Controller,
}
impl Lesson {
    pub fn controller(&self) -> Result<&Controller> {
        ensure!(self.unresolved == 0, "insufficient dependency evidence");
        Ok(&self.controller)
    }
}
struct Search<'a, T> {
    source: &'a mut T,
    remaining: usize,
    allow_clamp: bool,
    evidence: Vec<Evidence>,
}
fn predictions(e: &Expression, g: &[Graph; 2], c: Option<Clamp>) -> Result<[Number; 2]> {
    Ok([
        g[0].clone().run(e, c)?.answer,
        g[1].clone().run(e, c)?.answer,
    ])
}
impl<T: Environment> Search<'_, T> {
    fn ask(
        &mut self,
        q: &str,
        g: &[Graph; 2],
        force: Option<Clamp>,
        p: [Number; 2],
    ) -> Result<bool> {
        ensure!(self.remaining > 0, "query budget exhausted");
        self.remaining -= 1;
        let actual = self.source.observe(q, force)?;
        ensure!(
            p.contains(&actual),
            "dependency prediction contradicted on {q}"
        );
        self.evidence.push(Evidence {
            question: q.into(),
            force,
            observed: actual.to_string(),
            predictions: p.map(|v| v.to_string()),
            alternatives: g
                .each_ref()
                .map(|graph| graph.edges.values().flatten().copied().collect()),
        });
        Ok(actual == p[0])
    }
    // Try changing literals first. Only ask for a clamp when all ordinary
    // answers coincide. Never infer a path from a coincident answer.
    fn distinguish(&mut self, variants: &[String], g: [Graph; 2]) -> Result<Option<bool>> {
        let mut witness = None;
        for q in variants {
            let e = Expression::parse(q)?;
            let Ok(p) = predictions(&e, &g, None) else {
                continue;
            };
            if p[0] != p[1] {
                let selected = self.ask(q, &g, None, p)?;
                for check in variants.iter().filter(|v| *v != q) {
                    if let Ok(other) = predictions(&Expression::parse(check)?, &g, None)
                        && other[0] != other[1]
                    {
                        ensure!(
                            self.ask(check, &g, None, other)? == selected,
                            "inconsistent transfer"
                        );
                        return Ok(Some(selected));
                    }
                }
                return Ok(None);
            }
            if witness.is_none() {
                witness = Some((q, e, p))
            }
        }
        let Some((q, e, p)) = witness else {
            return Ok(None);
        };
        self.ask(q, &g, None, p)?;
        if !self.allow_clamp {
            return Ok(None);
        }
        let n = e.values.len();
        for position in 1..n {
            if g[0].edges[&(position + n)] == g[1].edges[&(position + n)] {
                continue;
            }
            for v in &e.values {
                let c = Some(Clamp {
                    position,
                    value: v.to_string().parse()?,
                });
                if let Ok(p) = predictions(&e, &g, c)
                    && p[0] != p[1]
                {
                    let selected = self.ask(q, &g, c, p)?;
                    // Withhold a different operator occurrence for falsification.
                    for j in (1..n).filter(|j| *j != position) {
                        for value in &e.values {
                            let other = Some(Clamp {
                                position: j,
                                value: value.to_string().parse()?,
                            });
                            if let Ok(test) = predictions(&e, &g, other)
                                && test[0] != test[1]
                            {
                                ensure!(
                                    self.ask(q, &g, other, test)? == selected,
                                    "contradictory intervention"
                                );
                                return Ok(Some(selected));
                            }
                        }
                    }
                    return Ok(None);
                }
            }
        }
        Ok(None)
    }
}

// Compose small expressions from observed symbols and literal rotations.
// Wrapping one neighboring fragment varies its relative nesting.
fn variants(ops: &[char], depth: i8, literals: &[String]) -> Vec<String> {
    (0..literals.len())
        .map(|offset| {
            let num = |i: usize| literals[(offset + i) % literals.len()].as_str();
            let mut q = num(0).to_owned();
            if depth > 0 {
                q.insert(0, '(')
            }
            for (i, op) in ops.iter().enumerate() {
                q.push(*op);
                if i == 0 && depth < 0 {
                    q.push('(')
                }
                q.push_str(num(i + 1));
                if i == 0 && depth > 0 {
                    q.push(')')
                }
            }
            if depth < 0 {
                q.push(')')
            }
            q
        })
        .collect()
}
pub fn discover(
    source: &mut impl Environment,
    seed: &str,
    budget: usize,
    allow_clamp: bool,
) -> Result<Lesson> {
    let e = Expression::parse(seed)?;
    let symbols = e
        .ops
        .iter()
        .map(|i| OPS[*i])
        .collect::<std::collections::BTreeSet<_>>();
    let literals = e.values.iter().map(ToString::to_string).collect::<Vec<_>>();
    ensure!(
        symbols.len() >= 2 && literals.len() <= 12,
        "need 2+ operators and at most 12 inputs"
    );
    let mut search = Search {
        source,
        remaining: budget,
        allow_clamp,
        evidence: vec![],
    };
    let mut controller = Controller::default();
    let mut unresolved = 0;
    for &a in &symbols {
        for &b in &symbols {
            for d in [0, -1, 1] {
                let qs = variants(&[a, b], d, &literals);
                let x = Expression::parse(&qs[0])?;
                let g = [
                    Graph::from_order(&x, &[1, 2])?,
                    Graph::from_order(&x, &[2, 1])?,
                ];
                if let Some(left) = search.distinguish(&qs, g)? {
                    controller.decisions.insert(ContextKey::of(&x, 0, 1), left);
                } else {
                    unresolved += 1
                }
            }
        }
    }
    // Synthesize stop/continue instructions per winning symbol. On three
    // operators only the first comparison can change the eventual winner.
    // Every program thus generates one of at most two competing graphs.
    if unresolved == 0 {
        let alphabet = e.ops.iter().fold(0u8, |mask, i| mask | (1 << i));
        controller.programs = (0..16).filter(|m| m & !alphabet == 0).collect();
        let mut pending = vec![];
        for &a in &symbols {
            for &b in &symbols {
                for &c in &symbols {
                    let qs = variants(&[a, b, c], 0, &literals);
                    let x = Expression::parse(&qs[0])?;
                    let g = [controller.graph(&x, 0)?, controller.graph(&x, alphabet)?];
                    if g[0] == g[1] {
                        continue;
                    }
                    let options = controller
                        .programs
                        .iter()
                        .map(|&p| controller.graph(&x, p))
                        .collect::<Result<Vec<_>>>()?;
                    ensure!(options.iter().all(|o| g.contains(o)), "unmodeled schedule");
                    if options.iter().all(|o| o == &options[0]) {
                        continue;
                    }
                    if let Some(first) = search.distinguish(&qs, g.clone())? {
                        let target = &g[usize::from(!first)];
                        controller.programs = controller
                            .programs
                            .iter()
                            .zip(options)
                            .filter_map(|(&p, o)| (&o == target).then_some(p))
                            .collect();
                        ensure!(!controller.programs.is_empty(), "no surviving schedule");
                    } else {
                        pending.push(qs[0].clone())
                    }
                }
            }
        }
        unresolved = pending
            .iter()
            .filter(|q| controller.solve(q).is_err())
            .count();
    }
    // A longer composition can falsify the local language even when every
    // surviving program agrees. Use an independent, unfiltered challenge.
    if unresolved == 0 {
        let chain = symbols.iter().copied().cycle().take(4).collect::<Vec<_>>();
        let mut verified = false;
        for q in variants(&chain, 0, &literals) {
            let Ok(run) = controller.solve(&q) else {
                continue;
            };
            let x = Expression::parse(&q)?;
            let g = [run.graph.clone(), run.graph];
            let mut checks = vec![];
            for position in 1..=4 {
                if position + 5 == g[0].root {
                    continue;
                }
                for value in &literals {
                    let force = Some(Clamp {
                        position,
                        value: value.parse()?,
                    });
                    if let Ok(p) = predictions(&x, &g, force)
                        && p[0] != run.answer
                    {
                        checks.push((force, p));
                        break;
                    }
                }
            }
            if checks.len() < 2 {
                continue;
            }
            search.ask(&q, &g, None, [run.answer; 2])?;
            for (force, p) in checks {
                search.ask(&q, &g, force, p)?;
            }
            verified = true;
            break;
        }
        if !verified {
            unresolved += 1
        }
    }
    let evidence = search.evidence;
    Ok(Lesson {
        local_cases: controller.decisions.len(),
        continue_after_win: controller
            .programs
            .iter()
            .map(|mask| {
                OPS.iter()
                    .enumerate()
                    .filter_map(|(i, &op)| (mask & (1 << i) != 0).then_some(op))
                    .collect()
            })
            .collect(),
        unresolved,
        interventions: evidence.iter().filter(|o| o.force.is_some()).count(),
        answer_collisions: evidence
            .iter()
            .filter(|o| {
                o.force.is_none()
                    && o.alternatives[0] != o.alternatives[1]
                    && o.predictions[0] == o.predictions[1]
            })
            .count(),
        controller,
        evidence,
    })
}

pub const SEED: &str = "2+3-5*7/11";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    seed: String,
    evidence: Vec<Evidence>,
}
impl Lesson {
    pub fn save(&self, seed: &str, path: &Path) -> Result<()> {
        self.controller()?;
        let archive = Archive {
            seed: seed.into(),
            evidence: self.evidence.clone(),
        };
        archive.replay()?;
        let bytes = serde_json::to_vec(&archive)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let mut f = fs::File::create_new(path)?;
        f.write_all(&serde_json::to_vec(&("cra-paths-v7", digest, archive))?)?;
        f.sync_all()?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(fs::metadata(path)?.len() < 1 << 20, "oversized file");
        let (tag, digest, a): (String, String, Archive) = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            tag == "cra-paths-v7"
                && digest == format!("{:x}", Sha256::digest(serde_json::to_vec(&a)?)),
            "corrupt evidence"
        );
        a.replay()
    }
}
impl Archive {
    fn replay(&self) -> Result<Lesson> {
        struct Log<'a>(std::slice::Iter<'a, Evidence>);
        impl Environment for Log<'_> {
            fn observe(&mut self, q: &str, c: Option<Clamp>) -> Result<Number> {
                let o = self.0.next().context("missing probe")?;
                ensure!(o.question == q && o.force == c, "wrong probe");
                let (n, d) = o.observed.split_once('/').unwrap_or((&o.observed, "1"));
                Number::ratio(n.parse()?, d.parse()?)
            }
        }
        let lesson = discover(&mut Log(self.evidence.iter()), &self.seed, 256, true)?;
        ensure!(lesson.evidence == self.evidence, "evidence mismatch");
        lesson.controller()?;
        Ok(lesson)
    }
}

#[derive(Serialize, Debug)]
pub struct Audit {
    pub initial: usize,
    pub remaining: Vec<Rule>,
    pub evidence: Vec<Evidence>,
}
/// Read-only audit. Only ask about local paths still disputed by V6.
/// An empty query set means no new evidence, not a validation of old rules.
pub fn audit(
    memory: &Memory,
    key: &str,
    source: &mut impl Environment,
    budget: usize,
) -> Result<Audit> {
    let mut remaining = memory.rules.get(key).context("no V6 memory")?.clone();
    let initial = remaining.len();
    let mut search = Search {
        source,
        remaining: budget,
        allow_clamp: true,
        evidence: vec![],
    };
    let mut alphabet = std::collections::BTreeSet::new();
    let mut numbers = std::collections::BTreeSet::new();
    let prior = memory
        .events
        .iter()
        .rev()
        .find(|e| e.key == key && e.review.approved)
        .context("no prior evidence")?;
    for o in &prior.review.discovery {
        let e = Expression::parse(&o.question)?;
        alphabet.extend(e.ops.iter().map(|i| OPS[*i]));
        numbers.extend(e.values.iter().map(ToString::to_string));
    }
    let literals = numbers.into_iter().collect::<Vec<_>>();
    while remaining.len() > 1 {
        let mut best = None;
        let mut score = 0;
        for &a in &alphabet {
            for &b in &alphabet {
                for depth in [-1, 0, 1] {
                    let qs = variants(&[a, b], depth, &literals);
                    let e = Expression::parse(&qs[0])?;
                    let votes = remaining
                        .iter()
                        .filter(|r| r.plan(&e)[0].position == 1)
                        .count();
                    let split = votes * (remaining.len() - votes);
                    if split > score {
                        best = Some((qs, e));
                        score = split;
                    }
                }
            }
        }
        let Some((qs, e)) = best else { break };
        let g = [
            Graph::from_order(&e, &[1, 2])?,
            Graph::from_order(&e, &[2, 1])?,
        ];
        let Some(left) = search.distinguish(&qs, g)? else {
            break;
        };
        remaining.retain(|r| (r.plan(&e)[0].position == 1) == left);
    }
    Ok(Audit {
        initial,
        remaining,
        evidence: search.evidence,
    })
}

#[cfg(test)]
mod tests;

pub mod inquiry;
