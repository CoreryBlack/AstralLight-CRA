use super::{Candidate, Result, Sampler, digest, require};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};

type Point = [i64; 2];
const DESIGNS: [(i64, i64, i64); 4] = [(11, 2, 3), (13, 3, 2), (17, 2, 4), (19, 4, 2)];

#[derive(Clone, Copy)]
struct World {
    p: i64,
    a: i64,
    b: i64,
    u: i64,
    v: i64,
}

impl World {
    fn planted(p: i64, a: i64, b: i64, [x, y]: Point) -> Self {
        Self {
            p,
            a,
            b,
            u: (x + a * y).rem_euclid(p),
            v: (b * x + y).rem_euclid(p),
        }
    }

    fn key(self) -> String {
        let mut rows = [[1, self.a, self.u], [self.b, 1, self.v]].map(|[x, y, r]| {
            let unit = inverse(x, self.p);
            [
                1,
                (unit * y).rem_euclid(self.p),
                (unit * r).rem_euclid(self.p),
            ]
        });
        rows.sort_unstable();
        format!("v1/mod-affine-pair/{}/{rows:?}", self.p)
    }

    fn intro(self) -> String {
        format!(
            "X and Y are integers from 0 to {} inclusive. Each reading is a nonnegative remainder modulo {}.",
            self.p - 1,
            self.p
        )
    }

    fn anchor(self) -> String {
        format!("Report A: X + {}*Y has remainder {}.", self.a, self.u)
    }

    fn replacement(self) -> String {
        format!("Report B: {}*X + Y has remainder {}.", self.b, self.v)
    }
}

// Fermat inverse on the four fixed prime fields; not used by the enumerator.
fn inverse(x: i64, p: i64) -> i64 {
    (0..p - 2).fold(1, |acc, _| (acc * x).rem_euclid(p))
}

fn solve_algebraic(w: World) -> Point {
    let x = ((w.u - w.a * w.v) * inverse(1 - w.a * w.b, w.p)).rem_euclid(w.p);
    [x, (w.v - w.b * x).rem_euclid(w.p)]
}

fn certify(w: World, expected: Point, proposed: Option<i64>) -> Result<Value> {
    require(
        (2..=19).contains(&w.p) && (0..w.p).contains(&w.u) && (0..w.p).contains(&w.v),
        "relation outside bounded domain",
    )?;
    // Direct enumeration of all domain assignments, independent of planting/elimination.
    let mut full = Vec::new();
    let mut single = [Vec::new(), Vec::new()];
    for x in 0..w.p {
        for y in 0..w.p {
            let a = (x + w.a * y - w.u) % w.p == 0;
            let b = (w.b * x + y - w.v) % w.p == 0;
            if a && b {
                full.push([x, y]);
            }
            if b {
                single[0].push([x, y]);
            }
            if a {
                single[1].push([x, y]);
            }
        }
    }
    require(full == [expected], "expected answer is not jointly unique")?;
    let mut removed = Vec::new();
    for (dropped, solutions) in ["A", "B"].into_iter().zip(single) {
        let alternative = solutions
            .iter()
            .find(|&&point| point != expected)
            .ok_or("redundant relation clue")?;
        let mut consistent = None;
        let mut refuting = None;
        if let Some(x) = proposed {
            consistent = solutions.iter().copied().find(|p| p[0] == x);
            refuting = solutions.iter().copied().find(|p| p[0] != x);
            require(
                consistent.is_some() && refuting.is_some(),
                "a single clue can decide the partial proposal",
            )?;
        }
        removed.push(json!({"removed":dropped,"solution_count":solutions.len(),"alternative":alternative,"proposal_consistent":consistent,"proposal_refuting":refuting}));
    }
    Ok(
        json!({"domain_assignments": w.p*w.p,"full_solution_count":full.len(),"each_clue_removal":removed}),
    )
}

fn variant_prompt(w: World, x: i64) -> String {
    format!(
        "{} {} A colleague proposed X = {x} and left Y unspecified. An earlier report B was withdrawn. The current {} Is the proposed X correct? Answer Keep or Revise, followed by X and Y, separated by commas.",
        w.intro(),
        w.anchor(),
        w.replacement()
    )
}

fn control(
    sets: &mut BTreeMap<&'static str, BTreeMap<String, [usize; 2]>>,
    name: &'static str,
    view: String,
    label: usize,
) {
    sets.entry(name).or_default().entry(view).or_default()[label] += 1;
}

pub fn build(rng: &mut Sampler, out: &mut Vec<Candidate>) -> Result<Value> {
    let mut used = HashSet::new();
    let mut features = BTreeMap::new();
    for (p, a, b) in DESIGNS {
        let (mut blocks, mut joints) = (0, 0);
        for _ in 0..512 {
            if blocks == 6 {
                break;
            }
            let x = rng.pick(0, p - 1);
            let y0 = rng.pick(0, p - 1);
            let y1 = rng.pick(0, p - 1);
            if y0 == y1 {
                continue;
            }
            let w0 = World::planted(p, a, b, [x, y0]);
            let w1 = World::planted(p, a, b, [x, y1]);
            let grid = [w0, World { v: w1.v, ..w0 }, World { v: w0.v, ..w1 }, w1];
            if grid.iter().any(|w| used.contains(&w.key())) {
                continue;
            }
            let block = digest(format!("public-control/{p}/{a}/{b}/{x}/{y0}/{y1}").as_bytes());
            for (row, edge) in grid.chunks_exact(2).enumerate() {
                let group = digest(format!("{block}/anchor/{row}").as_bytes());
                // Check prompt isolation, not just an equal count of structured fields.
                let changed = [edge[0].replacement(), edge[1].replacement()];
                let p0 = variant_prompt(edge[0], x);
                let p1 = variant_prompt(edge[1], x);
                let strip = |prompt: &str, clue: &str| prompt.replace(clue, "<CURRENT B>");
                require(
                    p0 != p1
                        && p0.matches(&changed[0]).count() == 1
                        && p1.matches(&changed[1]).count() == 1
                        && strip(&p0, &changed[0]) == strip(&p1, &changed[1]),
                    "not a one-clue prompt change",
                )?;
                for (col, w) in edge.iter().copied().enumerate() {
                    require(used.insert(w.key()), "duplicate relation world")?;
                    let answer = solve_algebraic(w);
                    let label = usize::from(answer[0] != x);
                    require(
                        label == usize::from(row != col),
                        "bad crossed Keep/Revise label",
                    )?;
                    let verdict = ["Keep", "Revise"][label];
                    let prompt = variant_prompt(w, x);
                    for (name, view) in [
                        (
                            "proposal_and_anchor",
                            format!("{}/{x}/{}", w.intro(), w.anchor()),
                        ),
                        (
                            "proposal_and_replacement",
                            format!("{}/{x}/{}", w.intro(), w.replacement()),
                        ),
                        ("prompt_utf8_bytes", prompt.len().to_string()),
                        (
                            "replacement_residue_is_larger_than_anchor",
                            (w.v > w.u).to_string(),
                        ),
                        ("numeric_surface_parity", ((w.u + w.v + x) % 2).to_string()),
                    ] {
                        control(&mut features, name, view, label);
                    }
                    out.push(Candidate::novel("keep-revise", "modular-affine-partial-proposal", prompt,format!("{verdict}, {}, {}",answer[0],answer[1]),&w.key())
                        .group(group.clone(), Some(block.clone()))
                        .details(json!({"role":verdict,"proposal_x":x,"modulus":p,"coefficients":[a,b],"readings":[w.u,w.v],"certificate":certify(w,answer,Some(x))?})));
                }
            }
            blocks += 1;
        }
        require(blocks == 6, "bounded crossed relation selection exhausted")?;
        for _ in 0..512 {
            if joints == 8 {
                break;
            }
            let planted = [rng.pick(0, p - 1), rng.pick(0, p - 1)];
            let w = World::planted(p, a, b, planted);
            if !used.insert(w.key()) {
                continue;
            }
            require(
                solve_algebraic(w) == planted,
                "planted relation disagrees with algebra",
            )?;
            let prompt = format!(
                "{} {} {} What are X and Y? Answer with X, Y in that order.",
                w.intro(),
                w.anchor(),
                w.replacement()
            );
            out.push(Candidate::novel("unseen-math-structures", "modular-affine-two-clue", prompt,format!("{}, {}",planted[0],planted[1]),&w.key())
                .details(json!({"modulus":p,"coefficients":[a,b],"readings":[w.u,w.v],"certificate":certify(w,planted,None)?})));
            joints += 1;
        }
        require(joints == 8, "bounded joint relation selection exhausted")?;
    }
    let mut controls = BTreeMap::new();
    for (name, view) in features {
        let n: usize = view.values().map(|v| v[0] + v[1]).sum();
        let hits: usize = view.values().map(|v| v[0].max(v[1])).sum();
        if matches!(name, "proposal_and_anchor" | "proposal_and_replacement") {
            require(
                view.values().all(|v| v[0] == v[1]),
                "one-clue label control is not balanced",
            )?;
        }
        controls.insert(
            name,
            json!({"distinct_values":view.len(),"best_lookup_hits":hits,"total":n}),
        );
    }
    Ok(
        json!({"pair_count":48,"crossed_block_count":24,"joint_only_count":32,"keep":48,"revise":48,
        "assignments_per_item_range":[121,361],"clue_removal_checks":256,
        "keep_or_revise_verdict_from_restricted_features":controls,
        "always_keep_verdict":{"hits":48,"total":96},
        "copy_proposed_X":{"correct_X":48,"total":96},
        "limit":"Partial X proposal, not a full assignment. Lookup controls are for the verdict only and the listed feature views; no claim against every shortcut or algebraic solution."}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumeration_rejects_wrong_plants_and_redundant_clues() {
        let w = World::planted(11, 2, 3, [8, 7]);
        assert!(certify(w, [8, 7], Some(8)).is_ok());
        assert!(certify(w, [8, 6], Some(8)).is_err());
        let w = World::planted(11, 2, 6, [8, 7]); // Dependent rows mod 11.
        assert!(certify(w, [8, 7], None).is_err());
    }
}
