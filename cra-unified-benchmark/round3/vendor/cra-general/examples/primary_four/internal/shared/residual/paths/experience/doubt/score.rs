//! Only this post-commit scorer joins the current trial with its hidden label.
use super::*;
use environment::Truth;
use serde_json::Value;
use std::collections::BTreeMap;
use trial::{Arm, Trial};

#[derive(Default, Clone)]
struct Counts {
    draws: usize,
    named: usize,
    correct: usize,
    hit: usize,
    first: [usize; 5],
    challenge: usize,
    rival_true: usize,
    supported_true: usize,
    overturned: usize,
    correct_switch: usize,
    paired_win: usize,
    paired_loss: usize,
    hit_win: usize,
    hit_loss: usize,
    change_question: usize,
    change_set: usize,
    supported: usize,
    disputed: usize,
    chosen_edges: usize,
    good_edges: usize,
    bad_edges: usize,
    top_pairs: Vec<f64>,
}
fn verdict(a: &Arm, i: usize, old: bool) -> (Option<usize>, bool) {
    let level = &a.levels[i];
    if old {
        (level.old, level.old_accept)
    } else {
        ((level.gap > 0.).then_some(level.rank[0]), level.accept)
    }
}
fn paired_interval(values: &[f64]) -> [f64; 2] {
    let n = values.len();
    let mut rng = SplitMix64::new(5309970);
    let mut sample = (0..2000)
        .map(|_| {
            (0..n)
                .map(|_| values[rng.next_u64() as usize % n])
                .sum::<f64>()
                / n as f64
        })
        .collect::<Vec<_>>();
    sample.sort_by(f64::total_cmp);
    [sample[50], sample[1949]]
}
impl Counts {
    fn add(&mut self, t: &Trial, truth: Option<usize>, ids: std::ops::Range<usize>, old: bool) {
        let active = &t.arms[1];
        let inc = t.leaders[2];
        let (best, accept) = verdict(active, 4, false);
        let mut paired = 0.;
        for i in ids.clone() {
            let arm = &t.arms[i];
            let (last, yes) = verdict(arm, 4, old);
            self.draws += 1;
            self.named += usize::from(yes);
            self.change_question += usize::from(active.proposals[0].id != arm.proposals[0].id);
            let set = |a: &Arm| a.proposals.iter().map(|q| q.id).collect::<BTreeSet<_>>();
            self.change_set += usize::from(set(active) != set(arm));
            if truth.is_none() {
                continue;
            }
            let right = last == truth;
            let win = best == truth;
            self.correct += usize::from(right);
            self.hit += usize::from(right && yes);
            for j in 0..5 {
                self.first[j] += usize::from(verdict(arm, j, old).0 == truth);
            }
            self.paired_win += usize::from(win && !right);
            self.paired_loss += usize::from(!win && right);
            self.hit_win += usize::from(win && accept && !(right && yes));
            self.hit_loss += usize::from(!(win && accept) && right && yes);
            paired += f64::from(win) - f64::from(right);
            let test = arm.proposals[0].test.unwrap();
            let favor = arm.evidence[0] > 0.;
            self.challenge += usize::from(favor);
            self.rival_true += usize::from(Some(test.axes[1]) == truth);
            self.supported_true += usize::from(favor && Some(test.axes[1]) == truth);
            self.overturned += usize::from(arm.levels[1].old != inc);
            self.correct_switch +=
                usize::from(arm.levels[1].old != inc && arm.levels[1].old == truth);
            for k in 0..4 {
                let [a, b] = arm.proposals[k].test.unwrap().axes;
                let backed = arm.evidence[k] > 0.;
                self.supported += usize::from(backed);
                self.disputed += usize::from(arm.levels[k].old != Some(arm.levels[k].rank[0]));
                self.chosen_edges += usize::from(Some(b) == truth);
                self.good_edges += usize::from(backed && Some(b) == truth);
                self.bad_edges += usize::from(backed && Some(a) == truth);
            }
        }
        self.top_pairs.push(paired / ids.len() as f64);
    }
    fn report(&self, damage: bool, interval: bool) -> Value {
        let n = self.draws as f64;
        let mut v = json!({"windows":self.top_pairs.len(),"n":self.draws,"named":self.named,
            "unknown":self.draws-self.named,"coverage":self.named as f64/n,
            "different_next_from_active":self.change_question,"different_set_from_active":self.change_set});
        if damage {
            v["rank"] = json!({"first":self.correct,"top1":self.correct as f64/n,"counts_after_4_to_8":self.first});
            v["decision"] = json!({"hit":self.hit,"joint":self.hit as f64/n,"wrong":self.named-self.hit,
                "right_but_withheld":self.correct-self.hit});
            v["first_probe"] = json!({"favors_rival":self.challenge,"rival_true":self.rival_true,
                "favors_true_rival":self.supported_true,"old_changed":self.overturned,"old_correct_switch":self.correct_switch});
            v["all_probes"] = json!({"n":self.draws*4,"disagree":self.disputed,
                "favors_rival":self.supported,"true_rival":self.chosen_edges,
                "favors_true_rival":self.good_edges,"against_correct":self.bad_edges});
            v["paired"] = json!({"only_active":self.paired_win,"only_other":self.paired_loss,
                "delta":(self.paired_win as f64-self.paired_loss as f64)/n,
                "hit_only_active":self.hit_win,"hit_only_other":self.hit_loss});
            if interval {
                v["paired"]["window_interval"] = json!(paired_interval(&self.top_pairs));
            }
        }
        v
    }
}
fn groups(t: &Trial, key: &Truth) -> Vec<String> {
    let k = &key.key;
    let mut names = vec![k.condition.clone(), format!("{}_{}", k.condition, k.seed)];
    let stable = t.leaders[0].is_some() && t.leaders.iter().all(|j| j == &t.leaders[0]);
    if k.condition == "weak" {
        names.push(format!("weak_wave{}", k.wave + 1));
        names.push(format!("weak_{}", k.branch));
        names.push(
            if key.active {
                "weak_active_row"
            } else {
                "weak_inactive_row"
            }
            .into(),
        );
        if k.silent {
            names.push("weak_silent".into());
        }
        if k.hard {
            names.push("weak_hard".into());
        }
    }
    if stable && matches!(k.condition.as_str(), "weak" | "faint" | "strong") {
        names.push(format!(
            "{}_persistent_{}",
            k.condition,
            if t.leaders[0] == Some(k.row) {
                "right"
            } else {
                "wrong"
            }
        ));
        if k.condition == "weak"
            && t.leaders[0] != Some(k.row)
            && t.arms[1].levels[0].rank[0] != k.row
        {
            names.push("weak_both_wrong".into());
        }
    }
    if k.condition == "growth" && k.hard {
        names.push("growth_hard".into());
    }
    if k.condition == "growth" && k.growth {
        names.push("growth_improved".into());
    }
    names
}
pub(super) fn score(root: &Path, second: bool) -> Fallible<()> {
    let mut tallies = BTreeMap::<(String, &str, bool), Counts>::new();
    let mut blocks = BTreeMap::new();
    let mut total = 0;
    for s in [11, 23, 37] {
        let dir = root
            .join(if second { "repeat" } else { "blind" })
            .join(s.to_string());
        let mut keys = lines::<Truth>(&dir.join("truth.jsonl"))?.into_iter();
        for line in BufReader::new(fs::File::open(dir.join("trials.jsonl"))?).lines() {
            let buf = line?;
            let t: Trial = serde_json::from_str(&buf)?;
            let truth = keys.next().ok_or("missing key")?;
            let k = &truth.key;
            let id = (s, k.wave, k.branch.clone(), k.row);
            let g = blocks
                .entry(id)
                .or_insert_with(|| (t.ids.clone(), t.lottery, BTreeSet::new()));
            if hash(buf.as_bytes()) != k.digest
                || k.seed != s
                || k.row >= 32
                || k.wave >= 2
                || !["located", "random"].contains(&k.branch.as_str())
                || g.0 != t.ids
                || g.1 != t.lottery
                || !g.2.insert(k.condition.clone())
                || !["weak", "faint", "strong", "growth", "still"].contains(&k.condition.as_str())
                || t.arms.len() != trial::ARMS.len()
                || t.leaders.len() != 3
            {
                return Err("mismatched block or digest".into());
            }
            let damage = matches!(k.condition.as_str(), "weak" | "faint" | "strong");
            for name in groups(&t, &truth) {
                for (method, path, old) in [
                    ("previous", 0..1, true),
                    ("view_only", 0..1, false),
                    ("active", 1..2, false),
                    ("new_questions_old_view", 1..2, true),
                    (
                        if second { "fixed_challenge" } else { "history" },
                        2..3,
                        false,
                    ),
                    (if second { "volume" } else { "shuffled" }, 3..4, false),
                    ("separation", 4..5, false),
                    (
                        if second {
                            "no_contrast_memory"
                        } else {
                            "early"
                        },
                        5..6,
                        false,
                    ),
                    ("random", 6..9, false),
                ] {
                    tallies
                        .entry((name.clone(), method, damage))
                        .or_default()
                        .add(&t, damage.then_some(k.row), path, old);
                }
            }
            total += 1;
        }
        if keys.next().is_some() {
            return Err("trailing key".into());
        }
    }
    if blocks.len() != 384 || blocks.values().any(|b| b.2.len() != 5) {
        return Err("incomplete matched design".into());
    }
    let mut out = json!({"total":total,"blocks":blocks.len()});
    for ((g, name, fault), counts) in tallies {
        out["groups"][&g][name] = counts.report(fault, g == "weak" || g == "weak_persistent_wrong");
    }
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
