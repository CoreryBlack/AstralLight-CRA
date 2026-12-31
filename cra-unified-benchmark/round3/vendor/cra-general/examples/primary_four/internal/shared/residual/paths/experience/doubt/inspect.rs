//! Additional diagnostics after the ranking and decision results have been frozen.
use super::*;
use environment::Truth;
use trial::Trial;

pub(super) fn inspect(root: &Path) -> Fallible<()> {
    let mut report = json!({});
    let (
        mut same,
        mut identical,
        mut total,
        mut flipped,
        mut resolved,
        mut rival_at_some_point,
        mut true_support,
    ) = (0, 0, 0, 0, 0, 0, 0);
    for seed in ["11", "23", "37"] {
        let base = root.join("repeat").join(seed);
        let bank: Vec<Prior> = policy::read(&root.join("history").join(seed).join("bank.json"))?;
        let keys = lines::<Truth>(&base.join("truth.jsonl"))?;
        let mut routes = [0; 4];
        for (i, line) in BufReader::new(fs::File::open(base.join("trials.jsonl"))?)
            .lines()
            .enumerate()
        {
            let line = line?;
            let t: Trial = serde_json::from_str(&line)?;
            let k = &keys[i].key;
            if hash(line.as_bytes()) != k.digest {
                return Err("trial digest mismatch".into());
            }
            let active = &t.arms[1];
            for p in &active.proposals {
                routes[p.rule.unwrap()] += 1;
            }
            same += usize::from(
                active
                    .proposals
                    .iter()
                    .map(|p| p.id)
                    .eq(t.arms[5].proposals.iter().map(|p| p.id)),
            );
            identical +=
                usize::from(serde_json::to_vec(&active)? == serde_json::to_vec(&t.arms[5])?);
            total += 1;
            if k.condition != "weak"
                || t.leaders[0].is_none()
                || t.leaders.iter().any(|x| *x != t.leaders[0])
            {
                continue;
            }
            let current = t.leaders[0].unwrap();
            let end = &active.levels[4];
            let backed = (0..4).any(|j| {
                active.proposals[j].test.unwrap().axes == [current, k.row]
                    && active.evidence[j] > 0.
            });
            let found = end.rank[0] == k.row;
            let start_correct = active.levels[0].rank[0] == k.row;
            if current != k.row {
                flipped += usize::from(start_correct && !found);
                resolved += usize::from(!start_correct && found);
                rival_at_some_point += usize::from(
                    active
                        .proposals
                        .iter()
                        .any(|p| p.test.unwrap().axes == [current, k.row]),
                );
                true_support += usize::from(backed);
            }
            let which = if current != k.row
                && backed
                && found
                && end.accept
                && !start_correct
                && t.arms[0].levels[4].old != Some(k.row)
            {
                "recovered"
            } else if current == k.row && !found {
                "lost_correct"
            } else if current != k.row && !found && t.arms[0].levels[4].rank[0] == k.row {
                "missed"
            } else {
                continue;
            };
            if !report[which].is_null() {
                continue;
            }
            let steps=active.proposals.iter().enumerate().map(|(j,p)|{
                let o=t.outcomes.iter().find(|o|o.id==p.id).unwrap();
                let v=p.test.unwrap();
                json!({"input":bank[p.id].key,"rule":p.rule,"observed":o.emitted,"correct":o.feedback,
                    "slot":v.slot,"claims":v.axes,"rival_minus_incumbent":active.evidence[j],
                    "updated_old":active.levels[j+1].old,"updated_new":active.levels[j+1].rank[0]})
            }).collect::<Vec<_>>();
            report[which] = json!({"seed":seed,"line":i+1,"injected":k.row,"old_leaders":t.leaders,
                "initial_new":active.levels[0].rank[0],"confirmed":end.accept,"steps":steps,
                "initial_questions":t.outcomes[..4].iter().map(|o|bank[o.id].key).collect::<Vec<_>>()});
        }
        report["routes"][seed] = json!(routes);
    }
    report["mask_check"] = json!({"windows":total,"same_order":same,"identical_arm":identical});
    report["persistent_wrong"] = json!({"new_correct_lost":flipped,"both_wrong_recovered":resolved,
        "original_vs_true":rival_at_some_point,"original_vs_true_and_supported":true_support});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
