//! Transfer a *component* of a proven definition, not its source-world answers.
use crate::{Archive, Executor, Level, Rule, Strategy, World, protocol::summary};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

impl Archive {
    /// Extract two-instruction level programs from an already verified namespace.
    /// Coordinate indices and answers on individual states stay behind.
    pub fn level_programs(&self, source: u8) -> Result<Vec<[u8; 2]>> {
        self.bindings(source)?;
        let chapter = &self.chapters[source as usize];
        let mut programs = Vec::new();
        for sym in 3..=4 {
            let mut word = vec![];
            if chapter.expand(sym, &mut word).is_none() || word.len() != 2 {
                continue;
            }
            let primitive = |p: u8| -> Option<u8> {
                let Rule::Primitive(t) = chapter.0[p as usize]? else {
                    return None;
                };
                Level::ALLOWED
                    .iter()
                    .position(|&l| l == t.level)
                    .map(|i| i as u8)
            };
            if let (Some(left), Some(right)) = (primitive(word[0]), primitive(word[1])) {
                let pair = [left, right];
                if !programs.contains(&pair) {
                    programs.push(pair);
                }
            }
        }
        Ok(programs)
    }

    /// Every imported proposal must receive independent destination certification.
    pub fn transfer(&mut self, world: &World, budget: u8) -> Result<crate::Journal> {
        let library = self.level_programs(1 - world.id())?;
        self.inspect_using(world, Strategy::Disagreement, budget, &library)
    }
}

/// Separate, public positive control. Never merge its totals with the random
/// A/B report. Both adaptive inquiries and identical-record ablations are shown.
pub fn transfer_fixture() -> Result<Value> {
    let [a, b] = World::transfer_pair()?;
    let mut source = Archive::default();
    let old = source.inspect(&a, Strategy::Disagreement, 16)?;
    let source = Archive::decode(&source.encode()?)?;
    let imported = source.level_programs(0)?;
    let &[first, second] = imported.first().context("no source abstraction")?;
    ensure!(imported.len() == 1 && first != second, "ambiguous fixture");
    let reader = Executor::frozen()?;
    let all: Vec<_> = (0..7).flat_map(|i| (0..7).map(move |j| [i, j])).collect();
    let mut learner = source.clone();
    let replay = learner.transfer(&b, 16)?.transcript();
    let exhaustive_replay = source
        .clone()
        .inspect_using(&b, Strategy::Disagreement, 16, &all)?
        .transcript();
    let mut arms = serde_json::Map::new();
    let mut recovery = serde_json::Map::new();
    for label in ["absent", "available", "reversed"] {
        let mut next = if label == "absent" {
            Archive::default()
        } else {
            source.clone()
        };
        let journal = if label == "reversed" {
            next.session(&b, Strategy::Disagreement, 16, &[[second, first]], true)?
        } else {
            next.reconstruct(&b, 16)?
        };
        let stored = Archive::decode(&next.encode()?)?;
        let scores = b.score(&stored, &reader)?;
        recovery.insert(
            label.into(),
            json!({"journal":summary(&journal)?,"exam":scores.groups["all"],
            "panel_sha256":scores.panel_sha256}),
        );
    }
    for (label, library) in [
        ("none", vec![]),
        ("reuse", imported),
        ("reversed", vec![[second, first]]),
        ("enumerate", all),
    ] {
        let mut candidate = source.clone();
        let log = candidate.inspect_using(&b, Strategy::Disagreement, 16, &library)?;
        let restored = Archive::decode(&candidate.encode()?)?;
        ensure!(
            restored.bindings(0)? == source.bindings(0)?,
            "source mutated"
        );
        let report = b.score(&restored, &reader)?;
        let matched = b.replay_context(&replay, &library)?;
        let matched_all = b.replay_context(&exhaustive_replay, &library)?;
        arms.insert(
            label.into(),
            json!({
                "extra_programs":library.len(),"adaptive":summary(&log)?,
                "exam":report.groups["all"],"panel_sha256":report.panel_sha256,
            "same_transcript_without_verifier":matched,
            "exhaustive_transcript_without_verifier":matched_all
            }),
        );
    }
    Ok(
        json!({"schema":"cra-reuse-positive-control-v1","optimizer_steps":0,
        "source":summary(&old)?,"arms":arms,"reconstruction":recovery}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compare_reuse_against_reverse_and_exhaustive_search() -> Result<()> {
        let v = transfer_fixture()?;
        let arms = &v["arms"];
        let dynamic = &v["reconstruction"];
        for label in ["absent", "available", "reversed"] {
            let case = &dynamic[label];
            assert_eq!(case["exam"]["correct"], 320);
            assert_eq!(case["panel_sha256"], arms["reuse"]["panel_sha256"]);
            assert_eq!(case["journal"]["proof_calls"], 5);
            assert_eq!(case["journal"]["prior_audits"], 0);
        }
        let old = &dynamic["available"]["journal"]["events"]["expansions"];
        assert_eq!(old.as_array().unwrap().len(), 1);
        assert_eq!(old[0]["origin"], "verified_source");
        let wrong = &dynamic["reversed"]["journal"]["events"]["expansions"];
        assert_eq!(wrong[0]["surviving"], 0);
        assert_eq!(wrong[1]["origin"], "all_pairs");
        let same = "same_transcript_without_verifier";
        for name in ["none", "reuse", "reversed", "enumerate"] {
            assert_eq!(
                arms[name]["exhaustive_transcript_without_verifier"]["transcript_sha256"],
                arms["enumerate"]["adaptive"]["transcript_sha256"]
            );
            assert_eq!(arms[name]["panel_sha256"], arms["reuse"]["panel_sha256"]);
            assert_eq!(
                arms[name][same]["transcript_sha256"],
                arms["reuse"]["adaptive"]["transcript_sha256"]
            );
        }
        for name in ["none", "reversed"] {
            assert!(arms[name]["exam"]["correct"].as_u64().unwrap() < 320);
        }
        for name in ["reuse", "enumerate"] {
            assert_eq!(arms[name]["exam"]["correct"], 320);
        }
        assert!(
            arms["reuse"]["adaptive"]["rule_evaluations"]
                .as_u64()
                .unwrap()
                < arms["enumerate"]["adaptive"]["rule_evaluations"]
                    .as_u64()
                    .unwrap()
        );
        Ok(())
    }
}
