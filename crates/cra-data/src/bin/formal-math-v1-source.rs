#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LEDGER: &str = "experiments/verification/corpus-source-ledger-v1/ledger.json";
const SOURCE: &str = "experiments/data-specialist/cra-math-v1/sources/open-logic-review";
const REV: &str = "2e19d0957dca5effe1e739efb13018573bbc41ce";
const LICENSE_SHA: &str = "bb5e0179a1e9bdb55634a4303784cf73c297a1dcee27b92cd546bf398075531c";
const SOURCE_SHA: &str = "ac61c5166fa97ab754993ebbf8a126c389f530944132e0b633a75e34c9e08b2e";
const LEDGER_SHA: &str = "06e12e9e32969131391a37fe3fc0571d593ab50d635fb5a68218a79f751a1df5";

fn hash(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

// Each mask is an arbitrary set of possible (A,B) truth pairs induced by models of Γ.
fn semantic_checks() -> bool {
    (0..16).all(|mask| {
        let models = || (0..4).filter(|i| (mask & (1 << i)) != 0);
        let a = |i| i & 2 != 0;
        let b = |i| i & 1 != 0;
        let entails_a = models().all(a);
        let unsat_with_not_a = !models().any(|i| !a(i));
        let entails_b_with_a = models().filter(|&i| a(i)).all(b);
        let entails_conditional = models().all(|i| !a(i) || b(i));
        entails_a == unsat_with_not_a && entails_b_with_a == entails_conditional
    })
}

fn review(root: &Path) -> Result<Value> {
    let source = root.join(SOURCE);
    let bytes = fs::read(source.join("semantic-notions.tex"))?;
    let license = fs::read(source.join("LICENSE.md"))?;
    let ledger = fs::read(root.join(LEDGER))?;
    if hash(&bytes) != SOURCE_SHA || hash(&license) != LICENSE_SHA || hash(&ledger) != LEDGER_SHA {
        return Err("pinned Open Logic review identity mismatch".into());
    }
    let ledger: Value = serde_json::from_slice(&ledger)?;
    let logic = &ledger["theorem_spans"]["open_logic"];
    if logic["revision"] != REV || !semantic_checks() {
        return Err("pinned edition or independent semantic check failed".into());
    }
    let lines: Vec<_> = std::str::from_utf8(&bytes)?.split_inclusive('\n').collect();
    let mut checked = Vec::new();
    for record in logic["records"]
        .as_array()
        .ok_or("Open Logic ledger has no rows")?
    {
        let number = record["printed_number"]
            .as_str()
            .ok_or("missing theorem number")?;
        if !matches!(number, "16.24" | "16.25" | "16.26" | "16.28" | "16.30") {
            continue;
        }
        for entry in record["spans"].as_array().ok_or("missing source spans")? {
            let low = entry["first_line"].as_u64().ok_or("missing line start")? as usize;
            let high = entry["last_line"].as_u64().ok_or("missing line end")? as usize;
            if !entry["path"]
                .as_str()
                .is_some_and(|x| x.ends_with("/semantic-notions.tex"))
                || low == 0
            {
                return Err("Open Logic span has an unexpected source".into());
            }
            let content = lines
                .get(low - 1..high)
                .ok_or("invalid source span")?
                .concat();
            let exact = hash(&content);
            // Archive review pins retain line breaks; do not normalize the English/TeX payload.
            if entry["byte_length"] != content.len() || entry["exact_sha256"] != exact {
                return Err(format!("Open Logic archive slice and publisher differ: {number}/{low}-{high}; length={}, sha256={exact}",content.len()).into());
            }
            checked.push(json!({"number":number,"role":entry["role"],"lines":[low,high],"sha256":exact,"locator":entry["publisher_locator"]}));
        }
    }
    if checked.len() != 7 {
        return Err("missing exact statement/definition/proof span".into());
    }
    Ok(
        json!({"schema":"cra-open-logic-source-review-v1","source_revision":REV,"source_sha256":SOURCE_SHA,
        "license":{"id":"CC-BY-4.0","sha256":LICENSE_SHA,"attribution":"Open Logic Project, The Open Logic Text; verbatim TeX, no adaptation","url":"https://github.com/OpenLogicProject/OpenLogic/blob/2e19d0957dca5effe1e739efb13018573bbc41ce/LICENSE.md"},
        "ledger_sha256":LEDGER_SHA,"matched_source_spans":checked,
        "semantic_crosscheck":{"masks_of_possible_truth_pairs":16,"instance_count":2,"scope":"Independent abstract check of entailment/unsatisfiability and semantic deduction for all possible sets of A,B truth pairs, including an empty model class."},
        "context_closed":false,"remaining_context":["first-order languages, sentences and structures","satisfaction of a sentence set","negation and material implication truth conditions","publisher TeX macros and full transitive dependency review"],
        "admitted":false,"used_for_training_tokenizer_or_retrieval":false,
        "limitations":["abstract statements checked, not machine checking arbitrary English proof text","historical exact-source and v2 text comparisons not full cross-source or exam equivalence clearance","no converted or Chinese payload created"]}),
    )
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [root] = args.as_slice() else {
        return Err("usage: formal-math-v1-source <CRA-root>".into());
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&review(Path::new(root))?)?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verifies_vacuous_and_nonvacuous_semantics() {
        assert!(semantic_checks());
    }
}
