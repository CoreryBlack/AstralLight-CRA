#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufWriter, Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn binding(split: &str, seed: u64, i: i64) -> Vec<Value> {
    let (p, q) = (2 + i % 7, 4 + (i * 3) % 9);
    let (a, b) = (
        193 + 23 * i + (seed % 47) as i64,
        528 + 19 * i + (seed % 59) as i64,
    );
    let cluster = format!("hv2-struct-extra-{split}-{seed}-binding-{i:02}");
    [("base", a, b, "amber", "cobalt", "spare", false),
     ("sensitivity", b, a, "amber", "cobalt", "spare", false),
     ("invariance", a, b, "linen", "maple", "other", true)]
        .into_iter().map(|(variant, left_seed, right_seed, x, y, irrelevant, rewrite)| {
            let spare = 31 + i + i64::from(rewrite);
            let mut text = String::new();
            let mut declarations = Vec::new();
            let order = if rewrite { [(y, right_seed, "right"), (irrelevant, spare, "unused"), (x, left_seed, "left")] }
                        else { [(x, left_seed, "left"), (irrelevant, spare, "unused"), (y, right_seed, "right")] };
            for (name, value, id) in order {
                text.push_str("Declare ");
                let start = text.len();
                text.push_str(name);
                declarations.push(json!({"text":name,"start_byte":start,"end_byte":text.len(),"binding_id":id,"scope":"ledger"}));
                text.push_str(&format!(" at {value}. "));
            }
            text.push_str(&format!("Both roles share this single constraint: their sum stays fixed when {p} is transferred from the first query role to the second. A catalog unrelated to the roles sits between declarations and query. "));
            text.push_str(if rewrite { "Compute from the role names " } else { "Evaluate in role order " });
            let left_start = text.len();
            text.push_str(x);
            let left_end = text.len();
            text.push_str(" then ");
            let right_start = text.len();
            text.push_str(y);
            let right_end = text.len();
            text.push_str(if rewrite { ". After transfer, take the first value and subtract the second value counted " }
                else { ". After transfer, subtract from the first value " });
            if rewrite { text.push_str(&format!("{q} times. What is the result?")); }
            else { text.push_str(&format!("{q} times the second value. What is the result?")); }
            let left = left_seed - p;
            let right = right_seed + p;
            let answer = left - q * right;
            json!({"id":format!("{cluster}-{variant}"),"split":split,"group":"binding","stratum":"permuted-shared-constraint-and-rename",
                "cluster":cluster,"variant":variant,"prompt":text,"answer_kind":"scalar","answer":answer.to_string(),
                "steps":{"left_after_transfer":left.to_string(),"right_after_transfer":right.to_string(),"shared_total":(left+right).to_string()},
                "structure":{"canonical_instance":["transfer_ordered_roles",left_seed,right_seed,p,q], "family":"transfer_ordered_roles", "ops":["conserved_transfer","ordered_weighted_difference"],"depth":3,"width":2},
                "annotations":{"declarations":declarations,"references":[
                    {"text":x,"start_byte":left_start,"end_byte":left_end,"binding_id":"left","scope":"ledger","visible_at_byte":left_end},
                    {"text":y,"start_byte":right_start,"end_byte":right_end,"binding_id":"right","scope":"ledger","visible_at_byte":right_end}
                ]}})
    }).collect()
}

fn width(split: &str, seed: u64, i: i64) -> Value {
    let a = 21 + 2 * i + (seed % 13) as i64;
    let (b, c, d, e) = (14 + i, 8 + (i * 3) % 11, 10 + (i * 5) % 13, 31 + i);
    let b1 = 2 * a + b;
    let b2 = a - c;
    let b3 = 3 * b2 + d;
    let answer = if (b1 + b2 + b3) % 2 == 0 {
        b1 + b2 + b3
    } else {
        b1 + b3
    };
    let id = format!("hv2-struct-extra-{split}-{seed}-dag-{i:02}");
    let prompt = format!(
        "Let the shared register S be {a}. Compute P by doubling S and adding {b}. Compute Q by subtracting {c} from S. Compute R by tripling Q and adding {d}. An unused branch adds {e} to Q. At the merge, if P + Q + R is even, output that sum; otherwise output P + R. What is the output?"
    );
    json!({"id":id,"split":split,"group":"width","stratum":"unbalanced-shared-constrained-dag","cluster":id,"prompt":prompt,
        "answer_kind":"scalar","answer":answer.to_string(),"steps":{"P":b1.to_string(),"Q":b2.to_string(),"R":b3.to_string(),"merge_sum":(b1+b2+b3).to_string()},"annotations":{},
        "structure":{"canonical_instance":["constrained_dag",a,b,c,d],"family":"constrained_dag","ops":["scale_shift","subtract","parity_merge"],
          "topology":{"shape":"unbalanced_shared_dag","max_fan_in":3,"dependency_depth":3,"relation_count":5,
            "nodes":[["S",[]],["P",["S"]],["Q",["S"]],["R",["Q"]],["unused",["Q"]],["target",["P","Q","R"]]],
            "target":"target","irrelevant_node":"unused","example_legal_orders":[["S","P","Q","R","unused","target"],["S","Q","unused","R","P","target"]]},"irrelevant_operand":e}})
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [split, seed, out] = args.as_slice() else {
        return Err("usage: hv2-structural-extra dev-ood|research SEED NEW-OUTPUT.jsonl".into());
    };
    if !matches!(split.as_str(), "dev-ood" | "research") {
        return Err("invalid evaluation split".into());
    }
    let seed = seed.parse()?;
    let mut output = BufWriter::new(File::create_new(out)?);
    for i in 0..24 {
        for row in binding(split, seed, i)
            .into_iter()
            .chain([width(split, seed, i)])
        {
            serde_json::to_writer(&mut output, &row)?;
            output.write_all(b"\n")?;
        }
    }
    output.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reordered_and_renamed_role_is_invariant_but_binding_permutation_is_not() {
        let rows = binding("research", 1041, 3);
        assert_eq!(
            rows[0]["structure"]["canonical_instance"],
            rows[2]["structure"]["canonical_instance"]
        );
        assert_eq!(rows[0]["answer"], rows[2]["answer"]);
        assert_ne!(rows[0]["answer"], rows[1]["answer"]);
        assert_ne!(rows[0]["prompt"], rows[2]["prompt"]);
    }
}
