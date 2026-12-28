use super::{Result, Rows, hash, jsonl};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const SEED: &str = "cra-math-v1-recurrence-controls/20261202";
const MODULUS: usize = 97;
const DEPTHS: [usize; 2] = [3, 8];
const GROUPS: usize = 64;

fn trace(x: usize, c: usize) -> Vec<usize> {
    let mut path = vec![x];
    for _ in 0..DEPTHS[1] {
        let state = *path.last().unwrap();
        path.push((state * state + c) % MODULUS);
    }
    path
}

fn lifted(mut x: usize, c: usize, mut depth: usize) -> usize {
    let mut table = std::array::from_fn::<_, MODULUS, _>(|k| (k.pow(2) + c).rem_euclid(MODULUS));
    while depth != 0 {
        if depth & 1 != 0 {
            x = table[x];
        }
        table = std::array::from_fn(|k| table[table[k]]);
        depth >>= 1;
    }
    x
}

fn split_rows(split: &str, used: &mut BTreeSet<(usize, usize)>) -> Result<Rows> {
    let mut rows = Rows::default();
    let mut groups = 0;
    for trial in 0..GROUPS * 20 {
        let digest = Sha256::digest(format!("{SEED}/{split}/{trial}"));
        // Use one canonical representative of the x and -x first-update symmetry.
        let x = 10 + usize::from(digest[0]) % 39;
        let c = 11 + usize::from(digest[1]) % 79;
        let t = trace(x, c);
        if t.iter().copied().collect::<BTreeSet<_>>().len() != t.len()
            || DEPTHS.iter().any(|&n| t[n] < 10)
            || !used.insert((x, c))
        {
            continue;
        }
        let group = hash(format!("{SEED}/{x}/{c}"));
        for depth in DEPTHS {
            for (index, &value) in t.iter().enumerate().take(depth + 1) {
                if lifted(x, c, index) != value {
                    return Err(
                        "recurrence trace and power-of-two transition composition differ".into(),
                    );
                }
            }
            let prompt = format!(
                "A state starts at s(0) = {x}. At each update, square the current state, add {c}, then take the least nonnegative remainder after division by {MODULUS}. What is s({depth})? Give one integer."
            );
            let id = hash(&prompt);
            let norm = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
            let steps: Vec<_> = t.windows(2).take(depth).enumerate().map(|(i,p)| {
                let value = p[0] * p[0] + c;
                format!("s({}) comes from {}^2 + {c} = {value}; {value} = {MODULUS} * {} + {}, so s({}) = {}.",i+1,p[0],value/MODULUS,p[1],i+1,p[1])
            }).collect();
            rows.index.push(json!({"id":id,"split":split,"e_code":"E7","match_group_id":group,
                "normalized_question_sha256":hash(norm),"canonical_instance_sha256":hash(format!("square-mod/{MODULUS}/{x}/{c}/{depth}")),
                "depth":depth,"prompt_bytes":prompt.len(),"transition_template":"modular-square-plus-constant","source":"cra-recurrence-controls-v1"}));
            rows.prompts.push(json!({"id":id,"prompt":prompt}));
            rows.refs.push(json!({"id":id,"answer":t[depth],"worked_reference":steps,"validator":"canonical_integer_exact_v1"}));
        }
        groups += 1;
        if groups == GROUPS {
            break;
        }
    }
    if groups != GROUPS {
        return Err("recurrence matched group shortfall".into());
    }
    Ok(rows)
}

pub(super) fn artifacts() -> Result<BTreeMap<String, Vec<u8>>> {
    let mut used = BTreeSet::new();
    let mut files = BTreeMap::new();
    let mut index = Vec::new();
    for split in ["development", "research-v1"] {
        let rows = split_rows(split, &mut used)?;
        files.insert(format!("{split}/prompts.jsonl"), jsonl(&rows.prompts)?);
        files.insert(format!("{split}/references.jsonl"), jsonl(&rows.refs)?);
        index.extend(rows.index);
    }
    files.insert("exclusion-index.jsonl".into(), jsonl(&index)?);
    let manifest = json!({"schema":"cra-recurrence-depth-controls-v1","status":"public_candidate_not_formal","blind":false,
        "formal_ready":false,"seed":SEED,"points_per_split":GROUPS*2,"groups_per_split_and_code":GROUPS,
        "depths":DEPTHS,"verification":"Check every state on the direct trace using binary exponentiation of the full finite transition function, plus exact remainder certificate.",
        "control":"Same initial state, arithmetic rule, modulus, template, and prompt bytes; both answers have two digits, and no state repeats in the bounded trace. Only the number of iterated updates requested changes.",
        "limits":["E7 candidate depth contrast, not OOD against a formally frozen train","finite transition lookup is a legitimate alternative solution; successful answers would not uniquely identify a model's internal mechanism","the paired depths are not independent","no eval content for tokenizer fit or training"],
        "files":files.iter().map(|(name,b)|(name,json!({"sha256":hash(b),"bytes":b.len()}))).collect::<BTreeMap<_,_>>()});
    let mut bytes = serde_json::to_vec_pretty(&manifest)?;
    bytes.push(b'\n');
    files.insert("manifest.json".into(), bytes);
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composition_agrees_with_each_direct_state() {
        for (n, x) in trace(13, 23).into_iter().enumerate() {
            assert_eq!(x, lifted(13, 23, n));
        }
    }

    #[test]
    fn paired_depth_files_replay() {
        assert_eq!(artifacts().unwrap(), artifacts().unwrap());
    }
}
