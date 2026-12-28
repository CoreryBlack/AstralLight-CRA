use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::AuditResult;

pub(super) fn text_digest(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

pub(super) fn gcd_key(key: &str) -> AuditResult<(i64, i64)> {
    let (kind, values) = key
        .split_once(':')
        .ok_or_else(|| format!("malformed GCD key {key}"))?;
    let values = values
        .split(':')
        .map(str::parse::<i64>)
        .collect::<Result<Vec<_>, _>>()?;
    if kind != "gcd" || values.len() != 2 || values[0] <= 0 || values[1] <= values[0] {
        return Err(format!("invalid GCD key {key}").into());
    }
    Ok((values[0], values[1]))
}

pub(super) fn euclidean_chain(left: i64, right: i64) -> (Vec<(i64, i64, i64, i64)>, i64) {
    let (mut dividend, mut divisor) = (left.max(right), left.min(right));
    let mut chain = Vec::new();
    while divisor != 0 {
        let quotient = dividend / divisor;
        let remainder = dividend % divisor;
        chain.push((dividend, quotient, divisor, remainder));
        (dividend, divisor) = (divisor, remainder);
    }
    (chain, dividend)
}

pub(super) fn verify_gcd_steps(key: &str, text: &str) -> AuditResult<Value> {
    let (left, right) = gcd_key(key)?;
    let (chain, gcd) = euclidean_chain(left, right);
    let lcm = left / gcd * right;
    let expected_prompt = format!(
        "Problem: Find the greatest common divisor and the least common multiple of {left} and {right}. Give them separated by a comma."
    );
    if !text
        .lines()
        .next()
        .is_some_and(|line| line == expected_prompt)
    {
        return Err("selected GCD prompt does not match its indexed parameters".into());
    }

    let mut numbered = Vec::new();
    for line in text.lines() {
        let Some((number, body)) = line.split_once(". ") else {
            continue;
        };
        if let Ok(number) = number.parse::<usize>() {
            numbered.push((number, body));
        }
    }
    if numbered.len() != chain.len() + 3
        || numbered
            .iter()
            .enumerate()
            .any(|(index, (number, _))| *number != index + 1)
    {
        return Err("selected GCD solution has missing or reordered numbered steps".into());
    }

    for (index, (dividend, quotient, divisor, remainder)) in chain.iter().enumerate() {
        let expected = format!("{dividend} = {quotient}·{divisor} + {remainder}.");
        if numbered[index].1 != expected {
            return Err(format!(
                "selected Euclidean step {} failed exact arithmetic",
                index + 1
            )
            .into());
        }
    }
    let expected_tail = [
        format!("The divisor in the final division is {gcd}, so gcd = {gcd}."),
        format!("lcm = {left}·{right}/{gcd} = {lcm}."),
        format!("Check: {gcd}·{lcm} = {left}·{right} = {}.", left * right),
    ];
    for (index, expected) in expected_tail.iter().enumerate() {
        if numbered[chain.len() + index].1 != expected {
            return Err(format!("selected GCD post-chain step {} failed", index + 1).into());
        }
    }
    let expected_answer = format!("Answer: {gcd}, {lcm}");
    if !text.lines().any(|line| line == expected_answer) {
        return Err("selected GCD final answer does not match independent arithmetic".into());
    }

    Ok(json!({
        "status": "PASS",
        "method": "independent Euclidean divisions, gcd/lcm arithmetic, exact prompt/step/answer comparison",
        "euclidean_division_steps": chain.len(),
        "numbered_steps_checked": numbered.len(),
        "gcd": gcd,
        "lcm": lcm,
        "prompt_checked": true,
        "all_numbered_steps_checked": true,
        "answer_checked": true,
        "generator_replay_used": false,
        "answer_oracle_used": false
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "Problem: Find the greatest common divisor and the least common multiple of 6 and 10. Give them separated by a comma.\nSolution:\n1. 10 = 1·6 + 4.\n2. 6 = 1·4 + 2.\n3. 4 = 2·2 + 0.\n4. The divisor in the final division is 2, so gcd = 2.\n5. lcm = 6·10/2 = 30.\n6. Check: 2·30 = 6·10 = 60.\nAnswer: 2, 30";

    #[test]
    fn independently_checks_euclidean_steps_and_answer() {
        let result = verify_gcd_steps("gcd:6:10", TEXT).unwrap();
        assert_eq!(result["status"], "PASS");
        assert_eq!(result["euclidean_division_steps"], 3);
        assert_eq!(result["gcd"], 2);
        assert_eq!(result["lcm"], 30);
    }

    #[test]
    fn rejects_a_corrupted_division_step() {
        let corrupted = TEXT.replace("6 = 1·4 + 2", "6 = 1·4 + 1");
        assert!(verify_gcd_steps("gcd:6:10", &corrupted).is_err());
    }
}
