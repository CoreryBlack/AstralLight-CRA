use super::{AuditResult, bundle::IndexRow};

#[derive(Clone, Debug, serde::Serialize)]
pub(super) struct ShortcutRecord {
    pub id: String,
    pub family: String,
    pub canonical_key: String,
    pub reason: String,
    pub observed_flags: Vec<String>,
}

pub(super) fn classify(row: &IndexRow) -> AuditResult<Option<ShortcutRecord>> {
    match row.family.as_str() {
        "repair-linear-proposal" => {
            let values = parameters(&row.canonical_key, "repair", 4)?;
            let proposal = values[3];
            if proposal == 0 {
                Ok(Some(ShortcutRecord {
                    id: row.id.clone(),
                    family: row.family.clone(),
                    canonical_key: row.canonical_key.clone(),
                    reason: "repair_zero_proposal_all_no".into(),
                    observed_flags: vec!["proposal_is_zero".into()],
                }))
            } else {
                Ok(None)
            }
        }
        "series-then-remainder" => {
            let values = parameters(&row.canonical_key, "seriesmod", 4)?;
            let terms = values[2];
            let modulus = values[3];
            if terms < 1 || modulus < 1 {
                return Err(format!("invalid series parameters in {}", row.id).into());
            }
            let first_coefficient_zero = terms.rem_euclid(modulus) == 0;
            let difference_coefficient_zero = (terms * (terms - 1) / 2).rem_euclid(modulus) == 0;
            let (reason, observed_flags) =
                match (first_coefficient_zero, difference_coefficient_zero) {
                    (false, false) => return Ok(None),
                    (true, false) => (
                        "series_first_term_coefficient_zero",
                        vec!["first_term_coefficient_zero".into()],
                    ),
                    (false, true) => (
                        "series_difference_coefficient_zero",
                        vec!["difference_coefficient_zero".into()],
                    ),
                    (true, true) => (
                        "series_both_coefficients_zero",
                        vec![
                            "first_term_coefficient_zero".into(),
                            "difference_coefficient_zero".into(),
                        ],
                    ),
                };
            Ok(Some(ShortcutRecord {
                id: row.id.clone(),
                family: row.family.clone(),
                canonical_key: row.canonical_key.clone(),
                reason: reason.into(),
                observed_flags,
            }))
        }
        _ => Ok(None),
    }
}

fn parameters(key: &str, expected_kind: &str, expected_count: usize) -> AuditResult<Vec<i64>> {
    let (kind, tail) = key
        .split_once(':')
        .ok_or_else(|| format!("malformed canonical key {key}"))?;
    if kind != expected_kind {
        return Err(format!("unexpected canonical key family in {key}").into());
    }
    let values = tail
        .split(':')
        .map(str::parse::<i64>)
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != expected_count {
        return Err(format!("wrong parameter count in canonical key {key}").into());
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(family: &str, key: &str) -> IndexRow {
        IndexRow {
            id: "fixture-1".into(),
            split: "train".into(),
            family: family.into(),
            canonical_key: key.into(),
            bytes: 0,
            text_sha256: String::new(),
        }
    }

    #[test]
    fn zero_repair_proposal_has_one_exclusive_reason() {
        let record = classify(&row("repair-linear-proposal", "repair:2:3:4:0"))
            .unwrap()
            .unwrap();
        assert_eq!(record.reason, "repair_zero_proposal_all_no");
        assert_eq!(record.observed_flags, ["proposal_is_zero"]);
        assert!(
            classify(&row("repair-linear-proposal", "repair:2:3:4:1"))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn series_coefficient_deductions_are_exclusive_and_complete() {
        let first_zero = classify(&row("series-then-remainder", "seriesmod:5:7:2:2"))
            .unwrap()
            .unwrap();
        assert_eq!(first_zero.reason, "series_first_term_coefficient_zero");

        let difference_zero = classify(&row("series-then-remainder", "seriesmod:5:7:4:3"))
            .unwrap()
            .unwrap();
        assert_eq!(difference_zero.reason, "series_difference_coefficient_zero");

        let both_zero = classify(&row("series-then-remainder", "seriesmod:5:7:4:2"))
            .unwrap()
            .unwrap();
        assert_eq!(both_zero.reason, "series_both_coefficients_zero");

        assert!(
            classify(&row("series-then-remainder", "seriesmod:5:7:5:7"))
                .unwrap()
                .is_none()
        );
    }
}
