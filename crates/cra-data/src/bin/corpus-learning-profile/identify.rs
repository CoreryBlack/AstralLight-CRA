use crate::stats::bump;
use crate::{Result, Sections, require};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

#[derive(Default)]
pub struct Identifiability {
    conditions: BTreeMap<&'static str, [usize; 2]>,
    projections: BTreeMap<&'static str, HashMap<Vec<i64>, HashMap<String, usize>>>,
}

impl Identifiability {
    fn condition(&mut self, name: &'static str, holds: bool) {
        self.conditions.entry(name).or_default()[usize::from(holds)] += 1;
    }

    fn project(&mut self, name: &'static str, visible: &[i64], gold: &str) {
        bump(
            self.projections
                .entry(name)
                .or_default()
                .entry(visible.to_vec())
                .or_default(),
            gold,
        );
    }

    pub fn observe(&mut self, family: &str, args: &[i64], text: &Sections<'_>) -> Result<()> {
        match (family, args) {
            ("system-then-expression", [a, b, c, d, _, _, p, q, g]) => {
                self.condition("system_expr_coefficient_matrix_nonsingular", a * d != b * c);
                self.condition(
                    "system_expr_target_uses_both_variables_and_not_parallel_to_either_equation",
                    *p != 0 && *q != 0 && p * b != q * a && p * d != q * c,
                );
                let mut lines = text.prompt.lines().skip(1);
                let rhs = |line: Option<&str>| -> Result<i64> {
                    Ok(line
                        .and_then(|s| s.rsplit_once(" = "))
                        .ok_or("missing rendered RHS")?
                        .1
                        .parse()?)
                };
                let (e, f) = (rhs(lines.next())?, rhs(lines.next())?);
                self.project(
                    "system_expr_omit_first_equation",
                    &[*c, *d, f, *p, *q, *g],
                    text.answer,
                );
                self.project(
                    "system_expr_omit_second_equation",
                    &[*a, *b, e, *p, *q, *g],
                    text.answer,
                );
                // For RHS hiding, coefficients remain visible for both equations.
                self.project(
                    "system_expr_omit_first_rhs",
                    &[*a, *b, *c, *d, f, *p, *q, *g],
                    text.answer,
                );
                self.project(
                    "system_expr_omit_second_rhs",
                    &[*a, *b, *c, *d, e, *p, *q, *g],
                    text.answer,
                );
            }
            ("series-then-remainder", [a, d, n, m]) => {
                self.condition(
                    "series_remainder_at_least_one_nonzero_modular_coefficient",
                    n % m != 0 || (n * (n - 1) / 2) % m != 0,
                );
                self.condition(
                    "series_remainder_both_modular_coefficients_nonzero",
                    n % m != 0 && (n * (n - 1) / 2) % m != 0,
                );
                self.project(
                    "series_remainder_omit_first_term",
                    &[*d, *n, *m],
                    text.answer,
                );
                self.project(
                    "series_remainder_omit_difference",
                    &[*a, *n, *m],
                    text.answer,
                );
                self.project(
                    "series_remainder_omit_term_count",
                    &[*a, *d, *m],
                    text.answer,
                );
                self.project("series_remainder_omit_modulus", &[*a, *d, *n], text.answer);
            }
            ("repair-linear-proposal", [a, b, x, proposed]) => {
                let (label, _) = text
                    .answer
                    .split_once(", ")
                    .ok_or("repair answer missing decision")?;
                require(matches!(label, "yes" | "no"), "invalid repair decision")?;
                self.condition("repair_proposal_equals_indexed_solution", x == proposed);
                self.condition(
                    "repair_decision_matches_proposal_comparison_to_indexed_solution",
                    (x == proposed) == (label == "yes"),
                );
                let equation = text
                    .prompt
                    .split_once(" and proposed")
                    .ok_or("repair prompt missing proposal marker")?
                    .0;
                let rhs: i64 = equation
                    .rsplit_once(" = ")
                    .ok_or("repair prompt missing rhs")?
                    .1
                    .parse()?;
                self.project("repair_decision_omit_rhs", &[*a, *b, *proposed], label);
                self.project("repair_decision_omit_proposal", &[*a, *b, rhs], label);
                self.project(
                    "repair_entire_label_proposal_only",
                    &[*proposed],
                    text.answer,
                );
            }
            _ => (),
        }
        Ok(())
    }

    pub fn json(&self) -> Value {
        let conditions: BTreeMap<_, _> = self
            .conditions
            .iter()
            .map(|(&name, &[fails, holds])| (name, json!({"holds":holds,"fails":fails})))
            .collect();
        let projections: BTreeMap<_,_> = self.projections.iter().map(|(&name, groups)| {
            let mut ambiguous_groups = 0;
            let mut ambiguous_rows = 0;
            let mut repeated_rows = 0;
            let mut rows = 0;
            let mut modal_correct = 0;
            for gold in groups.values() {
                let n: usize = gold.values().sum();
                rows += n;
                if n > 1 { repeated_rows += n; }
                if gold.len() > 1 { ambiguous_groups += 1; ambiguous_rows += n; }
                modal_correct += gold.values().max().unwrap_or(&0);
            }
            (name,json!({"rows":rows,"projected_groups":groups.len(),"rows_in_repeated_groups":repeated_rows,
                         "groups_with_different_labels":ambiguous_groups,"rows_in_groups_with_different_labels":ambiguous_rows,
                         "max_in_sample_correct_by_group_mode":modal_correct}))
        }).collect();
        json!({"conditions":conditions,"leave_input_out_label_collisions":projections,
               "meaning":"Conditions are checked against source parameters. Projection buckets use displayed quantities with one relation or parameter omitted, and compare existing labels. Conflicting labels establish empirical non-identifiability for those buckets. Singleton buckets provide no necessity evidence. The finite generator support permits alternative features and shortcuts, and these checks do not prove a model uses the displayed method."})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_collision_is_distinct_from_repetition() {
        let mut i = Identifiability::default();
        for (key, answer) in [
            (&[1][..], "no"),
            (&[1][..], "yes"),
            (&[2][..], "yes"),
            (&[2][..], "yes"),
        ] {
            i.project("removed", key, answer);
        }
        let report = i.json();
        let p = &report["leave_input_out_label_collisions"]["removed"];
        assert_eq!(p["groups_with_different_labels"], 1);
        assert_eq!(p["rows_in_repeated_groups"], 4);
        assert_eq!(p["max_in_sample_correct_by_group_mode"], 3);
    }
}
