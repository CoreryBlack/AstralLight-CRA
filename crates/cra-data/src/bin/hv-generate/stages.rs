use crate::rng::Rng;
use crate::value::{checked_add, checked_mul_add, mod_positive};

pub const STAGE_KINDS: [&str; 10] = [
    "scale",
    "shift",
    "dist",
    "percent",
    "share",
    "modsq",
    "multiples",
    "maxc",
    "minc",
    "branch",
];

#[derive(Clone, Copy, Debug)]
pub struct Stage {
    pub kind: &'static str,
    pub params: [i64; 3],
}

fn stage_kind(kind: &str) -> Option<&'static str> {
    STAGE_KINDS.iter().copied().find(|k| *k == kind)
}

impl Stage {
    pub fn random(kind: &str, rng: &mut Rng) -> Option<Self> {
        Self::random_bounded(kind, rng, false)
    }

    pub fn random_bounded(kind: &str, rng: &mut Rng, wide: bool) -> Option<Self> {
        let kind = stage_kind(kind)?;
        let (scale_low, scale_high) = if wide { (10, 19) } else { (2, 9) };
        let (shift_low, shift_high) = if wide { (31, 60) } else { (-30, 30) };
        let (dist_high, maxc_high, branch_high) = if wide { (90, 90, 90) } else { (40, 40, 40) };
        let percent_choices: &[i64] = if wide {
            &[5, 12, 300]
        } else {
            &[10, 20, 25, 50, 75, 150, 200]
        };
        let (share_low, share_high) = if wide { (6, 11) } else { (1, 5) };
        let (mod_low, mod_high) = if wide { (101, 211) } else { (17, 97) };
        let (mult_low, mult_high) = if wide { (10, 19) } else { (2, 9) };
        Some(match kind {
            "scale" => Self {
                kind,
                params: [rng.range(scale_low, scale_high), 0, 0],
            },
            "shift" => {
                let value = rng.range(shift_low, shift_high);
                Self {
                    kind,
                    params: [if value == 0 { 7 } else { value }, 0, 0],
                }
            }
            "dist" => Self {
                kind,
                params: [rng.range(0, dist_high), 0, 0],
            },
            "percent" => Self {
                kind,
                params: [*rng.choose(percent_choices), 0, 0],
            },
            "share" => {
                let a = rng.range(share_low, share_high);
                let b = rng.range(share_low, share_high);
                Self {
                    kind,
                    params: [a, if a == b { b + 1 } else { b }, 0],
                }
            }
            "modsq" => Self {
                kind,
                params: [rng.range(0, 60), rng.range(mod_low, mod_high), 0],
            },
            "multiples" => Self {
                kind,
                params: [rng.range(mult_low, mult_high), 0, 0],
            },
            "maxc" | "minc" => Self {
                kind,
                params: [rng.range(0, maxc_high), 0, 0],
            },
            _ => Self {
                kind,
                params: [rng.range(1, branch_high), 0, 0],
            },
        })
    }

    pub fn apply(&self, value: i64) -> Result<i64, String> {
        match self.kind {
            "scale" => checked_mul_add(value, self.params[0]),
            "shift" => checked_add(value, self.params[0]),
            "dist" => i64::checked_sub(value, self.params[0])
                .map(i64::abs)
                .ok_or_else(|| "distance overflow".to_owned()),
            "percent" => {
                let scaled = checked_mul_add(value, self.params[0])?;
                if scaled % 100 != 0 {
                    return Err("percentage is not exact".into());
                }
                Ok(scaled / 100)
            }
            "share" => {
                let total = self.params[0] + self.params[1];
                let scaled = checked_mul_add(value, self.params[0])?;
                if scaled % total != 0 {
                    return Err("share is not exact".into());
                }
                Ok(scaled / total)
            }
            "modsq" => {
                let square = checked_mul_add(value, value)?;
                let shifted = checked_add(square, self.params[0])?;
                mod_positive(shifted, self.params[1])
            }
            "multiples" => {
                if value < 0 {
                    return Err("multiple count expects a nonnegative value".into());
                }
                Ok(value / self.params[0])
            }
            "maxc" => Ok(value.max(self.params[0])),
            "minc" => Ok(value.min(self.params[0])),
            "branch" => {
                let t = self.params[0];
                if value >= t {
                    Ok(value - t)
                } else {
                    checked_add(value, t)
                }
            }
            _ => Err("unknown stage".into()),
        }
    }

    pub fn clause(&self, next: bool) -> String {
        let link = if next { "Next, " } else { "" };
        match self.kind {
            "scale" => format!("{link}multiply the current value by {}.", self.params[0]),
            "shift" if self.params[0] < 0 => {
                format!("{link}subtract {} from the current value.", -self.params[0])
            }
            "shift" => format!("{link}add {} to the current value.", self.params[0]),
            "dist" => format!(
                "{link}replace the current value by its distance from {}.",
                self.params[0]
            ),
            "percent" => format!(
                "{link}take {} percent of the current value; the result is a whole number.",
                self.params[0]
            ),
            "share" => format!(
                "{link}take the {}:{} share of the current value; the result is a whole number.",
                self.params[0], self.params[1]
            ),
            "modsq" => format!(
                "{link}square the current value, add {}, and replace the result by its least nonnegative remainder modulo {}.",
                self.params[0], self.params[1]
            ),
            "multiples" => format!(
                "{link}count the positive multiples of {} that do not exceed the current value.",
                self.params[0]
            ),
            "maxc" => format!(
                "{link}replace the current value by the larger of itself and {}.",
                self.params[0]
            ),
            "minc" => format!(
                "{link}replace the current value by the smaller of itself and {}.",
                self.params[0]
            ),
            "branch" => format!(
                "{link}if the current value is at least {}, subtract {}; otherwise add {}.",
                self.params[0], self.params[0], self.params[0]
            ),
            _ => String::new(),
        }
    }

    pub fn marker(&self, before: i64, after: i64) -> String {
        match self.kind {
            "scale" => format!("{} × {} = {after}", before, self.params[0]),
            "shift" if self.params[0] < 0 => format!("{} - {} = {after}", before, -self.params[0]),
            "shift" => format!("{} + {} = {after}", before, self.params[0]),
            "dist" => format!("|{before} - {}| = {after}", self.params[0]),
            "percent" => format!("{} × {} / 100 = {after}", before, self.params[0]),
            "share" => format!(
                "{} × {} / {} = {after}",
                before,
                self.params[0],
                self.params[0] + self.params[1]
            ),
            "modsq" => {
                let square = before * before + self.params[0];
                format!(
                    "({before}^2 + {}) mod {} = {after} (intermediate {square})",
                    self.params[0], self.params[1]
                )
            }
            "multiples" => format!("floor({before} / {}) = {after}", self.params[0]),
            "maxc" => format!("max({before}, {}) = {after}", self.params[0]),
            "minc" => format!("min({before}, {}) = {after}", self.params[0]),
            "branch" => format!(
                "{} {} {} = {after}",
                before,
                if before >= self.params[0] { "-" } else { "+" },
                self.params[0]
            ),
            _ => String::new(),
        }
    }
}

pub fn stage_signature(stages: &[Stage], structure: &str) -> String {
    let mut kinds = stages.iter().map(|s| s.kind).collect::<Vec<_>>();
    kinds.sort_unstable();
    kinds.dedup();
    format!("{structure}|{}", kinds.join("+"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_stage_is_exact_or_rejects() {
        let cases = [
            (
                Stage {
                    kind: "scale",
                    params: [3, 0, 0],
                },
                5,
                Some(15),
            ),
            (
                Stage {
                    kind: "shift",
                    params: [-7, 0, 0],
                },
                5,
                Some(-2),
            ),
            (
                Stage {
                    kind: "dist",
                    params: [9, 0, 0],
                },
                4,
                Some(5),
            ),
            (
                Stage {
                    kind: "percent",
                    params: [25, 0, 0],
                },
                8,
                Some(2),
            ),
            (
                Stage {
                    kind: "percent",
                    params: [25, 0, 0],
                },
                9,
                None,
            ),
            (
                Stage {
                    kind: "share",
                    params: [2, 3, 0],
                },
                10,
                Some(4),
            ),
            (
                Stage {
                    kind: "share",
                    params: [2, 3, 0],
                },
                11,
                None,
            ),
            (
                Stage {
                    kind: "modsq",
                    params: [3, 17, 0],
                },
                5,
                Some(11),
            ),
            (
                Stage {
                    kind: "multiples",
                    params: [4, 0, 0],
                },
                17,
                Some(4),
            ),
            (
                Stage {
                    kind: "maxc",
                    params: [12, 0, 0],
                },
                5,
                Some(12),
            ),
            (
                Stage {
                    kind: "minc",
                    params: [12, 0, 0],
                },
                5,
                Some(5),
            ),
            (
                Stage {
                    kind: "branch",
                    params: [6, 0, 0],
                },
                9,
                Some(3),
            ),
            (
                Stage {
                    kind: "branch",
                    params: [6, 0, 0],
                },
                2,
                Some(8),
            ),
        ];
        for (stage, input, expected) in cases {
            assert_eq!(stage.apply(input).ok(), expected, "{stage:?} {input}");
        }
        assert!(
            Stage {
                kind: "scale",
                params: [i64::MAX, 0, 0]
            }
            .apply(2)
            .is_err()
        );
    }
}
