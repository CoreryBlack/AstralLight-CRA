//! Learn a conditional estimator of later exact-question differences.
//! Fit only on completed choices. Leave out an entire choice at a time,
//! not individual predictions of the same pair.
use super::*;

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Model {
    /// 0 pools actions, otherwise this points to an oriented measurement.
    pub direction: usize,
    /// Subdivide by a second observation iff prequential history supports it.
    pub split: usize,
    pub old_error: u64,
    pub null_error: u64,
    pub unresolved: bool,
    pub error: u64,
    pub support: usize,
    pub net: i32,
    pub alternatives: usize,
}
fn sign_dir(x: &Input, f: usize) -> i32 {
    x[f] as i32
}
fn context(x: &Input, f: usize, g: usize) -> i32 {
    if g == 0 {
        0
    } else if g >= 13 {
        x[g] as i32
    } else {
        x[g] as i32 * sign_dir(x, f)
    }
}
impl History {
    fn impact(e: &opinion::Event, method: Method) -> i32 {
        let scale = 1_i32 << 15;
        let (result, n) = match method {
            Method::EarlyOnly => (e.quick_total, e.early_count),
            Method::FirstWindow => (e.initial, e.window),
            _ => (e.total, e.count),
        };
        let magnitude = (result[1].whole as i32 - result[0].whole as i32) * scale / (n as i32);
        if method == Method::Reversed && e.flip {
            -magnitude
        } else {
            magnitude
        }
    }
    pub fn induce(&self, x: &Input, method: Method) -> Model {
        let mut best = Model::default();
        let mut count = 0;
        let h = &self.events;
        let mut pooled = 0;
        // Fit signs and contexts from scratch whenever the evidence changes.
        let ys: Vec<_> = h.iter().map(|e| Self::impact(e, method)).collect();
        let null_error = ys.iter().map(|&y| (y as i64).pow(2) as u64).sum();
        let symmetric = !matches!(method, Method::Rate | Method::Learned);
        for f in 0..13 {
            // A completely inactive cue is not a free zero forecaster.
            if f != 0 && h.iter().all(|e| e.cues[f] == 0) {
                continue;
            }
            if f == 8 || (symmetric && f == 0) {
                continue;
            }
            if method == Method::Rate && f != 0 {
                continue;
            }
            for g in 0..FIELDS.len() {
                if g == 8 || (g != 0 && g == f) || (method == Method::Rate && g != 0) {
                    continue;
                }
                let mut cells = [(0_i32, 0_usize); 3];
                for (e, &y) in h.iter().zip(&ys) {
                    let u = sign_dir(&e.cues, f);
                    if u == 0 {
                        continue;
                    }
                    let c = &mut cells[(1 + context(&e.cues, f, g)) as usize];
                    c.0 += u * y;
                    c.1 += 1;
                }
                let mut error = 0;
                for (e, &y) in h.iter().zip(&ys) {
                    let u = sign_dir(&e.cues, f);
                    let (v, n) = cells[(1 + context(&e.cues, f, g)) as usize];
                    let guess = if n > 1 && u != 0 {
                        (u * v - y) / (n as i32 - 1)
                    } else {
                        0
                    };
                    error += ((guess - y) as i64).pow(2) as u64;
                }
                if count == 0 {
                    pooled = error
                }
                count += 1;
                if count == 1 || error < best.error {
                    let (v, n) = cells[(1 + context(x, f, g)) as usize];
                    best = Model {
                        direction: f,
                        split: g,
                        error,
                        support: n,
                        net: sign_dir(x, f) * v,
                        old_error: pooled,
                        null_error,
                        unresolved: false,
                        alternatives: 0,
                    };
                }
            }
        }
        // Predicting no difference is an explicit competitor. A real cue must
        // improve on it under held-decision evaluation; no confidence cutoff.
        let compete = !matches!(method, Method::Learned | Method::Blind | Method::Rate);
        best.unresolved = count == 0 || (compete && best.error >= null_error);
        if best.unresolved {
            best.net = 0;
        }
        best.alternatives = count;
        best
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn discovers_when_an_early_lead_is_bad_and_can_invert_it() {
        let mut h = History::default();
        for i in 0..6 {
            let mut x = [0; 18];
            x[0] = 1;
            x[1] = if i % 2 == 0 { 1 } else { -1 };
            let v = h.predict(x, x[1], Method::Learned, false);
            let z = Mark::default();
            let w = Mark {
                whole: 4,
                symbols: 16,
            };
            let tally = if x[1] == 1 { [w, z] } else { [z, w] };
            h.remember(Method::Learned, x, &v, [z, w], 4, tally, 4, v.called, false);
        }
        let mut x = [0; 18];
        x[0] = 1;
        x[1] = 1;
        let v = h.induce(&x, Method::Learned);
        assert!(v.net < 0 && v.error == 0 && v.old_error > 0);
        for e in &mut h.events {
            e.total.swap(0, 1);
        }
        assert!(h.induce(&x, Method::Learned).net > 0);
    }
    #[test]
    fn a_one_off_or_silent_cue_cannot_manufacture_support() {
        let mut h = History::default();
        let mut x = [0; 18];
        x[0] = 1;
        x[4] = 1;
        let w = Mark {
            whole: 1,
            symbols: 1,
        };
        let z = Mark::default();
        for i in 0..3 {
            let m = h.predict(x, 1, Method::Adaptive, false);
            assert_eq!(m.called, i >= 2);
            assert_eq!(m.model.unresolved, i < 2);
            if i > 0 {
                assert_eq!(m.model.direction, 4);
            }
            h.remember(
                Method::Adaptive,
                x,
                &m,
                [w, z],
                1,
                [z, w],
                1,
                m.called,
                false,
            );
        }
        let a = h.induce(&x, Method::Adaptive);
        x[4] = -1;
        let b = h.induce(&x, Method::Adaptive);
        assert!(a.net > 0 && a.net == -b.net);
    }
}
