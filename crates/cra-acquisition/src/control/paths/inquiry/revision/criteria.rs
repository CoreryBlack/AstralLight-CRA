//! Synthesize a finite, falsifiable test from replay outcomes. No optimizer.
//! First try direct counts. If they alias, lift comparisons to pairs of rows.
use super::*;
use methods::{Plan, assess};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Feature {
    Questions,
    DistinctRows,
    DistinctColumns,
    Compare {
        axis: Axis,
        equal: bool,
        inner: Reduction,
        outer: Reduction,
    },
}
use Feature::*;
const SIMPLE: [Feature; 3] = [Questions, DistinctRows, DistinctColumns];
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Axis {
    Rows,
    Columns,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Reduction {
    Sum,
    Min,
    Max,
}
impl Reduction {
    fn apply(self, it: impl Iterator<Item = usize>) -> usize {
        match self {
            Self::Sum => it.sum(),
            Self::Min => it.min().unwrap_or(0),
            Self::Max => it.max().unwrap_or(0),
        }
    }
}
// Only build relational expressions after an observed alias. Reject every
// composition that cannot separate that concrete successful/failed pair.
fn expand(a: &Profile, b: &Profile) -> Vec<Feature> {
    let ops = [Reduction::Sum, Reduction::Min, Reduction::Max];
    let mut out = vec![];
    for axis in [Axis::Rows, Axis::Columns] {
        for equal in [false, true] {
            for inner in ops {
                for outer in ops {
                    let f = Compare {
                        axis,
                        equal,
                        inner,
                        outer,
                    };
                    if a.read(f) != b.read(f) {
                        out.push(f)
                    }
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Criterion {
    pub feature: Feature,
    pub threshold: usize,
    pub at_least: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct Profile {
    pub plan: Plan,
    pub direct: [usize; 3],
    #[serde(skip)]
    cells: Vec<Vec<usize>>,
}
impl Profile {
    pub fn new(probes: &[Probe], plan: Plan) -> Self {
        let n = probes[0].predictions.len();
        let rows = (0..n)
            .map(|i| {
                plan.iter()
                    .map(|&p| &probes[p].predictions[i])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let direct = [
            plan.len(),
            rows.iter().collect::<BTreeSet<_>>().len(),
            plan.iter()
                .map(|&i| &probes[i].predictions)
                .collect::<BTreeSet<_>>()
                .len(),
        ];
        let mut ids = BTreeMap::new();
        let cells = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| {
                        let next = ids.len();
                        *ids.entry(value).or_insert(next)
                    })
                    .collect()
            })
            .collect();
        Self {
            plan,
            direct,
            cells,
        }
    }
    fn read(&self, f: Feature) -> usize {
        if let Compare {
            axis,
            equal,
            inner,
            outer,
        } = f
        {
            let (n, m) = (self.cells.len(), self.plan.len());
            let (count, width) = match axis {
                Axis::Rows => (n, m),
                Axis::Columns => (m, n),
            };
            let at = |i: usize, j: usize| match axis {
                Axis::Rows => self.cells[i][j],
                Axis::Columns => self.cells[j][i],
            };
            return outer.apply(pairs(count).map(|(a, b)| {
                inner.apply((0..width).map(|j| usize::from((at(a, j) == at(b, j)) == equal)))
            }));
        }
        self.direct[SIMPLE.iter().position(|&x| x == f).unwrap()]
    }
}
impl Criterion {
    pub fn accepts(&self, p: &Profile) -> bool {
        let value = p.read(self.feature);
        if self.at_least {
            value >= self.threshold
        } else {
            value <= self.threshold
        }
    }
}

pub(super) struct Case {
    pub profile: Profile,
    pub success: bool,
}
pub(super) fn evaluate(panel: &Panel, plans: &[Plan], challenge: bool) -> Vec<Case> {
    plans
        .iter()
        .map(|p| Case {
            profile: Profile::new(&panel.probes, p.clone()),
            success: assess(panel, p, challenge).passes(),
        })
        .collect()
}
pub(super) fn alias(cases: &[Case]) -> Option<(&Profile, &Profile)> {
    let mut seen = BTreeMap::new();
    for case in cases {
        let p = &case.profile;
        if let Some(&other) = seen.get(&(p.direct, !case.success)) {
            return Some(if case.success { (p, other) } else { (other, p) });
        }
        seen.insert((p.direct, case.success), p);
    }
    None
}
pub(super) fn derive(cases: &[Case], lift: bool) -> Result<Criterion> {
    ensure!(
        cases.iter().any(|c| c.success) && cases.iter().any(|c| !c.success),
        "both outcomes required"
    );
    let new = if lift {
        alias(cases).map(|(a, b)| expand(a, b)).unwrap_or_default()
    } else {
        vec![]
    };
    for f in SIMPLE.into_iter().chain(new) {
        let mut low = usize::MAX;
        let mut high = 0;
        for c in cases.iter().filter(|c| c.success) {
            let x = c.profile.read(f);
            low = low.min(x);
            high = high.max(x);
        }
        for (at_least, threshold) in [(true, low), (false, high)] {
            let rule = Criterion {
                feature: f,
                threshold,
                at_least,
            };
            if cases.iter().all(|c| rule.accepts(&c.profile) == c.success) {
                return Ok(rule);
            }
        }
    }
    bail!("no consistent criterion in available observations")
}
#[derive(Serialize, Debug, PartialEq, Eq)]
pub struct Audit {
    pub retained: usize,
    pub false_keeps: usize,
    pub false_rejections: usize,
    pub total: usize,
}
pub(super) fn audit(rule: Criterion, cases: &[Case]) -> Audit {
    let mut a = Audit {
        retained: 0,
        false_keeps: 0,
        false_rejections: 0,
        total: cases.len(),
    };
    for c in cases {
        let yes = rule.accepts(&c.profile);
        a.retained += usize::from(yes);
        a.false_keeps += usize::from(yes && !c.success);
        a.false_rejections += usize::from(!yes && c.success);
    }
    a
}
pub(super) fn select(rule: Criterion, profiles: impl Iterator<Item = Profile>) -> Result<Profile> {
    profiles
        .filter(|p| rule.accepts(p))
        .min_by_key(|p| p.plan.len())
        .context("no admissible method")
}
