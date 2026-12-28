//! One proposal, never an answer search. The control and path gate share the
//! same conservative calibration rule. No label or evaluator enters solve().
use super::*;
use relations::Evidence;
use serde::Deserialize;
#[derive(Serialize, Deserialize, Debug, Clone, Copy, Default)]
pub struct Bound {
    pub floor: f64,
    pub radius: f64,
    pub harmful: usize,
}
impl Bound {
    pub(super) fn observe(&mut self, before: f64, after: Option<f64>) {
        self.radius = self.radius.max(before);
        if let Some(v) = after {
            self.harmful += 1;
            self.floor = self.floor.max(gain(before, v));
        }
    }
    pub(super) fn safe(&self, before: f64, after: f64) -> bool {
        after <= self.radius && gain(before, after) > self.floor
    }
}
fn gain(a: f64, b: f64) -> f64 {
    (a - b) / (1. + b)
}
#[derive(Serialize, Deserialize)]
pub struct Policy {
    pub model: String,
    pub links: Graph,
    pub path: Bound,
    pub alone: Bound,
}
#[derive(Serialize)]
pub struct Attempt {
    pub raw: f64,
    pub first: Option<i64>,
    pub proposed: Option<i64>,
    pub old: Option<i64>,
    pub alone: Option<i64>,
    pub last: Option<i64>,
    pub before: Option<Evidence>,
    pub after: Option<Evidence>,
}
fn trial(
    m: &GeneralCraLm,
    g: &Graph,
    q: Task,
    z: i64,
) -> Fallible<(Evidence, Option<i64>, Option<Evidence>)> {
    let a = inspect(m, g, q, z)?;
    let p = revise(z, a.intrinsic);
    let b = p
        .filter(|&v| v != z)
        .map(|v| inspect(m, g, q, v))
        .transpose()?;
    Ok((a, p, b))
}
impl Policy {
    pub fn calibrate(t: &Trainer, links: Graph) -> Fallible<Self> {
        let mut path = Bound::default();
        let mut alone = Bound::default();
        for x in subset("train") {
            let (a, _, b) = trial(t.model(), &links, Task::from(&x), x.answer)?;
            path.observe(a.discrepancy, b.as_ref().map(|v| v.discrepancy));
            alone.observe(a.intrinsic.abs(), b.as_ref().map(|v| v.intrinsic.abs()));
        }
        Ok(Self {
            model: fingerprint(t),
            links,
            path,
            alone,
        })
    }
    pub fn solve(&self, m: &GeneralCraLm, q: Task) -> Fallible<Attempt> {
        let raw = delta(m, q, 0)?;
        let first = revise(0, raw);
        let mut a = Attempt {
            raw,
            first,
            proposed: first,
            old: first,
            alone: first,
            last: first,
            before: None,
            after: None,
        };
        if let Some(z) = first {
            let (before, p, after) = trial(m, &self.links, q, z)?;
            a.proposed = p;
            if gate::margin(m, before.intrinsic)? < 0. {
                a.old = p;
            }
            if let Some(b) = &after {
                if self.alone.safe(before.intrinsic.abs(), b.intrinsic.abs()) {
                    a.alone = p;
                }
                if before.conflict
                    && !b.checks.is_empty()
                    && self.path.safe(before.discrepancy, b.discrepancy)
                {
                    a.last = p;
                }
            }
            a.before = Some(before);
            a.after = after;
        }
        Ok(a)
    }
}
pub fn read<T: serde::de::DeserializeOwned>(p: &Path) -> Fallible<T> {
    Ok(serde_json::from_slice(&fs::read(p)?)?)
}
pub fn calibrate(src: &str, folder: &Path) -> Fallible<()> {
    let disc: serde_json::Value = read(&folder.join("discovery.json"))?;
    let links: Graph = serde_json::from_value(disc["graph"].clone())?;
    for arm in ["parent", "cpu", "uniform", "focus", "located", "random"] {
        let t = if arm == "parent" {
            load(src)?
        } else {
            load(folder.join(format!("{arm}.ckpt")).to_str().unwrap())?
        };
        let policy = Policy::calibrate(&t, links.clone())?;
        write_file(folder, &format!("{arm}.policy.json"), &policy)?;
    }
    Ok(())
}
pub fn load_pair(src: &str, p: &str) -> Fallible<(Trainer, Policy)> {
    let t = load(src)?;
    let policy: Policy = read(Path::new(p))?;
    if policy.model != fingerprint(&t)
        || policy.links.iter().any(|r| {
            r.from >= 4 || r.to >= 4 || {
                let mut v = r.order;
                v.sort();
                v != [0, 1, 2]
            }
        })
    {
        return Err("wrong policy or invalid bindings".into());
    }
    Ok((t, policy))
}
