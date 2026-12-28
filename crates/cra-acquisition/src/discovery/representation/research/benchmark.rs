//! Frozen, paired comparisons. Interventions never update live memories.
use super::super::execution::Intervention;
use super::*;

#[derive(Default, Serialize)]
struct Counts {
    tasks: usize,
    verified: usize,
    rejected: usize,
    conflicts: usize,
    questions: usize,
    submissions: usize,
    challenges: usize,
    writes: usize,
    changed: usize,
    partial: usize,
}
impl Counts {
    fn add(&mut self, c: &Cost) {
        self.tasks += 1;
        self.verified += usize::from(c.verified);
        self.rejected += usize::from(c.rejected);
        self.conflicts += usize::from(c.conflict);
        self.questions += c.questions;
        self.submissions += usize::from(c.verified || c.rejected);
        self.challenges += c.challenges;
        self.writes += c.initialized;
        self.changed += c.transformed;
        self.partial += c.partial;
    }
}

fn measure(archive: &Archive, other: &Archive, kind: &str, start: u64) -> Result<Value> {
    let limit = if kind == "veil" { 12 } else { 8 };
    let p = Parent::load()?;
    let rep = archive.active().context("expected approved candidate")?;
    let wrong = other.active().context("expected alternate candidate")?;
    let mut totals = BTreeMap::<&str, Counts>::new();
    let mut rows = vec![];
    let mut used = BTreeSet::new();
    for a in [archive, other] {
        used.extend(a.0.source.iter().map(|l| l.component.clone()));
        used.extend(a.0.checks.iter().map(|c| c.component.clone()));
    }
    for seed in start..start + 16 {
        let mut row = BTreeMap::new();
        let mut add = |arm: &'static str, c: Cost| {
            totals.entry(arm).or_default().add(&c);
            row.insert(
                arm,
                (
                    c.verified,
                    c.questions,
                    c.conflict,
                    c.rejected,
                    c.transformed,
                ),
            );
        };
        let t = World::new(kind, seed, limit)?;
        ensure!(used.insert(component(&t)?), "seen math function");
        for (name, n) in [("v4", limit), ("v4_full", 48)] {
            let log = p.observe(&mut World::new(kind, seed, n)?, n)?;
            add(name, baseline(&log));
        }
        for (name, program, budget, mode) in [
            ("learned", rep, limit, Intervention::None),
            ("no_translation", rep, limit, Intervention::RawWrite),
            ("sequential", rep, limit, Intervention::InOrder),
            ("other_representation", wrong, limit, Intervention::None),
            ("guess_first", rep, limit, Intervention::ForceSingle),
            ("short", rep, limit - 1, Intervention::None),
            ("sequential_plus_one", rep, limit + 1, Intervention::InOrder),
        ] {
            let mut task = World::new(kind, seed, budget)?;
            let (r, values) = program.intervene(&mut task, budget, mode)?;
            ensure!(
                task.counts() == (r.probes.len(), r.submissions)
                    && values.is_some() == (r.status == Status::Verified),
                "contact or publication mismatch"
            );
            add(name, Cost::from(&r));
        }
        rows.push(row);
    }
    Ok(json!({"family":kind,"budget":limit,"first_seed":start,"totals":totals,"rows":rows}))
}

// Keep every per-cell distribution intact. Break correspondence across
// lessons independently at each cell, then repeat discovery unchanged.
fn broken_alignment(a: &Archive) -> Result<Value> {
    let original =
        a.0.source
            .iter()
            .filter(|l| l.defect.is_some())
            .map(|l| l.sheet(None))
            .collect::<Result<Vec<_>>>()?;
    let mut shifted = original.clone();
    for (k, sheet) in shifted.iter_mut().enumerate() {
        for (&x, y) in sheet {
            for (i, v) in y.iter_mut().enumerate() {
                let offset = (3 * x as usize + i) % original.len();
                *v = original[(k + offset) % original.len()][&x][i]
            }
        }
    }
    let (search, program) = induce::infer(&shifted.iter().collect::<Vec<_>>());
    Ok(json!({"search":search,"proposed":program.is_some()}))
}

fn retention(first: &Archive, next: &Archive) -> Result<Value> {
    let mut memory = Memory::default();
    let mut reports = vec![];
    for (archive, kind, seed) in [(first, "loom", 56), (next, "drift", 136)] {
        let report = memory.acquire(&mut World::new(kind, seed, 8)?, 8, archive)?;
        ensure!(report.status == Status::Verified, "failed retention lesson");
        reports.push(report);
    }
    let restored = Memory::decode(&memory.encode()?)?;
    let reader = Executor::frozen()?;
    let mut n = 0;
    for (chapter, report) in reports.iter().enumerate() {
        let mut table = vec![];
        for x in 0..64 {
            let y = restored.infer(chapter, x, None)?.context("lost chapter")?;
            ensure!(
                Some(y) == restored.infer(chapter, x, Some(&reader))?,
                "different frozen read"
            );
            table.push(y);
            n += 1;
        }
        ensure!(
            Some(digest(&table)?) == report.commitment,
            "different table after reload"
        );
    }
    Ok(
        json!({"addresses_checked":n,"reader":crate::SNAPSHOT,"chapters":restored.chapters(),"lessons":reports}),
    )
}

pub fn fixture() -> Result<Value> {
    let loom = cycle("loom")?;
    let turn = cycle("turn")?;
    let veil = cycle("veil")?;
    let drift = build(Some(&loom), "drift")?;
    let trap = cycle("trap")?;
    let noise = cycle("noise")?;
    let plain = cycle("plain")?;
    ensure!(
        trap.0.proposal == loom.0.proposal && trap.active().is_none(),
        "hidden truth entered discovery or bypassed review"
    );
    ensure!(
        noise.active().is_none() && plain.active().is_none(),
        "bad negative control"
    );
    let (partial_trace, _) = trial(&World::new("veil", 56, 12)?, 12, veil.active())?;
    let rows = [
        measure(&loom, &turn, "loom", 56)?,
        measure(&turn, &loom, "turn", 56)?,
        measure(&veil, &loom, "veil", 56)?,
        measure(&drift, &loom, "drift", 136)?,
        measure(&loom, &turn, "trap", 56)?,
        measure(&loom, &turn, "noise", 56)?,
    ];
    Ok(json!({"schema":SCHEMA,"optimizer_steps":0,
        "reviews":[loom.summary()?,turn.summary()?,veil.summary()?,drift.summary()?,trap.summary()?,noise.summary()?,plain.summary()?],
        "controls":{"unaligned_loom":broken_alignment(&loom)?,"unaligned_turn":broken_alignment(&turn)?,"unaligned_veil":broken_alignment(&veil)?},
        "row_order":["verified","questions","conflict","rejected","translated_resolutions"],
        "partial_example":partial_trace,"frozen":rows,"retention":retention(&loom,&drift)?}))
}
