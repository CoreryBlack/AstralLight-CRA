//! One append-free, versioned snapshot per (seed, arm). A manifest is
//! published last. Readers use the byte-offset index and verify content.
use super::*;
use std::io::{Read, Seek, SeekFrom};

#[derive(Serialize, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    pub seed: String,
    pub arm: String,
    pub version: String,
    pub parent: Option<String>,
    pub checkpoint_sha256: String,
    pub policy_sha256: String,
    pub policy: Policy,
    pub events_sha256: String,
    pub index_sha256: String,
    pub events: usize,
    pub frames: usize,
    pub rich: usize,
    pub bytes: u64,
    pub index_bytes: u64,
    pub quant_error: f64,
    pub energy: f64,
    pub control_ns: u128,
    pub trace_ns: u128,
    pub v4_exact: usize,
    pub on_off_exact: usize,
}
type Offset = (Key, u64, usize);
pub struct Reader {
    pub meta: Manifest,
    file: fs::File,
    pub positions: BTreeMap<Key, (u64, usize)>,
}
impl Reader {
    pub fn open(dir: &Path) -> Fallible<Self> {
        let meta: Manifest = policy::read(&dir.join("manifest.json"))?;
        let idx = fs::read(dir.join("index.json"))?;
        let path = dir.join("events.jsonl");
        let file = fs::File::open(&path)?;
        if meta.schema != SCHEMA
            || meta.version != meta.policy.model
            || hash(&serde_json::to_vec(&meta.policy)?) != meta.policy_sha256
            || idx.len() as u64 != meta.index_bytes
            || hash(&idx) != meta.index_sha256
            || hash(&fs::read(&path)?) != meta.events_sha256
            || file.metadata()?.len() != meta.bytes
        {
            return Err("snapshot integrity mismatch".into());
        }
        let rows: Vec<Offset> = serde_json::from_slice(&idx)?;
        let mut positions = BTreeMap::new();
        let mut offset = 0;
        for (k, start, len) in rows {
            if offset != start || len == 0 || positions.insert(k, (start, len)).is_some() {
                return Err("noncanonical index".into());
            }
            offset = offset.checked_add(len as u64 + 1).ok_or("index overflow")?;
        }
        if positions.len() != meta.events || offset != meta.bytes {
            return Err("incomplete snapshot".into());
        }
        Ok(Self {
            meta,
            file,
            positions,
        })
    }
    pub fn get(&mut self, q: Key) -> Fallible<Event> {
        let &(start, len) = self
            .positions
            .get(&q)
            .ok_or("input not present in this version")?;
        self.file.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0; len];
        self.file.read_exact(&mut buf)?;
        let event: Event = serde_json::from_slice(&buf)?;
        if event.schema != SCHEMA
            || event.version != self.meta.version
            || event.input != q
            || event.action.steps.is_empty()
            || !matches!(event.action.steps[0].role, Role::First)
            || event.action.steps[0].frame.state.channels.codes.len() != 32
        {
            return Err("event/version mismatch".into());
        }
        Ok(event)
    }
}

pub fn retained(events: &[Event]) -> BTreeSet<usize> {
    let mut ids: Vec<_> = (0..events.len()).collect();
    let mut rng = SplitMix64::new(921);
    shuffle(&mut ids, &mut rng);
    ids.sort_by_key(|&i| std::cmp::Reverse(events[i].priority()));
    ids.truncate(events.len() / 4);
    ids.into_iter().collect()
}
pub fn save_snapshot(
    parent: &Path,
    run: &Path,
    baseline: &Path,
    out: &Path,
    seed: &str,
    arm: &str,
) -> Fallible<()> {
    if !["11", "23", "37"].contains(&seed) || !eval::ARMS.contains(&arm) {
        return Err("unknown baseline".into());
    }
    if out.exists() {
        return Err("destination must be new".into());
    }
    let parent_path = parent.join(seed).join("judges/gate.ckpt");
    let dir = run.join(seed);
    let src = if arm == "parent" {
        parent_path.clone()
    } else {
        dir.join(format!("{arm}.ckpt"))
    };
    let config = dir.join(format!("{arm}.policy.json"));
    let (t, p) = policy::load_pair(src.to_str().unwrap(), config.to_str().unwrap())?;
    let old_fp = fingerprint(&t);
    let mut events = vec![];
    let mut frames = 0;
    let mut error = 0.;
    let mut energy = 0.;
    let mut control_ns = 0;
    let mut trace_ns = 0;
    let mut keys = BTreeSet::new();
    for part in eval::PARTS {
        let items = eval::cases(part)?;
        let mut decisions = vec![];
        for (j, x) in items.iter().enumerate() {
            let q = Task::from(x);
            if !keys.insert(key(q)) {
                return Err("duplicate task".into());
            }
            let observe = || capture(t.model(), &p, q);
            let plain = || p.solve(t.model(), q);
            // Alternate order to reduce asymmetric warm-up effects.
            let start = Instant::now();
            let (bare, (a, mut e, err, signal)) = if j % 2 == 0 {
                let bare = plain()?;
                control_ns += start.elapsed().as_nanos();
                let start = Instant::now();
                let recorded = observe()?;
                trace_ns += start.elapsed().as_nanos();
                (bare, recorded)
            } else {
                let recorded = observe()?;
                trace_ns += start.elapsed().as_nanos();
                let start = Instant::now();
                let bare = plain()?;
                control_ns += start.elapsed().as_nanos();
                (bare, recorded)
            };
            if serde_json::to_vec(&bare)? != serde_json::to_vec(&a)? {
                return Err("tap changed action".into());
            }
            frames += e.action.steps.len();
            error += err;
            energy += signal;
            e.part = part.into();
            e.ordinal = events.len() + decisions.len();
            decisions.push((a, e));
        }
        // Compare to V4 after every live decision for the split has finished.
        let archived: serde_json::Value =
            policy::read(&baseline.join(seed).join(format!("{arm}-{part}.json")))?;
        let records = archived["records"]
            .as_array()
            .ok_or("missing original records")?;
        if archived["model"] != old_fp || decisions.len() != records.len() {
            return Err("baseline mismatch".into());
        }
        for (((a, mut e), x), stored) in decisions.into_iter().zip(&items).zip(records) {
            if stored["item"] != json!(x) || stored["attempt"] != json!(a) {
                return Err(format!("{seed}/{arm}/{part} diverged at {}", e.ordinal).into());
            }
            e.attach(x.answer, "v4.arithmetic_environment")?;
            events.push(e);
        }
    }
    if old_fp != fingerprint(&t) {
        return Err("model changed during capture".into());
    }
    let retained = retained(&events);
    let mut payload = Vec::new();
    let mut index: Vec<Offset> = vec![];
    for (i, e) in events.iter_mut().enumerate() {
        if !retained.contains(&i) {
            e.discard_detail();
        }
        let start = payload.len();
        serde_json::to_writer(&mut payload, e)?;
        index.push((e.input, start as u64, payload.len() - start));
        payload.push(b'\n');
    }
    let idx = serde_json::to_vec(&index)?;
    let manifest = Manifest {
        schema: SCHEMA,
        seed: seed.into(),
        arm: arm.into(),
        version: old_fp,
        parent: if arm == "parent" {
            None
        } else {
            Some(fingerprint(&load(parent_path.to_str().unwrap())?))
        },
        checkpoint_sha256: hash(&fs::read(src)?),
        policy_sha256: hash(&fs::read(config)?),
        policy: p,
        events_sha256: hash(&payload),
        index_sha256: hash(&idx),
        events: events.len(),
        frames,
        rich: retained.len(),
        bytes: payload.len() as u64,
        index_bytes: idx.len() as u64,
        quant_error: error,
        energy,
        control_ns,
        trace_ns,
        v4_exact: events.len(),
        on_off_exact: events.len(),
    };
    fs::create_dir(out)?;
    fs::write(out.join("events.jsonl"), payload)?;
    fs::write(out.join("index.json"), idx)?;
    write_file(out, "manifest.json", &manifest)?;
    println!(
        "{}",
        json!({"seed":seed,"arm":arm,"verified":events.len(),"frames":frames,"rich":retained.len()})
    );
    Ok(())
}
