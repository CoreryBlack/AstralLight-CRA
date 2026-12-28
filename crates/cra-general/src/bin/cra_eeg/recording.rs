//! Explicit, identity-checked experimental data. No directory scanning.
//! Only Benchmark subjects can be admitted to the training side.
use super::*;
use cra_general::multimodal::waveform::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const RECORDS: &str = "56ec2b48fb910ce6d11cd74819ac4b91263b7db463d31bb83d8712802a1c19e6";
pub const ORIGINS: [usize; 13] = [
    500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050, 1100,
];
fn version(spatial: bool) -> u32 {
    if spatial { 2 } else { 1 }
}

#[derive(Deserialize)]
struct Manifest {
    records: BTreeMap<String, Entry>,
}
#[derive(Deserialize)]
struct Entry {
    sha256: String,
    shape: [usize; 4],
}
pub struct Catalog {
    root: PathBuf,
    files: Manifest,
}
pub struct Recording {
    raw: Vec<f64>,
    pub blocks: usize,
    pub samples: usize,
    pub beta: bool,
}
impl Recording {
    pub fn trials(&self) -> Vec<Trial<'_>> {
        self.raw
            .chunks_exact(CHANNELS * self.samples)
            .map(|d| Trial::new(d).unwrap())
            .collect()
    }
    pub fn origins(&self) -> &'static [usize] {
        if self.beta { &[450] } else { &ORIGINS }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statistics {
    version: u32,
    subject: usize,
    recording: String,
    origins: Vec<usize>,
    pub bands: Vec<SubjectStatistics>,
}
pub struct Sources {
    pub people: Vec<Statistics>,
    pub hash: String,
}
impl Sources {
    pub fn for_band(&self, b: Band) -> Vec<&SubjectStatistics> {
        self.people.iter().map(|r| &r.bands[b as usize]).collect()
    }
}

pub fn ids(s: &str, max: usize) -> Any<Vec<usize>> {
    let mut out = vec![];
    for item in s.split(',') {
        let (x, y) = item.split_once('-').unwrap_or((item, item));
        let (a, b) = (x.parse::<usize>()?, y.parse::<usize>()?);
        if a == 0 || a > b || b > max {
            return Err("invalid subject range".into());
        }
        out.extend(a..=b)
    }
    check_unique(&out, max)?;
    Ok(out)
}
pub fn check_unique(list: &[usize], max: usize) -> Any<()> {
    if list.is_empty()
        || list.iter().any(|&i| i == 0 || i > max)
        || list.iter().collect::<BTreeSet<_>>().len() != list.len()
    {
        return Err("expected nonempty set of valid subject identifiers".into());
    }
    Ok(())
}
pub fn write_new(path: &Path, raw: &[u8]) -> Any<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(raw)?;
    f.sync_all()?;
    Ok(())
}
fn name(i: usize, beta: bool) -> String {
    format!("{}-{i:02}.eeg", if beta { "beta" } else { "benchmark" })
}

impl Catalog {
    pub fn new(dir: &Path) -> Any<Self> {
        let raw = fs::read(dir.join("both-1-all.json"))?;
        if digest(&raw) != RECORDS {
            return Err("unexpected record manifest, see prepare.py".into());
        }
        Ok(Self {
            root: dir.into(),
            files: serde_json::from_slice(&raw)?,
        })
    }
    pub fn load(&self, id: usize, beta: bool) -> Any<Recording> {
        let name = name(id, beta);
        let f = self
            .files
            .records
            .get(&name)
            .ok_or("unknown EEG recording")?;
        let raw = fs::read(self.root.join(name))?;
        let [classes, blocks, channels, samples] = f.shape;
        if digest(&raw) != f.sha256
            || classes != COORDINATES
            || channels != CHANNELS
            || raw.len() != 28 + classes * blocks * channels * samples * 8
            || &raw[..8] != b"CRAEG001"
            || raw[8..28]
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()) as usize)
                .ne([usize::from(beta), id, blocks, samples, SAMPLE_RATE])
        {
            return Err("unexpected EEG identity, dimensions or SHA-256".into());
        }
        let raw = raw[28..]
            .chunks_exact(8)
            .map(|x| f64::from_le_bytes(x.try_into().unwrap()))
            .collect();
        Ok(Recording {
            raw,
            blocks,
            samples,
            beta,
        })
    }
    fn cached(&self, i: usize, spatial: bool) -> PathBuf {
        self.root
            .join(format!("moments-{}/{i:02}.json", version(spatial)))
    }
    fn read(&self, i: usize, spatial: bool) -> Any<(Statistics, String)> {
        let raw = fs::read(self.cached(i, spatial))?;
        let s: Statistics = serde_json::from_slice(&raw)?;
        if s.subject != i
            || s.version != version(spatial)
            || s.origins != ORIGINS
            || s.recording
                != self
                    .files
                    .records
                    .get(&name(i, false))
                    .ok_or("source must be Benchmark")?
                    .sha256
            || s.bands.iter().map(SubjectStatistics::band).ne(Band::ALL)
            || s.bands
                .iter()
                .any(|b| b.windows() != 40 * 6 * ORIGINS.len())
        {
            return Err("inconsistent subject statistics".into());
        }
        Ok((s, digest(&raw)))
    }
    pub fn sources(&self, list: &[usize], spatial: bool) -> Any<Sources> {
        check_unique(list, 35)?;
        let mut people = Vec::new();
        let mut hashes = String::new();
        for &i in list {
            let (s, h) = self.read(i, spatial)?;
            people.push(s);
            hashes.push_str(&h);
        }
        Ok(Sources {
            people,
            hash: digest(hashes.as_bytes()),
        })
    }
    pub fn prepare(&self, list: &[usize], spatial: bool) -> Any<()> {
        check_unique(list, 35)?;
        for &id in list {
            let now = Instant::now();
            let path = self.cached(id, spatial);
            let cached = path.is_file();
            if !cached {
                let x = self.load(id, false)?;
                let trials = x.trials();
                let src = Source::new(&trials, &ORIGINS)?;
                let bands = Band::ALL
                    .into_iter()
                    .map(|b| {
                        if spatial {
                            src.spatial_statistics(b)
                        } else {
                            src.statistics(b)
                        }
                    })
                    .collect::<cra_general::Result<_>>()?;
                let s = Statistics {
                    version: version(spatial),
                    subject: id,
                    recording: self.files.records[&name(id, false)].sha256.clone(),
                    origins: ORIGINS.to_vec(),
                    bands,
                };
                fs::create_dir_all(path.parent().unwrap())?;
                write_new(&path, &serde_json::to_vec(&s)?)?;
            }
            let (_, hash) = self.read(id, spatial)?;
            println!(
                "{}",
                serde_json::json!({"subject":id,"cached":cached,"stats_sha256":hash,
                "version":version(spatial),"seconds":now.elapsed().as_secs_f64()})
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn subjects_are_unique_and_numbers_bounded() {
        assert_eq!(ids("1-3,5", 35).unwrap(), [1, 2, 3, 5]);
        for t in ["", "0", "2-1", "1-35,1", "1-36", "1-3,2-4", "1-,4"] {
            assert!(ids(t, 35).is_err());
        }
    }
}
