//! Offline history-only inference, single-window latency and paired scoring.
use super::*;
use crate::{metrics::Pair, study::Frozen};
use cra_general::multimodal::waveform::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    history: Vec<Vec<f64>>,
    #[serde(default)]
    route: Route,
    #[serde(default)]
    bundle_sha256: Option<String>,
}
impl Query {
    fn checked(&self) -> Any<History> {
        if self.history.len() != CHANNELS || self.history.iter().any(|v| v.len() != HISTORY) {
            return Err(
                "expected history[9][50] in Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2 order".into(),
            );
        }
        Ok(History::new(&self.history.concat())?)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    frames: Vec<[f64; CHANNELS]>,
    #[serde(default)]
    reset: bool,
    #[serde(default)]
    route: Route,
    #[serde(default)]
    bundle_sha256: Option<String>,
}
fn check_digest(f: &Frozen, expected: Option<&str>) -> Any<()> {
    if expected.is_some_and(|s| s != f.sha256) {
        return Err("requested bundle digest differs".into());
    }
    Ok(())
}
fn forecast(bundle: &str, bank: &ForecastBank<'_>, h: &History, route: Route) -> Any<Value> {
    let mut bands = vec![];
    for (band, p) in Band::ALL.into_iter().zip(bank.predict(h, route)?) {
        bands.push(json!({"band":band,"hz":band.hz(),"decision":p.decision,
            "samples":p.physical().chunks_exact(HORIZON).collect::<Vec<_>>() }));
    }
    Ok(
        json!({"bundle_sha256":bundle,"channels":ELECTRODES,"sampling_hz":SAMPLE_RATE,
        "first_offset":1,"horizon":HORIZON,"prefix":PREFIX,"units":"uV","bands":bands}),
    )
}
fn serve(input: &str, mut next: impl FnMut(&str) -> Any<Value>) -> Any<()> {
    let reader: Box<dyn BufRead> = if input == "-" {
        Box::new(io::stdin().lock())
    } else {
        Box::new(BufReader::new(fs::File::open(input)?))
    };
    let mut out = io::stdout().lock();
    for line in reader.lines() {
        writeln!(out, "{}", next(&line?)?)?;
        out.flush()?;
    }
    Ok(())
}

/// Independent windows. No state is shared between JSON lines.
pub fn predict(folder: &Path, input: &str) -> Any<()> {
    let f = Frozen::open(folder)?;
    let bank = ForecastBank::new(&f.models)?;
    serve(input, |line| {
        let q: Query = serde_json::from_str(line)?;
        check_digest(&f, q.bundle_sha256.as_deref())?;
        forecast(&f.sha256, &bank, &q.checked()?, q.route)
    })
}

/// Chronological input. One reply per block at its final observation.
/// Use a fresh process or reset on the first block of every new recording.
pub fn feed(folder: &Path, input: &str) -> Any<()> {
    let f = Frozen::open(folder)?;
    let bank = ForecastBank::new(&f.models)?;
    let mut buffer = HistoryBuffer::default();
    serve(input, |line| {
        let b: Block = serde_json::from_str(line)?;
        check_digest(&f, b.bundle_sha256.as_deref())?;
        if b.frames.len() > HISTORY {
            return Err("expected at most 50 frames per block".into());
        }
        if b.reset {
            buffer.reset();
        }
        buffer.extend(&b.frames)?;
        match buffer.history() {
            Some(h) => forecast(&f.sha256, &bank, &h, b.route),
            None => Ok(json!({"bundle_sha256":f.sha256,"needed":buffer.needed()})),
        }
    })
}

#[derive(Default)]
struct Accum {
    physical: Pair,
    standard: Pair,
    opened: usize,
    weight: f64,
    sha: Sha256,
}
impl Accum {
    fn add(&mut self, y: &Reference, z: &[f64], p: &Forecast) {
        self.physical.update(p.physical(), y.samples());
        self.standard.update(p.standardized(), z);
        self.opened += usize::from(p.decision.opened);
        self.weight += p.decision.weight;
        hash_values(&mut self.sha, p.physical());
    }
}
fn hash_values(h: &mut Sha256, values: &[f64]) {
    for v in values {
        h.update(v.to_le_bytes());
    }
}
fn cohort(tag: &str) -> Any<bool> {
    match tag {
        "benchmark" => Ok(false),
        "beta" => Ok(true),
        _ => Err("unknown waveform cohort".into()),
    }
}
pub fn route(key: &str) -> Any<Route> {
    Ok(match key {
        "auto" => Route::Auto,
        "main" => Route::Main,
        "linear" => Route::Linear,
        "always" => Route::Always,
        _ => return Err("unknown route".into()),
    })
}

fn candidates(f: &Frozen) -> Vec<Route> {
    let mut routes = vec![Route::Main, Route::Always, Route::Auto];
    if f.header.spec.response_ridge.is_some() {
        routes.insert(0, Route::Linear);
    }
    routes
}

// Supplementary start grid. It never changes the one-origin BETA default,
// source training windows or the phase and classification measurements.
fn beta_origins(samples: usize) -> Any<&'static [usize]> {
    const STARTS: [usize; 10] = [250, 300, 350, 400, 450, 500, 550, 600, 650, 700];
    match samples {
        500 => Ok(&STARTS[..5]),
        750 => Ok(&STARTS),
        _ => Err("unknown BETA recording length".into()),
    }
}

pub fn score(dir: &Path, folder: &Path, tag: &str, people: &str, option: &str) -> Any<()> {
    let f = Frozen::open(folder)?;
    let multi = tag == "beta-multi";
    let beta = multi || cohort(tag)?;
    let list = ids(people, if beta { 70 } else { 35 })?;
    f.header.spec.check_test(&list, beta)?;
    let c = Catalog::new(dir)?;
    if c.sources(&f.header.spec.sources, f.header.spec.input.spatial())?
        .hash
        != f.header.source_sha256
    {
        return Err("source statistics do not match frozen bundle".into());
    }
    let routes = if option == "paired" {
        candidates(&f)
    } else {
        vec![route(option)?]
    };
    println!(
        "{}",
        json!({"mode":"score","cohort":tag,"subjects":list,"routes":routes,
        "spec":f.header.spec,"bundle_sha256":f.sha256,"draw_sha256":f.header.draw_sha256})
    );
    for id in list {
        let record = c.load(id, beta)?;
        let origins = if multi {
            beta_origins(record.samples)?
        } else {
            record.origins()
        };
        let trials = record.trials();
        for m in &f.models {
            let band = m.projection().band();
            let mut rows = routes.iter().map(|_| Accum::default()).collect::<Vec<_>>();
            let mut truth = Sha256::new();
            let now = Instant::now();
            for t in &trials {
                for &at in origins {
                    let h = t.history(at)?;
                    let mut predictions = Vec::with_capacity(routes.len());
                    if option == "paired" {
                        if routes.len() == 4 {
                            predictions.push(m.predict(&h, Route::Linear)?);
                        }
                        predictions.extend(m.ablate(&h)?);
                    } else {
                        predictions.push(m.predict(&h, routes[0])?);
                    }
                    // Scoring-only target construction follows prediction.
                    let y = t.target(band, at)?;
                    let z = m.projection().target(&y)?;
                    hash_values(&mut truth, h.samples());
                    hash_values(&mut truth, y.samples());
                    for (row, pred) in rows.iter_mut().zip(&predictions) {
                        row.add(&y, &z, pred);
                    }
                }
            }
            let fingerprint = format!("{:x}", truth.finalize());
            let count = trials.len() * origins.len();
            let elapsed = now.elapsed().as_secs_f64();
            for (r, acc) in routes.iter().zip(rows) {
                println!(
                    "{}",
                    json!({"subject":id,"band":band,"route":r,"n":count,"origins":origins,
                    "blocks":record.blocks,"samples_sha256":fingerprint,"prediction_sha256":format!("{:x}",acc.sha.finalize()),
                    "opened":acc.opened,"mean_weight":acc.weight/count as f64,"joint_score_seconds":elapsed,
                    "physical9":acc.physical.scores()?,"standardized40":acc.standard.scores()?})
                );
            }
        }
    }
    if Frozen::open(folder)?.sha256 != f.sha256 {
        return Err("bundle changed during evaluation".into());
    }
    Ok(())
}

/// Single-observation CPU cost from raw nine-channel history through all
/// five physical outputs. Excludes file I/O, JSON, target filtering and scoring.
pub fn bench(dir: &Path, folder: &Path, subject: usize, n: usize, independent: bool) -> Any<()> {
    if !(32..=1_000_000).contains(&n) {
        return Err("expected 32..=1000000 benchmark trials".into());
    }
    let f = Frozen::open(folder)?;
    f.header.spec.check_test(&[subject], false)?;
    let data = Catalog::new(dir)?.load(subject, false)?;
    let bank = ForecastBank::new(&f.models)?;
    let trials = data.trials();
    let routes = candidates(&f);
    let mut times = routes
        .iter()
        .map(|_| Vec::with_capacity(n))
        .collect::<Vec<_>>();
    let mut opens = vec![0usize; routes.len()];
    let mut digests = vec![Sha256::new(); routes.len()];
    let mut sample_sha = Sha256::new();
    for i in 0..n + 32 {
        let history = trials[(i * 137) % trials.len()].history(recording::ORIGINS[(i * 7) % 13])?;
        if i >= 32 {
            hash_values(&mut sample_sha, history.samples());
        }
        for j in 0..routes.len() {
            let k = (i + j) % routes.len();
            let start = Instant::now();
            let reports = if independent {
                f.models
                    .iter()
                    .map(|m| m.predict(&history, routes[k]))
                    .collect::<cra_general::Result<Vec<_>>>()?
            } else {
                bank.predict(&history, routes[k])?
            };
            let elapsed = start.elapsed().as_nanos() as u64;
            if i >= 32 {
                times[k].push(elapsed);
                for r in &reports {
                    opens[k] += usize::from(r.decision.opened);
                    hash_values(&mut digests[k], r.physical());
                }
            }
            std::hint::black_box(reports);
        }
    }
    let samples = format!("{:x}", sample_sha.finalize());
    for (i, (mut ns, h)) in times.into_iter().zip(digests).enumerate() {
        ns.sort_unstable();
        println!(
            "{}",
            json!({"route":routes[i],"bundle_sha256":f.sha256,"subject":subject,
            "trials":n,"five_bands":true,"samples_sha256":samples,
            "independent":independent,"shared_response":!independent && bank.shares_response() && routes[i]!=Route::Linear,"prediction_sha256":format!("{:x}",h.finalize()),
            "opened_per_call":opens[i]as f64/n as f64,"p50_us":ns[n.div_ceil(2)-1]as f64/1000.,
            "p95_us":ns[(n*95).div_ceil(100)-1]as f64/1000.,"nanoseconds":ns})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternate_origins_are_waveform_only() {
        for (n, count) in [(500, 5), (750, 10)] {
            let list = beta_origins(n).unwrap();
            assert_eq!(list.len(), count);
            assert!(list.contains(&450));
            assert!(list.windows(2).all(|x| x[0] + HISTORY == x[1]));
            assert!(list.iter().all(|&at| at >= HISTORY && at + HORIZON <= n));
        }
        assert!(beta_origins(749).is_err());
        assert!(cohort("beta-multi").is_err());
    }
    #[test]
    fn blocks_have_strictly_nine_electrodes_and_no_labels() {
        let mut x = json!({"frames":[[1,2,3,4,5,6,7,8,9]],"reset":true});
        assert!(serde_json::from_value::<Block>(x.clone()).is_ok());
        x["future"] = json!([1, 2, 3]);
        assert!(serde_json::from_value::<Block>(x).is_err());
        for n in [0, 8, 10, 50] {
            assert!(serde_json::from_value::<Block>(json!({"frames":[vec![0.;n]]})).is_err());
        }
    }
    #[test]
    fn query_accepts_only_the_observed_rectangle() {
        let good = json!({"history":vec![vec![0.;50];9]});
        let q: Query = serde_json::from_value(good.clone()).unwrap();
        q.checked().unwrap();
        for key in [
            "label",
            "class",
            "subject",
            "next",
            "target",
            "future",
            "stimulus",
            "history_length",
        ] {
            let mut altered = good.clone();
            altered[key] = json!(42);
            assert!(serde_json::from_value::<Query>(altered).is_err());
        }
        for (c, t) in [(1, 450), (9, 51), (10, 45), (9, 49)] {
            let q: Query = serde_json::from_value(json!({"history":vec![vec![0.;t];c]})).unwrap();
            assert!(q.checked().is_err())
        }
    }
}

pub fn stream(dir: &Path, folder: &Path, tag: &str, people: &str, option: &str) -> Any<()> {
    let f = Frozen::open(folder)?;
    let beta = cohort(tag)?;
    let list = ids(people, if beta { 70 } else { 35 })?;
    f.header.spec.check_test(&list, beta)?;
    let c = Catalog::new(dir)?;
    if c.sources(&f.header.spec.sources, f.header.spec.input.spatial())?
        .hash
        != f.header.source_sha256
    {
        return Err("source statistics do not match frozen bundle".into());
    }
    let route = route(option)?;
    let cohort = if beta {
        offline::Cohort::Beta
    } else {
        offline::Cohort::Benchmark
    };
    println!(
        "{}",
        json!({"mode":"stream","cohort":tag,"subjects":list,"route":route,
        "spec":f.header.spec,"bundle_sha256":f.sha256,"draw_sha256":f.header.draw_sha256})
    );
    for id in list {
        let record = c.load(id, beta)?;
        let t = Instant::now();
        let report = offline::evaluate(&f.models, &record.trials(), cohort, route)?;
        println!(
            "{}",
            json!({"subject":id,"evaluation":report,"elapsed_seconds":t.elapsed().as_secs_f64()})
        );
    }
    if Frozen::open(folder)?.sha256 != f.sha256 {
        return Err("bundle changed during evaluation".into());
    }
    Ok(())
}
