//! Small development-only controls separating learned filtering from
//! extrapolation of the observed IIR state under zero future input.
use super::*;
use crate::metrics::Pair;
use cra_general::multimodal::waveform::*;
use serde_json::json;
use std::fs;

fn coast(h: &History, band: Band) -> Vec<f64> {
    let mut y = vec![];
    for input in h.samples().chunks_exact(HISTORY) {
        let mut x = [0.; HISTORY + HORIZON];
        x[..HISTORY].copy_from_slice(input);
        CausalFilter::new(band).apply(&mut x);
        y.extend_from_slice(&x[HISTORY..]);
    }
    y
}

pub fn run(root: &Path, train: &str, dev: &str, dir: &Path) -> Any<()> {
    let catalog = Catalog::new(root)?;
    let train = ids(train, 16)?;
    let val = ids(dev, 16)?;
    if val.iter().any(|i| train.contains(i)) {
        return Err("overlapping source and validation".into());
    }
    let src = catalog.sources(&train, false)?;
    fs::create_dir(dir)?;
    let mut models = vec![];
    for b in Band::ALL {
        let stats = src.for_band(b);
        let p = Projection::fit(&stats)?;
        let mut list = vec![];
        for input in [Input::Filtered, Input::Raw] {
            for ridge in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12] {
                list.push(Temporal::fit(&stats, input, ridge)?);
            }
        }
        let raw = serde_json::to_vec(&(&p, &list))?;
        recording::write_new(&dir.join(format!("band{}.json", b as usize + 1)), &raw)?;
        println!(
            "{}",
            json!({"train":train,"validation":val,"source_sha256":src.hash,
            "checkpoint_sha256":digest(&raw),"band":b})
        );
        models.push((b, p, list));
    }
    for id in val {
        let data = catalog.load(id, false)?;
        let trials = data.trials();
        for (band, p, list) in &models {
            let mut scores = vec![(Pair::default(), Pair::default()); list.len() + 1];
            let mut max_error = 0f64;
            for trial in &trials {
                for &at in data.origins() {
                    let h = trial.history(at)?;
                    let t = trial.target(*band, at)?;
                    let target = p.target(&t)?;
                    for (x, y) in p.reconstruct(&target)?.iter().zip(t.samples()) {
                        max_error = max_error.max((x - y).abs());
                    }
                    for (i, (physical, z)) in scores.iter_mut().enumerate() {
                        let v = if i == list.len() {
                            coast(&h, *band)
                        } else {
                            list[i].predict(&h)?
                        };
                        let projected = p.project_physical(&v)?;
                        physical.update(&v, t.samples());
                        z.update(&projected, &target);
                    }
                }
            }
            for (i, (physical, z)) in scores.iter().enumerate() {
                let row = list.get(i);
                println!(
                    "{}",
                    json!({"subject":id,"band":band,"input":row.map(Temporal::input),
                    "ridge":row.map(Temporal::ridge),"physical9":physical.scores()?,
                    "standardized40":z.scores()?,"max_reconstruction_error":max_error})
                );
            }
        }
    }
    Ok(())
}
