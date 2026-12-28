//! Offline experiments and label-free waveform forecasts.
#[path = "cra_eeg/infer.rs"]
mod infer;
#[path = "cra_eeg/linear.rs"]
mod linear;
#[path = "cra_eeg/metrics.rs"]
mod metrics;
#[path = "cra_eeg/recording.rs"]
mod recording;
#[path = "cra_eeg/study.rs"]
mod study;

use recording::{Catalog, ids};
use sha2::{Digest, Sha256};
use std::{env, path::Path};

type Any<T> = Result<T, Box<dyn std::error::Error>>;
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn main() -> Any<()> {
    match env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [op,root,dir,cohort,list,route] if op=="stream"=>infer::stream(Path::new(root),Path::new(dir),cohort,list,route),
        [op,root,dir,output,target,cost] if op=="calibrate"=>study::calibrate(Path::new(root),Path::new(dir),Path::new(output),target,cost.parse()?),
        [op,dir,file] if op=="predict"=>infer::predict(Path::new(dir),file),
        [op,dir,file] if op=="feed"=>infer::feed(Path::new(dir),file),
        [op,root,dir,cohort,list,route] if op=="score"=>infer::score(Path::new(root),Path::new(dir),cohort,list,route),
        [op,root,dir,id,n] if op=="bench" || op=="bench-independent"=>infer::bench(Path::new(root),Path::new(dir),id.parse()?,n.parse()?,op=="bench-independent"),
        [op, root, spec, dir] if op == "train" => {
            study::train(Path::new(root), Path::new(spec), Path::new(dir))
        }
        [op, root, train, val, dir] if op == "linear" => {
            linear::run(Path::new(root), train, val, Path::new(dir))
        }
        [op, root, list] if op=="prepare" || op=="prepare-spatial" => {
            Catalog::new(Path::new(root))?.prepare(&ids(list, 35)?,op=="prepare-spatial")
        }
        _ => Err("cra-eeg prepare|prepare-spatial DATA 1-6 | linear DATA 1-6 7-8 OUT | train DATA STUDY OUT | predict|feed BUNDLE REQUEST_OR_DASH | stream DATA BUNDLE benchmark|beta SUBJECTS ROUTE | score DATA BUNDLE benchmark|beta|beta-multi SUBJECTS linear|main|auto|always|paired | bench|bench-independent DATA BUNDLE SUBJECT N | calibrate DATA BUNDLE OUT projection|dual|physical COST".into()),
    }
}
