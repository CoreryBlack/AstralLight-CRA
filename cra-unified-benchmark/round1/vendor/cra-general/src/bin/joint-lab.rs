//! Reproducible CPU experiments with the shared multimodal decoder.
#[path = "joint_lab/associations.rs"]
mod associations;
#[path = "joint_lab/binding.rs"]
mod binding;
#[path = "joint_lab/books.rs"]
mod books;
#[path = "joint_lab/data.rs"]
mod data;
#[path = "joint_lab/names.rs"]
mod names;
#[path = "joint_lab/raster.rs"]
mod raster;
#[path = "joint_lab/sky.rs"]
mod sky;
#[path = "joint_lab/study.rs"]
mod study;
#[path = "joint_lab/weather.rs"]
mod weather;
use std::{env, path::Path};
type Any<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Any<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, root, cache] if cmd == "prepare-weather" => {
            weather::prepare(Path::new(root), Path::new(cache))
        }
        [cmd, spec, cache, dir, n, option @ ..] if cmd == "bench" && option.len() <= 1 => {
            study::bench(
                Path::new(spec),
                Path::new(cache),
                Path::new(dir),
                n.parse()?,
                option.first().map(String::as_str),
            )
        }
        [cmd, spec, cache, dir, groups @ ..] if cmd == "complete" && groups.len() <= 1 => {
            study::complete(
                Path::new(spec),
                Path::new(cache),
                Path::new(dir),
                groups.first().map(|s| s.parse()).transpose()?,
            )
        }
        [cmd, spec, dir, n] if cmd == "gallery" => {
            study::gallery(Path::new(spec), Path::new(dir), n.parse()?)
        }
        [cmd, spec, cache, dir, n] if cmd == "sky-gallery" => study::sky_gallery(
            Path::new(spec),
            Path::new(cache),
            Path::new(dir),
            n.parse()?,
        ),
        [cmd, spec, dir, input] if cmd == "infer" => {
            study::infer(Path::new(spec), Path::new(dir), Path::new(input))
        }
        [cmd, spec, cache, dir] if cmd == "replay" => {
            study::replay(Path::new(spec), Path::new(cache), Path::new(dir), None)
        }
        [cmd, spec, cache, dir, mode] if cmd == "replay" => study::replay(
            Path::new(spec),
            Path::new(cache),
            Path::new(dir),
            Some(mode),
        ),
        [cmd, spec, cache] if cmd == "run" => study::run(Path::new(spec), Path::new(cache), None),
        [cmd, spec, cache, save] if cmd == "run" => {
            study::run(Path::new(spec), Path::new(cache), Some(Path::new(save)))
        }
        _ => Err(USAGE.into()),
    }
}

const USAGE: &str = "usage: joint-lab
  prepare-weather ABDM NEW_FILE
  run STUDIES CACHE [NEW_DIR]
  replay STUDIES CACHE WEIGHTS [inverse-off|inverse-full|inverse-always|inverse-mix|inverse-mix-full|inverse-cache|inverse-cascade|concept-on|concept-off|cost=N|counts-off|suffix-off|spans-off|groups-off|roles-off|full-depth|flex-on|flex-off|prior-on|prior-off|supported-on|supported-off][,cost=N]
  infer STUDIES WEIGHTS REQUEST_JSON_OR_DASH
  complete STUDIES CACHE WEIGHTS [MAX_GROUPS]
  bench STUDIES CACHE WEIGHTS TRIALS [eager|indexed|single]
  gallery STUDIES WEIGHTS SAMPLES_PER_CLASS
  sky-gallery STUDIES CACHE WEIGHTS SAMPLES_PER_CLASS";
