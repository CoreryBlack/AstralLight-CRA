//! Fresh frozen parameters, paired histories and read-only causal controls.
#[path = "unit_interaction/language.rs"]
mod language;
#[path = "unit_interaction/vectors.rs"]
mod vectors;
use cra_general::core::evolution::ReadMode;
use serde_json::{Value, json};

/// Score selection and the actual readout separately. The conjunction
/// tells us how often the chosen path succeeded all the way to the output.
#[derive(Default)]
struct Score {
    n: usize,
    depth: usize,
    route: usize,
    correct: usize,
    both: usize,
}

impl Score {
    fn record(
        &mut self,
        path: Option<&cra_general::core::evolution::Circuit>,
        expected: &[u64],
        correct: bool,
    ) {
        let route = path.is_some_and(|p| {
            p.firings
                .iter()
                .map(|f| f.unit)
                .eq(expected.iter().copied())
        });
        self.n += 1;
        self.depth += usize::from(path.is_some_and(|p| p.firings.len() == expected.len()));
        self.route += usize::from(route);
        self.correct += usize::from(correct);
        self.both += usize::from(route && correct);
    }

    fn counts(&self) -> Value {
        json!({"n":self.n,"depth":self.depth,"route":self.route,"correct":self.correct,"both":self.both})
    }
}

const REVIEW_MODES: &[(&str, ReadMode)] = &[
    ("full", ReadMode::Full),
    ("no_recall", ReadMode::NoRecall),
    ("unchecked", ReadMode::UncheckedRecall),
];
const MODES: &[(&str, ReadMode)] = &[
    ("full", ReadMode::Full),
    ("no_context", ReadMode::NoContext),
    ("presence", ReadMode::PresenceOnly),
    ("key_only", ReadMode::KeyOnly),
    ("no_relay", ReadMode::NoRelay),
    ("value_only", ReadMode::ValueOnly),
    ("no_links", ReadMode::NoLinks),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = std::env::args().nth(1);
    let review = arg.as_deref() == Some("--recall");
    let dev = match arg.as_deref() {
        None | Some("--recall") => false,
        Some("--dev") => true,
        _ => return Err("usage: unit_interaction [--dev|--recall]".into()),
    };
    let seeds: &[u64] = if dev {
        &[73]
    } else if review {
        &[101, 211, 307, 401, 503, 601, 709, 811, 907, 1009]
    } else {
        &[101, 211, 307, 401, 503]
    };
    let mut runs = vec![];
    let mut tokens = vec![];
    for &seed in seeds {
        use vectors::World::*;
        for alphabet in 0..if dev { 1 } else { 8 } {
            tokens.extend(language::run(
                seed,
                alphabet,
                if review { REVIEW_MODES } else { MODES },
            )?);
        }
        let base = vectors::teach(seed)?;
        if review {
            for invert in [false, true] {
                runs.push(vectors::review::run(&base, seed, invert)?);
            }
            continue;
        }
        for world in [CueOrder, Sign, PrefixOrder, Band] {
            for invert in [false, true] {
                runs.push(vectors::run(&base, seed, world, invert)?);
            }
        }
    }
    let schema = if review {
        "cra-native-evolution-v4"
    } else {
        "cra-native-evolution-v3"
    };
    let data = json!({"schema":schema,"development":dev,"vectors":runs,"tokens":tokens});
    serde_json::to_writer_pretty(std::io::stdout().lock(), &data)?;
    println!();
    Ok(())
}
