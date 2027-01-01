//! Run a saved model on caller-supplied input. Training corpora, image
//! labels, answer dictionaries and evaluation pools are never loaded.
use super::*;
use crate::{
    data::{encode_fashion, encode_weather},
    weather,
};
use cra_general::multimodal::PreparedDecoder;
use std::io::Read;
use std::path::PathBuf;

#[derive(Deserialize, Default, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Route {
    #[default]
    Auto,
    Off,
    Always,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Encoding {
    Jpeg,
    Gray28,
    Rgb64x32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Image {
    format: Encoding,
    path: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    study: String,
    arm: String,
    seed: u64,
    #[serde(default)]
    checkpoint_sha256: Option<String>,
    #[serde(default)]
    images: Vec<Image>,
    #[serde(default)]
    route: Route,
    #[serde(default)]
    flexible_spans: Option<bool>,
    #[serde(default)]
    role_prior: Option<bool>,
    #[serde(default)]
    supported_routes: Option<bool>,
    #[serde(default)]
    record_pairs: Option<bool>,
    #[serde(default)]
    role_renaming: Option<bool>,
    #[serde(default)]
    anonymous_chains: Option<bool>,
    #[serde(default)]
    feedback: Option<bool>,
    #[serde(default)]
    eager_prefill: bool,
    #[serde(default)]
    index_roles: bool,
    #[serde(default)]
    precompute_reads: bool,
    prompt: String,
    max_bytes: usize,
    #[serde(default)]
    stop_on_newline: bool,
    #[serde(default)]
    temperature: f64,
    #[serde(default)]
    sample_seed: u64,
    #[serde(default)]
    image_output: bool,
    #[serde(default)]
    rgb_output: bool,
}

impl Request {
    fn identity(&self) -> impl PartialEq + '_ {
        (
            &self.study,
            &self.arm,
            self.seed,
            self.flexible_spans,
            self.role_prior,
            self.supported_routes,
            self.record_pairs,
            self.role_renaming,
            self.anonymous_chains,
            self.index_roles,
            self.precompute_reads,
        )
    }
}

fn input_images(req: &Request, world: &World, base: &Path, context: usize) -> Any<Vec<f64>> {
    let mut patches = vec![];
    for source in &req.images {
        let count = match source.format {
            Encoding::Gray28 => world.fashion_layout.tokens(),
            _ => world.weather_tokens,
        };
        if patches.len() / world.patch_width() + count >= context {
            return Err("image prefix exceeds context".into());
        }
        let path = base.join(&source.path);
        let file = fs::File::open(path)?;
        if !file.metadata()?.is_file() {
            return Err("image must be a regular file".into());
        }
        let mut bytes = Vec::new();
        const LIMIT: usize = 32 * 1024 * 1024;
        file.take((LIMIT + 1) as u64).read_to_end(&mut bytes)?;
        if bytes.len() > LIMIT {
            return Err("image file exceeds 32 MiB".into());
        }
        match source.format {
            Encoding::Gray28 => encode_fashion(&bytes, world, None, &mut patches)?,
            Encoding::Jpeg => {
                encode_weather(&weather::decode(&bytes)?, world, false, &mut patches)?
            }
            Encoding::Rgb64x32 => encode_weather(&bytes, world, false, &mut patches)?,
        }
    }
    Ok(patches)
}

fn generate(view: &PreparedDecoder<'_>, req: &Request, patches: &[f64]) -> Any<Value> {
    let model = view.decoder();
    let (&mut_byte, prefix) = req
        .prompt
        .as_bytes()
        .split_last()
        .ok_or("prompt cannot be empty")?;
    let mut byte = mut_byte;
    let width = model.config().patch_width;
    let rows = patches.len() / width;
    if patches.len() % width != 0
        || req.max_bytes == 0
        || (rows + prefix.len()).saturating_add(req.max_bytes) > model.config().context
    {
        return Err("invalid output budget or context exceeded".into());
    }
    let mut state = match req.route {
        Route::Off
            if model.config().mixer.workspace().is_some() || model.inverse_mode().is_some() =>
        {
            view.routed_session(Policy::Off)?
        }
        Route::Always => view.routed_session(Policy::Always)?,
        _ => view.session(),
    };
    if req.temperature != 0. && !(0.01..=4.).contains(&req.temperature) {
        return Err("temperature must be zero or in [0.01,4]".into());
    }
    let mut rng = SplitMix64::new(req.sample_seed);
    let mut output = Vec::new();
    let mut actions = Vec::new();
    if req.eager_prefill {
        state.prefill_eager(patches, prefix)?;
    } else {
        state.prefill(patches, prefix)?;
    }
    let mut peak = state.cached_bytes();
    for _ in 0..req.max_bytes {
        let scores = if !output.is_empty() && req.feedback.unwrap_or(true) {
            state.feedback(byte)?
        } else {
            state.byte(byte)?
        };
        byte = super::gallery::sample(&scores, req.temperature, &mut rng);
        let peak_score = scores[winner(&scores) as usize];
        let z = scores.iter().map(|v| (v - peak_score).exp()).sum::<f64>();
        let decision = state.decision();
        peak = peak.max(state.cached_bytes());
        actions.push(json!({"byte":byte,"probability":(scores[byte as usize]-peak_score).exp()/z,"expected_gain":decision.and_then(|d|d.expected_gain),
            "inverse":state.inverse_read(),"continuation":decision.and_then(|d|d.continuation),"verified_gain":decision.and_then(|d|d.verified_gain),"slots":decision.map_or(0,|d|d.slot_count),
            "role_gain":decision.and_then(|d|d.role_gain),"ambiguous":decision.is_some_and(|d| d.ambiguous),"renamed":decision.is_some_and(|d|d.renamed),"transferred":decision.is_some_and(|d| d.transferred),
            "reads":decision.map_or(0,|d|d.reads),"suffix":state.suffix_read(),"segments":decision.map_or(0,|d|d.segments),"regrouped":decision.is_some_and(|d| d.regrouped),"selected_links":decision.map_or(0,|d|d.selected_links),"bridge_queries":decision.map_or(0,|d|d.intermediate),
            "segment_cache_bytes":decision.map_or(0,|d|d.segment_cache_bytes),"writes":decision.map_or(0,|d|d.slot_writes),"concept":decision.and_then(|d|d.concept),"merged":decision.is_some_and(|d|d.merged)}));
        if req.precompute_reads {
            actions.last_mut().unwrap()["precomputed_links"] =
                json!(decision.map_or(0, |d| d.precomputed_links));
        }
        output.push(byte);
        if req.stop_on_newline && byte == b'\n' {
            break;
        }
    }
    Ok(
        json!({"study":req.study,"arm":req.arm,"seed":req.seed,"patches":rows,"prompt_bytes":req.prompt.len(), "flexible_spans":model.flexible_spans(),"anonymous_chains":model.anonymous_chains(),"role_renaming":model.role_renaming(),"role_prior":model.role_prior(),"supported_routes":model.supported_routes(),
        "bytes":output,"utf8":std::str::from_utf8(&output).ok(),"decisions":actions,
        "feedback_count":state.feedback_count(),"deferred_rows":state.deferred_rows(),"peak_live_cache_bytes":peak}),
    )
}

// An array is an ordered stream of independent requests. Reuse weights
// across adjacent calls, never caches, previous outputs or RNG state.
pub fn infer(spec: &Path, dir: &Path, request: &Path) -> Any<()> {
    let data: Value = if request == Path::new("-") {
        serde_json::from_reader(std::io::stdin().lock())?
    } else {
        serde_json::from_slice(&fs::read(request)?)?
    };
    let requests: Vec<Request> = if data.is_array() {
        serde_json::from_value(data)?
    } else {
        vec![serde_json::from_value(data)?]
    };
    if requests.is_empty() {
        return Err("empty request array".into());
    }
    let base = request.parent().unwrap_or(Path::new("."));
    let studies = load_studies(spec)?;
    for batch in requests.chunk_by(|a, b| a.identity() == b.identity()) {
        let req = &batch[0];
        let s = studies
            .iter()
            .find(|s| s.id == req.study)
            .ok_or("unknown study")?;
        if !s.seeds.contains(&req.seed) {
            return Err("unknown seed".into());
        }
        let arm = s
            .arms
            .iter()
            .find(|x| x.name == req.arm)
            .ok_or("unknown arm")?;
        let (mut model, sha) = restore(s, arm, req.seed, dir)?;
        if let Some(flexible) = req.flexible_spans {
            model = model.with_flexible_spans(flexible)?;
        }
        if let Some(prior) = req.role_prior {
            model = model.with_role_prior(prior)?;
        }
        if let Some(on) = req.supported_routes {
            model = model.with_supported_routes(on)?;
        }
        if let Some(on) = req.record_pairs {
            model = model.with_record_pairs(on)?;
        }
        if let Some(enable) = req.role_renaming {
            model = model.with_role_renaming(enable)?;
        }
        if let Some(enable) = req.anonymous_chains {
            model = model.with_anonymous_chains(enable)?;
        }
        let view = if req.precompute_reads {
            model.prepare_single_reads()?
        } else {
            model.prepare_inference(req.index_roles)?
        };
        for req in batch {
            if req.checkpoint_sha256.as_ref().is_some_and(|x| x != &sha) {
                return Err("checkpoint hash mismatch".into());
            }
            let mut result = answer(&view, req, &s.world, base)?;
            if req.record_pairs.is_some() {
                result["record_pairs"] = json!(model.record_pairs());
            }
            if req.index_roles || req.precompute_reads {
                result["role_index_bytes"] = json!(view.role_bytes());
            }
            if req.precompute_reads {
                result["single_read_bytes"] = json!(view.single_read_bytes());
            }
            result["checkpoint_sha256"] = json!(sha);
            println!("{result}");
        }
    }
    Ok(())
}

fn answer(view: &PreparedDecoder<'_>, req: &Request, world: &World, base: &Path) -> Any<Value> {
    let model = view.decoder();
    let patches = input_images(req, world, base, model.config().context)?;
    if req.image_output
        && (!world.tasks.contains(&Kind::Draw)
            || req.max_bytes != world.raster.codes()
            || req.stop_on_newline)
    {
        return Err(
            "image output requires a draw model, exact code count and no early stop".into(),
        );
    }
    if req.rgb_output
        && (req.image_output
            || !world.tasks.contains(&Kind::Sky)
            || req.max_bytes != crate::sky::AREA
            || req.stop_on_newline)
    {
        return Err("RGB output requires a sky model, exact code count, no early stop and no grayscale output".into());
    }
    let mut result = generate(view, req, &patches)?;
    if req.rgb_output {
        let bytes: Vec<u8> = serde_json::from_value(result["bytes"].clone())?;
        let pixels = crate::sky::unpack(bytes.as_slice().try_into()?);
        result["image"] = json!({"width":crate::sky::WIDTH,"height":crate::sky::HEIGHT,"format":"rgb8","pixels":pixels.as_slice()});
    }
    if req.image_output {
        let bytes: Vec<u8> = serde_json::from_value(result["bytes"].clone())?;
        let (pixels, invalid) = world.raster.unpack(&bytes);
        result["image"] = json!({"width":14,"height":14,"invalid_bytes":invalid,
           "format":"gray8","pixels":pixels.iter().map(|&x|85*x).collect::<Vec<_>>()});
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_uses_the_same_unrestricted_head_and_never_consumes_targets() -> Any<()> {
        let model = Decoder::new(
            Config {
                mixer: Mixer::Dual {
                    groups: 2,
                    slots: 2,
                },
                width: 8,
                ff: 16,
                layers: 2,
                patch_width: PATCH,
                context: 12,
            },
            11,
        )?;
        let mut req: Request = serde_json::from_value(
            json!({"study":"a","seed":11,"arm":"b","prompt":"图?","route":"always","max_bytes":5}),
        )?;
        let mut session = model.routed_session(Policy::Always)?;
        let raw = [0.1; PATCH];
        session.prefill_patch(&raw)?;
        for &c in "图".as_bytes() {
            session.prefill_byte(c)?;
        }
        let mut y = vec![];
        let mut c = b'?';
        for _ in 0..5 {
            c = winner(&session.byte(c)?);
            y.push(c);
        }
        let model = model.prepare_inference(true)?;
        assert_eq!(model.role_bytes(), 0);
        let result = generate(&model, &req, &raw)?;
        assert_eq!(result["bytes"], json!(y));
        assert_eq!(result["decisions"][0]["slots"], 2);
        req.route = Route::Off;
        assert_eq!(generate(&model, &req, &raw)?["decisions"][0]["slots"], 0);
        req.max_bytes = usize::MAX;
        assert!(generate(&model, &req, &raw).is_err());
        req.max_bytes = 1;
        req.prompt.clear();
        assert!(generate(&model, &req, &raw).is_err());
        Ok(())
    }
}
