//! Shared fixture loading and numeric comparison helpers for the integration
//! tests.
//!
//! The JSON files under `tests/fixtures/` are one-shot Python/PyTorch `f64`
//! fixtures. Nothing in this module (or in the tests) executes Python: the
//! fixtures are read as data and the Rust implementation is checked against
//! them.
//!
//! Non-finite fixture values use the `f64-sentinel-v1` encoding: `NaN`,
//! `Infinity`, and `-Infinity` are JSON strings because the exporter forbids
//! non-standard JSON constants. `RawTensor` decodes those sentinels; the
//! decoding exists only in this test support layer.
//!
//! Integration tests compile this module into each test binary, and different
//! binaries consume different schema fields and helpers. The blanket
//! `dead_code` allowance is therefore intentional. `tests/fixture_manifest.rs`
//! is the canonical loader-coverage test: it calls every file loader and checks
//! every manifest case. Add a loader there rather than relying on this allow.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;

use cra_general::core::SelectionTrace;
use cra_general::lm::TokenBatch;
use cra_general::masks::Masks;
use cra_general::select::{Selection, select};
use cra_general::{CoreConfig, LmConfig, Mask, Tensor, Weights, init_core};
use serde::Deserialize;
use serde_json::Value;

// ---------------------------------------------------------------------------
// Fixture schema
// ---------------------------------------------------------------------------

/// Top-level `cra-general-fixture-v1` file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixtureFile {
    pub format: String,
    pub encoding: String,
    pub dtype: String,
    pub torch_version: String,
    pub cases: Vec<Case>,
}

/// One core or LM case payload.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub case: String,
    pub model: String,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub torch_version: Option<String>,
    pub config: ConfigSpec,
    pub causal: bool,
    #[serde(default)]
    pub lm: Option<LmSpec>,
    #[serde(default)]
    pub parameters: BTreeMap<String, RawTensor>,
    #[serde(default)]
    pub input: Option<InputSpec>,
    #[serde(default)]
    pub valid_mask: Option<RawTensor>,
    #[serde(default)]
    pub nodes: Option<BTreeMap<String, RawTensor>>,
    #[serde(default)]
    pub output: Option<RawTensor>,
    #[serde(default)]
    pub cotangent: Option<RawTensor>,
    #[serde(default)]
    pub gradients: Option<GradientSpec>,
    #[serde(default)]
    pub expect: Option<ExpectSpec>,
    #[serde(default)]
    pub loss: Option<LossSpec>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigSpec {
    pub input_width: usize,
    pub width: usize,
    pub slots: usize,
    pub pair_cap: usize,
    pub max_tokens: usize,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LmSpec {
    pub vocab_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSpec {
    #[serde(default)]
    pub x: Option<RawTensor>,
    #[serde(default)]
    pub token_ids: Option<RawTensor>,
}

/// A tensor encoded as `{"shape": [...], "data": nested}`. `data` is kept as a
/// generic JSON value so integer, boolean, and sentinel-encoded float arrays
/// share one schema.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawTensor {
    pub shape: Vec<usize>,
    pub data: Value,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradientSpec {
    #[serde(default)]
    pub input: Option<RawTensor>,
    #[serde(default)]
    pub parameters: BTreeMap<String, RawTensor>,
    #[serde(default)]
    pub nodes: BTreeMap<String, RawTensor>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectSpec {
    #[serde(default)]
    pub error: Option<ExpectedError>,
    #[serde(default)]
    pub zero_grad_parameters: Vec<String>,
    #[serde(default)]
    pub nonzero_grad_parameters: Vec<String>,
    #[serde(default)]
    pub exact_zero_nodes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedError {
    pub kind: String,
    pub message: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LossSpec {
    pub mean: f64,
    pub supervised: usize,
    pub cotangent: RawTensor,
}

/// Top-level `cra-general-adamw-fixture-v1` file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamwFixture {
    pub format: String,
    pub encoding: String,
    pub dtype: String,
    pub torch_version: String,
    pub config: AdamwConfigSpec,
    pub parameters: BTreeMap<String, AdamwParameterSpec>,
    pub updates: Vec<AdamwUpdate>,
    pub steps: Vec<AdamwStep>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamwConfigSpec {
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamwParameterSpec {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub decay: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamwUpdate {
    pub lr: f64,
    pub gradients: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamwStep {
    pub step: u64,
    pub grad_norm: f64,
    pub clipping_scale: f64,
    pub tensors: BTreeMap<String, AdamwTensorState>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamwTensorState {
    pub values: Vec<f64>,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

pub fn fixture_path(name: &str) -> String {
    format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)
}

fn read_json<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = fixture_path(name);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read fixture {path}: {error}"));
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("cannot parse fixture {path}: {error}"))
}

pub fn load_forward_cases() -> Vec<Case> {
    let file: FixtureFile = read_json("forward.json");
    validate_fixture_header(&file);
    file.cases
}

pub fn load_gradient_cases() -> Vec<Case> {
    let file: FixtureFile = read_json("gradients.json");
    validate_fixture_header(&file);
    file.cases
}

pub fn load_lm_cases() -> Vec<Case> {
    let file: FixtureFile = read_json("lm.json");
    validate_fixture_header(&file);
    file.cases
}

pub fn load_adamw_fixture() -> AdamwFixture {
    let file: AdamwFixture = read_json("adamw.json");
    assert_eq!(file.format, "cra-general-adamw-fixture-v1");
    assert_eq!(file.encoding, "f64-sentinel-v1");
    assert_eq!(file.dtype, "f64");
    file
}

/// Top-level `cra-general-fixture-manifest-v1` file.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub encoding: String,
    pub dtype: String,
    pub files: BTreeMap<String, ManifestFile>,
    pub cases: Vec<ManifestCase>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestFile {
    pub sha256: String,
    pub bytes: u64,
    #[serde(default)]
    pub case_count: Option<u64>,
    #[serde(default)]
    pub step_count: Option<u64>,
    #[serde(default)]
    pub points: Option<u64>,
    #[serde(default)]
    pub tensor_count: Option<u64>,
    #[serde(default)]
    pub steps: Option<u64>,
    #[serde(default)]
    pub marks: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestCase {
    pub case: String,
    pub file: String,
    pub model: String,
    #[serde(default)]
    pub causal: bool,
}

pub fn load_manifest() -> Manifest {
    let file: Manifest = read_json("manifest.json");
    assert_eq!(file.format, "cra-general-fixture-manifest-v1");
    assert_eq!(file.encoding, "f64-sentinel-v1");
    assert_eq!(file.dtype, "f64");
    file
}

fn validate_fixture_header(file: &FixtureFile) {
    assert_eq!(file.format, "cra-general-fixture-v1");
    assert_eq!(file.encoding, "f64-sentinel-v1");
    assert_eq!(file.dtype, "f64");
    assert_eq!(file.torch_version, "2.8.0");
    for case in &file.cases {
        assert_eq!(
            case.dtype.as_deref().unwrap_or("f64"),
            "f64",
            "case {} dtype",
            case.case
        );
        assert_eq!(
            case.torch_version.as_deref().unwrap_or("2.8.0"),
            "2.8.0",
            "case {} torch_version",
            case.case
        );
    }
}

pub fn case_named<'a>(cases: &'a [Case], name: &str) -> &'a Case {
    cases
        .iter()
        .find(|case| case.case == name)
        .unwrap_or_else(|| panic!("fixture case {name} not found"))
}

// ---------------------------------------------------------------------------
// Raw tensor decoding
// ---------------------------------------------------------------------------

fn flatten_json(value: &Value, out: &mut Vec<Value>) {
    match value {
        Value::Array(items) => {
            for item in items {
                flatten_json(item, out);
            }
        }
        other => out.push(other.clone()),
    }
}

impl RawTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    fn leaves(&self) -> Vec<Value> {
        let mut out = Vec::new();
        flatten_json(&self.data, &mut out);
        assert_eq!(
            out.len(),
            self.numel(),
            "fixture tensor shape {:?} has {} leaves",
            self.shape,
            out.len()
        );
        out
    }

    pub fn f64_data(&self) -> Vec<f64> {
        self.leaves()
            .into_iter()
            .map(|value| match value {
                Value::Number(number) => number
                    .as_f64()
                    .unwrap_or_else(|| panic!("non-f64 fixture number {number}")),
                Value::String(text) => match text.as_str() {
                    "NaN" => f64::NAN,
                    "Infinity" => f64::INFINITY,
                    "-Infinity" => f64::NEG_INFINITY,
                    other => panic!("unknown f64 sentinel {other:?}"),
                },
                other => panic!("unexpected fixture f64 leaf {other:?}"),
            })
            .collect()
    }

    pub fn i64_data(&self) -> Vec<i64> {
        self.leaves()
            .into_iter()
            .map(|value| match value {
                Value::Number(number) => number
                    .as_i64()
                    .unwrap_or_else(|| panic!("fixture integer {number} does not fit i64")),
                other => panic!("unexpected fixture integer leaf {other:?}"),
            })
            .collect()
    }

    pub fn u32_data(&self) -> Vec<u32> {
        self.i64_data()
            .into_iter()
            .map(|value| u32::try_from(value).expect("fixture index fits u32"))
            .collect()
    }

    pub fn bool_data(&self) -> Vec<bool> {
        self.leaves()
            .into_iter()
            .map(|value| match value {
                Value::Bool(flag) => flag,
                Value::Number(number) => match number.as_i64() {
                    Some(0) => false,
                    Some(1) => true,
                    other => panic!("fixture boolean must be 0/1, got {other:?}"),
                },
                other => panic!("unexpected fixture boolean leaf {other:?}"),
            })
            .collect()
    }

    pub fn tensor(&self) -> Tensor {
        Tensor::from_vec(self.shape.clone(), self.f64_data())
            .unwrap_or_else(|error| panic!("fixture tensor shape {:?}: {error}", self.shape))
    }

    pub fn mask(&self) -> Mask {
        Mask::new(self.shape.clone(), self.bool_data())
            .unwrap_or_else(|error| panic!("fixture mask shape {:?}: {error}", self.shape))
    }
}

// ---------------------------------------------------------------------------
// Case accessors
// ---------------------------------------------------------------------------

pub fn case_config(case: &Case) -> CoreConfig {
    CoreConfig::new(
        case.config.input_width,
        case.config.width,
        case.config.slots,
        case.config.pair_cap,
        case.config.max_tokens,
    )
    .unwrap_or_else(|error| panic!("case {} config: {error}", case.case))
}

pub fn case_lm_config(case: &Case) -> LmConfig {
    assert_eq!(
        case.config.input_width, case.config.width,
        "case {}: the embedded core requires input_width == width",
        case.case
    );
    let vocab = case
        .lm
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no lm.vocab_size", case.case))
        .vocab_size;
    LmConfig::new(
        vocab,
        case.config.width,
        case.config.slots,
        case.config.pair_cap,
        case.config.max_tokens,
    )
    .unwrap_or_else(|error| panic!("case {} LM config: {error}", case.case))
}

pub fn case_weights(case: &Case) -> Weights {
    let mut tensors = BTreeMap::new();
    for (name, raw) in &case.parameters {
        tensors.insert(name.clone(), raw.tensor());
    }
    Weights::from_tensors(tensors)
}

pub fn case_input_x(case: &Case) -> Tensor {
    case.input
        .as_ref()
        .and_then(|input| input.x.as_ref())
        .unwrap_or_else(|| panic!("case {} has no input.x", case.case))
        .tensor()
}

pub fn case_token_batch(case: &Case) -> TokenBatch {
    let raw = case
        .input
        .as_ref()
        .and_then(|input| input.token_ids.as_ref())
        .unwrap_or_else(|| panic!("case {} has no input.token_ids", case.case));
    let mask = case.valid_mask.as_ref().map(RawTensor::mask);
    TokenBatch::from_i64(raw.shape.clone(), raw.i64_data(), mask)
        .unwrap_or_else(|error| panic!("case {} token batch: {error}", case.case))
}

pub fn case_mask(case: &Case) -> Option<Mask> {
    case.valid_mask.as_ref().map(RawTensor::mask)
}

pub fn all_valid_mask(case: &Case) -> Mask {
    let x = case_input_x(case);
    let batch = x.shape()[0];
    let tokens = x.shape()[1];
    Mask::new(vec![batch, tokens], vec![true; batch * tokens]).expect("valid all-true mask")
}

pub fn case_expected_error(case: &Case) -> Option<&ExpectedError> {
    case.expect
        .as_ref()
        .and_then(|expect| expect.error.as_ref())
}

pub fn selection_from_nodes(case: &Case) -> (usize, Vec<u32>, Vec<bool>, Vec<f64>) {
    let nodes = case
        .nodes
        .as_ref()
        .unwrap_or_else(|| panic!("case {} has no nodes", case.case));
    let indices = nodes
        .get("selected_indices")
        .unwrap_or_else(|| panic!("case {} has no selected_indices node", case.case));
    let valid = nodes
        .get("selected_valid")
        .unwrap_or_else(|| panic!("case {} has no selected_valid node", case.case));
    let weights = nodes
        .get("selected_weights")
        .unwrap_or_else(|| panic!("case {} has no selected_weights node", case.case));
    let shape = &indices.shape;
    assert_eq!(shape.len(), 4, "selected_indices must be [B, T, S, K]");
    let k = shape[3];
    assert_eq!(valid.shape, indices.shape, "selected_valid shape");
    assert_eq!(weights.shape, indices.shape, "selected_weights shape");
    (k, indices.u32_data(), valid.bool_data(), weights.f64_data())
}

/// Recompute the discrete ordered-pair selection from a `[B, T, S, T, T]`
/// pair-score node with the public `select` primitive. Used for the LM, whose
/// forward handle does not expose the core selection trace.
pub fn recompute_pair_selection(
    pair_scores: &Tensor,
    valid: &Mask,
    causal: bool,
    pair_cap: usize,
) -> Selection {
    let shape = pair_scores.shape();
    assert_eq!(shape.len(), 5, "pair scores must be [B, T, S, T, T]");
    let batch = shape[0];
    let tokens = shape[1];
    let slots = shape[2];
    assert_eq!(shape[3], tokens);
    assert_eq!(shape[4], tokens);
    let rows = batch * tokens * slots;
    let n = tokens * tokens;
    let masks = Masks::build(valid, causal).expect("valid masks");
    let mut expanded = Vec::with_capacity(rows * n);
    for row in masks.pair_mask().data().chunks(n) {
        for _ in 0..slots {
            expanded.extend_from_slice(row);
        }
    }
    select(pair_scores.data(), &expanded, rows, n, pair_cap).expect("selection")
}

pub fn selection_trace(selection: &Selection) -> SelectionTrace {
    SelectionTrace {
        shape: Vec::new(),
        k: selection.k,
        indices: selection.indices.clone(),
        valid: selection.valid.clone(),
        weights: selection.weights.clone(),
    }
}

// ---------------------------------------------------------------------------
// Node densification
// ---------------------------------------------------------------------------

/// Scatter compact `[active_rows, cols]` values into a dense
/// `[total_rows, cols]` tensor, leaving inactive rows at exact zero. The
/// Python exporter records `pool_weights` and its gradient in this dense
/// layout while the Rust tape keeps the compact active-target rows.
pub fn densify_rows(compact: &[f64], rows: &[usize], total_rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(
        compact.len(),
        rows.len() * cols,
        "compact row count {} does not match {} rows x {} cols",
        compact.len(),
        rows.len(),
        cols
    );
    let mut dense = vec![0.0f64; total_rows * cols];
    for (slot, &row) in rows.iter().enumerate() {
        assert!(row < total_rows, "row {row} exceeds {total_rows}");
        dense[row * cols..(row + 1) * cols]
            .copy_from_slice(&compact[slot * cols..(slot + 1) * cols]);
    }
    dense
}

pub fn active_rows(valid: &Mask, causal: bool) -> Vec<usize> {
    Masks::build(valid, causal)
        .expect("valid masks")
        .active_rows()
        .to_vec()
}

/// Mark every pair-grid position selected by the valid selection slots.
pub fn selected_pair_mask(selection: &Selection) -> Vec<bool> {
    let candidate_count = selection.n;
    let rows = selection.indices.len() / selection.k.max(1);
    let mut selected = vec![false; rows * candidate_count];
    for index in 0..selection.indices.len() {
        if !selection.valid[index] {
            continue;
        }
        let row = index / selection.k;
        selected[row * candidate_count + selection.indices[index] as usize] = true;
    }
    selected
}

// ---------------------------------------------------------------------------
// Numeric assertions
// ---------------------------------------------------------------------------

/// Assert `|actual - expected| <= abs + rel * |expected|` element-wise.
///
/// On failure the panic message contains the number of failing elements, the
/// first failing index, and the observed maximum absolute/relative error.
pub fn assert_close(actual: &[f64], expected: &[f64], abs: f64, rel: f64, context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: length {} != {}",
        actual.len(),
        expected.len()
    );
    let mut failures = 0usize;
    let mut first = None;
    let mut max_abs: f64 = 0.0;
    let mut max_rel: f64 = 0.0;
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if a.to_bits() == e.to_bits() {
            continue;
        }
        let diff = (a - e).abs();
        let limit = abs + rel * e.abs();
        if diff.is_nan() || diff > limit {
            failures += 1;
            if first.is_none() {
                first = Some((index, a, e, diff, limit));
            }
        }
        max_abs = max_abs.max(diff);
        let relative = if e == 0.0 {
            if diff == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            diff / e.abs()
        };
        max_rel = max_rel.max(relative);
    }
    if failures > 0 {
        let (index, a, e, diff, limit) = first.unwrap();
        panic!(
            "{context}: {failures}/{} elements exceed abs={abs:e} rel={rel:e}; \
             first index {index}: actual={a:e} expected={e:e} diff={diff:e} limit={limit:e}; \
             max_abs={max_abs:e} max_rel={max_rel:e}",
            actual.len()
        );
    }
    eprintln!("[{context}] max_abs={max_abs:e} max_rel={max_rel:e}");
}

pub fn assert_close_one(actual: f64, expected: f64, abs: f64, rel: f64, context: &str) {
    assert_close(&[actual], &[expected], abs, rel, context);
}

/// Bit-for-bit equality. Used for the exact identities (v10/v12 output == x,
/// T=1 causal identity, padding-row invariance) that must not be weakened to a
/// tolerance.
pub fn assert_bitwise(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{context}: index {index} bits {:#x} != {:#x} (actual {a:e}, expected {e:e})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

pub fn assert_all_exact_zero(values: &[f64], context: &str) {
    for (index, &value) in values.iter().enumerate() {
        assert!(
            value == 0.0,
            "{context}: index {index} is {value:e}, expected exact zero"
        );
    }
}

pub fn assert_any_nonzero(values: &[f64], context: &str) {
    assert!(
        values.iter().any(|value| *value != 0.0),
        "{context}: expected at least one non-zero element"
    );
}

pub fn max_abs_error(actual: &[f64], expected: &[f64]) -> (f64, usize) {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0.0;
    let mut index = 0;
    for (position, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        if diff > max {
            max = diff;
            index = position;
        }
    }
    (max, index)
}

// ---------------------------------------------------------------------------
// Deterministic tensors for synthetic contract/training tests
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random values in `[-bound, bound)` without external
/// dependencies. This is only for synthetic test inputs, never for expected
/// fixture values.
pub fn synthetic_values(count: usize, bound: f64, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 11) as f64) / 9_007_199_254_740_992.0;
            (2.0 * unit - 1.0) * bound
        })
        .collect()
}

pub fn deterministic_tensor(shape: Vec<usize>, bound: f64, seed: u64) -> Tensor {
    let count = shape.iter().copied().product();
    Tensor::from_vec(shape, synthetic_values(count, bound, seed)).expect("synthetic tensor")
}

pub fn deterministic_model(shape: Vec<usize>, seed: u64) -> Tensor {
    let count = shape.iter().copied().product();
    Tensor::from_vec(shape, synthetic_values(count, 0.37, seed)).expect("synthetic input")
}

/// A tiny all-zero core weight set with exactly one override tensor.
pub fn zero_core_weights(config: &CoreConfig) -> Weights {
    let mut weights = init_core(config, 0);
    for name in cra_general::CORE_PARAM_ORDER {
        for value in weights.tensor_mut(name).expect("core tensor").data_mut() {
            *value = 0.0;
        }
    }
    weights
}
