//! Parameter containers, exact key/shape validation, and deterministic
//! initialization.
//!
//! Dynamic cores use DYNAMIC_PARAM_ORDER. The fixed layout uses:
//!
//! * [`CORE_PARAM_ORDER`] — the 27 `named_parameters()` names of
//!   `GeneralCRACore`, in Python registration order.
//! * A core [`Weights`] holds exactly those 27 relative names.
//! * A one-layer LM [`Weights`] holds the 31 historical keys: the 27 core
//!   tensors prefixed with `core.` plus embeddings and head. Multi-layer models
//!   use `core.layers.{i}.` prefixes for each untied core.
//!
//! Initialization follows the calibrated scheme exactly: each tensor gets an
//! independent SplitMix64 stream seeded with
//! `FNV-1a-64(relative_name) XOR seed`, values are drawn row-major from
//! `U(-bound, bound)`, and the LM seed name strips the `core.` prefix. All
//! bounds are pure `f64` arithmetic so Python and Rust agree bit-for-bit.
//!
//! Validation checks key sets and shapes only; it deliberately does not check
//! finiteness (the forward pass reports non-finite *parameters* separately).

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::config::{CoreConfig, LmConfig};
use crate::error::{Error, Result};
use crate::rng::{SplitMix64, fnv1a64};
use crate::tensor::{self, Tensor};

/// The 27 core parameter names in Python `named_parameters()` order.
pub const CORE_PARAM_ORDER: [&str; 27] = [
    "init_target.weight",
    "init_target.bias",
    "slot_ids",
    "address.weight",
    "content.weight",
    "position_query_x.weight",
    "position_query_state.weight",
    "pair_query_x.weight",
    "pair_query_state.weight",
    "pair_left_address.weight",
    "pair_right_address.weight",
    "pair_left_role",
    "pair_right_role",
    "pair_value.0.weight",
    "pair_value.0.bias",
    "pair_value.2.weight",
    "pair_value.2.bias",
    "read_gate.weight",
    "read_gate.bias",
    "write_gate.weight",
    "write_gate.bias",
    "write_delta.weight",
    "pool_query.weight",
    "pool_state.weight",
    "read_payload.weight",
    "state_payload.weight",
    "output.weight",
];

/// Parameters of the recurrent computation and the shared experience projection.
/// There is no persistent identity parameter for any unit.
pub const DYNAMIC_PARAM_ORDER: [&str; 9] = [
    "address.weight",
    "content.weight",
    "pair_left_role",
    "pair_right_role",
    "pair_value.0.weight",
    "pair_value.0.bias",
    "pair_value.2.weight",
    "pair_value.2.bias",
    "stream_output.weight",
];

impl CoreConfig {
    pub(crate) fn parameter_names(&self) -> &'static [&'static str] {
        if self.is_dynamic() {
            &DYNAMIC_PARAM_ORDER
        } else {
            &CORE_PARAM_ORDER
        }
    }
}

// The trainer checkpoint decoder bounds the serialized parameter count. Keep
// model construction within the same limit so every accepted model can be
// saved and resumed.
pub(crate) const MAX_LM_PARAMETER_COUNT: usize = 1024;
pub(crate) const MAX_LM_LAYERS: usize = (MAX_LM_PARAMETER_COUNT - 4) / CORE_PARAM_ORDER.len();

fn core_shapes(config: &CoreConfig) -> Vec<(String, Vec<usize>)> {
    let d = config.input_width;
    let w = config.width;
    let s = config.slots;
    if config.is_dynamic() {
        let shapes = [
            vec![w, d],
            vec![w, d],
            vec![w],
            vec![w],
            vec![w, 2 * w],
            vec![w],
            vec![w, w],
            vec![w],
            vec![d, w],
        ];
        return DYNAMIC_PARAM_ORDER
            .into_iter()
            .map(str::to_owned)
            .zip(shapes)
            .collect();
    }
    vec![
        ("init_target.weight".to_owned(), vec![w, d]),
        ("init_target.bias".to_owned(), vec![w]),
        ("slot_ids".to_owned(), vec![s, w]),
        ("address.weight".to_owned(), vec![w, d]),
        ("content.weight".to_owned(), vec![w, d]),
        ("position_query_x.weight".to_owned(), vec![w, d]),
        ("position_query_state.weight".to_owned(), vec![w, w]),
        ("pair_query_x.weight".to_owned(), vec![w, d]),
        ("pair_query_state.weight".to_owned(), vec![w, w]),
        ("pair_left_address.weight".to_owned(), vec![w, w]),
        ("pair_right_address.weight".to_owned(), vec![w, w]),
        ("pair_left_role".to_owned(), vec![w]),
        ("pair_right_role".to_owned(), vec![w]),
        ("pair_value.0.weight".to_owned(), vec![w, 2 * w]),
        ("pair_value.0.bias".to_owned(), vec![w]),
        ("pair_value.2.weight".to_owned(), vec![w, w]),
        ("pair_value.2.bias".to_owned(), vec![w]),
        ("read_gate.weight".to_owned(), vec![1, d + w]),
        ("read_gate.bias".to_owned(), vec![1]),
        ("write_gate.weight".to_owned(), vec![w, d + 2 * w]),
        ("write_gate.bias".to_owned(), vec![w]),
        ("write_delta.weight".to_owned(), vec![w, w]),
        ("pool_query.weight".to_owned(), vec![w, d]),
        ("pool_state.weight".to_owned(), vec![w, w]),
        ("read_payload.weight".to_owned(), vec![w, w]),
        ("state_payload.weight".to_owned(), vec![w, w]),
        ("output.weight".to_owned(), vec![d, w]),
    ]
}

#[cfg(test)]
fn lm_shapes(config: &LmConfig) -> Vec<(String, Vec<usize>)> {
    lm_shapes_with_layers(config, 1).expect("single-layer LM parameter count is valid")
}

pub(crate) fn lm_shapes_with_layers(
    config: &LmConfig,
    layers: usize,
) -> Result<Vec<(String, Vec<usize>)>> {
    config.validate()?;
    let parameter_count = lm_parameter_count(config, layers)?;
    let core = config.core();
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::with_capacity(parameter_count);
    for layer in 0..layers {
        let prefix = if layers == 1 {
            "core.".to_owned()
        } else {
            format!("core.layers.{layer}.")
        };
        shapes.extend(
            core_shapes(&core)
                .into_iter()
                .map(|(name, shape)| (format!("{prefix}{name}"), shape)),
        );
    }
    let w = config.width;
    shapes.push((
        "token_embedding.weight".to_owned(),
        vec![config.vocab_size, w],
    ));
    shapes.push((
        "position_embedding.weight".to_owned(),
        vec![config.max_tokens, w],
    ));
    shapes.push(("lm_head.weight".to_owned(), vec![config.vocab_size, w]));
    shapes.push(("lm_head.bias".to_owned(), vec![config.vocab_size]));
    Ok(shapes)
}

pub(crate) fn lm_parameter_count(config: &LmConfig, layers: usize) -> Result<usize> {
    if layers == 0 {
        return Err(Error::Config(
            "layers must be a positive integer".to_owned(),
        ));
    }
    let count = config
        .core()
        .parameter_names()
        .len()
        .checked_mul(layers)
        .and_then(|core_count| core_count.checked_add(4))
        .ok_or_else(|| Error::Overflow("LM parameter count overflows usize".into()))?;
    if layers > MAX_LM_LAYERS || count > MAX_LM_PARAMETER_COUNT {
        return Err(Error::Config(format!(
            "layers exceeds the supported maximum of {MAX_LM_LAYERS}"
        )));
    }
    Ok(count)
}

/// Initialization bound for one core parameter name.
fn core_bound(name: &str, d: usize, w: usize) -> Option<f64> {
    let bound = match name {
        "init_target.weight"
        | "init_target.bias"
        | "address.weight"
        | "content.weight"
        | "position_query_x.weight"
        | "pair_query_x.weight"
        | "pool_query.weight" => 1.0 / (d as f64).sqrt(),
        "position_query_state.weight"
        | "pair_query_state.weight"
        | "pair_left_address.weight"
        | "pair_right_address.weight"
        | "write_delta.weight"
        | "pool_state.weight"
        | "read_payload.weight"
        | "state_payload.weight"
        | "stream_output.weight"
        | "pair_value.2.weight"
        | "pair_value.2.bias" => 1.0 / (w as f64).sqrt(),
        "pair_value.0.weight" | "pair_value.0.bias" => 1.0 / ((2 * w) as f64).sqrt(),
        "read_gate.weight" | "read_gate.bias" => 1.0 / ((d + w) as f64).sqrt(),
        "write_gate.weight" | "write_gate.bias" => 1.0 / ((d + 2 * w) as f64).sqrt(),
        "slot_ids" | "pair_left_role" | "pair_right_role" => 0.02,
        "output.weight" => 1e-3 / (w as f64).sqrt(),
        _ => return None,
    };
    Some(bound)
}

/// Initialization bound for one LM parameter name.
fn lm_bound(name: &str, _vocab: usize, d: usize, w: usize) -> Option<f64> {
    match name {
        "token_embedding.weight" | "position_embedding.weight" => Some(0.04),
        "lm_head.weight" | "lm_head.bias" => Some(1.0 / (w as f64).sqrt()),
        _ => core_bound(core_relative_name(name)?, d, w),
    }
}

fn core_relative_name(name: &str) -> Option<&str> {
    let name = name.strip_prefix("core.")?;
    if let Some(layer_name) = name.strip_prefix("layers.") {
        let (_, relative) = layer_name.split_once('.')?;
        Some(relative)
    } else {
        Some(name)
    }
}

fn lm_seed_name(name: &str) -> String {
    if let Some(layer_name) = name.strip_prefix("core.layers.") {
        if let Some((layer, relative)) = layer_name.split_once('.') {
            if layer == "0" {
                return relative.to_owned();
            }
            return format!("layers.{layer}.{relative}");
        }
    }
    name.strip_prefix("core.").unwrap_or(name).to_owned()
}

fn init_tensor(seed_name: &str, shape: &[usize], seed: u64, bound: f64) -> Tensor {
    let mut stream = SplitMix64::new(fnv1a64(seed_name) ^ seed);
    let count = tensor::numel(shape).expect("validated configuration yields a valid shape");
    let data: Vec<f64> = (0..count).map(|_| stream.uniform(bound)).collect();
    Tensor::from_vec(shape.to_vec(), data).expect("generated length matches shape")
}

/// Named parameter tensors.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Weights {
    tensors: BTreeMap<String, Arc<Tensor>>,
}

impl Weights {
    /// Wrap an explicit name-to-tensor map without validation.
    pub fn from_tensors(tensors: BTreeMap<String, Tensor>) -> Self {
        Self {
            tensors: tensors
                .into_iter()
                .map(|(name, tensor)| (name, Arc::new(tensor)))
                .collect(),
        }
    }

    /// Read a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name).map(Arc::as_ref)
    }

    /// Mutate a tensor by name.
    pub fn tensor_mut(&mut self, name: &str) -> Option<&mut Tensor> {
        self.tensors.get_mut(name).map(Arc::make_mut)
    }

    /// Clone a tensor handle without copying its numeric buffer.
    pub(crate) fn shared_tensor(&self, name: &str) -> Option<Arc<Tensor>> {
        self.tensors.get(name).cloned()
    }

    /// Iterate over `(name, tensor)` in sorted name order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Tensor)> {
        self.tensors
            .iter()
            .map(|(name, tensor)| (name, tensor.as_ref()))
    }

    /// Iterate over names in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether no tensor is present.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Require the exact key set and shapes for this core layout.
    pub fn validate_core(&self, config: &CoreConfig) -> Result<()> {
        config.validate()?;
        self.validate_against(&core_shapes(config))
    }

    /// Validate one core and the shared embeddings and head.
    pub fn validate_lm(&self, config: &LmConfig) -> Result<()> {
        self.validate_lm_with_layers(config, 1)
    }

    /// Require exactly the parameters for `layers` untied CRA cores and the
    /// shared embedding/head tensors.
    pub fn validate_lm_with_layers(&self, config: &LmConfig, layers: usize) -> Result<()> {
        self.validate_against(&lm_shapes_with_layers(config, layers)?)
    }

    fn validate_against(&self, expected: &[(String, Vec<usize>)]) -> Result<()> {
        for (name, shape) in expected {
            match self.tensors.get(name) {
                None => return Err(Error::Shape(format!("missing parameter {name}"))),
                Some(tensor) if tensor.shape() != shape.as_slice() => {
                    return Err(Error::Shape(format!(
                        "parameter {name} has shape {:?}, expected {shape:?}",
                        tensor.shape()
                    )));
                }
                Some(_) => {}
            }
        }
        for name in self.tensors.keys() {
            if !expected.iter().any(|(expected, _)| expected == name) {
                return Err(Error::Shape(format!("unexpected parameter {name}")));
            }
        }
        Ok(())
    }
}

/// Initialize only the tensors used by the configured layout.
pub fn init_core(config: &CoreConfig, seed: u64) -> Weights {
    let mut tensors = BTreeMap::new();
    for (name, shape) in core_shapes(config) {
        let bound = core_bound(&name, config.input_width, config.width)
            .expect("every core parameter has a bound");
        tensors.insert(name.clone(), init_tensor(&name, &shape, seed, bound));
    }
    Weights::from_tensors(tensors)
}

/// Build single-layer LM tensors with the deterministic initialization
/// scheme.
///
/// Core tensors are keyed with the `core.` prefix, but their seed name strips
/// that prefix, so `core.init_target.weight` and a standalone core
/// `init_target.weight` share the same stream.
pub fn init_lm(config: &LmConfig, seed: u64) -> Weights {
    init_lm_with_layers(config, 1, seed).expect("single-layer LM configuration is valid")
}

/// Build LM tensors for `layers` untied CRA cores and a shared embedding/head.
///
/// One layer preserves the historical `core.*` keys and initialization stream.
/// Multi-layer models use `core.layers.{i}.*`; layer zero starts from the
/// historical core initialization while deeper layers use layer-specific
/// streams to avoid identical layers.
pub fn init_lm_with_layers(config: &LmConfig, layers: usize, seed: u64) -> Result<Weights> {
    let d = config.width;
    let w = config.width;
    let mut tensors = BTreeMap::new();
    for (name, shape) in lm_shapes_with_layers(config, layers)? {
        let seed_name = lm_seed_name(&name);
        let bound =
            lm_bound(&name, config.vocab_size, d, w).expect("every LM parameter has a bound");
        tensors.insert(name.clone(), init_tensor(&seed_name, &shape, seed, bound));
    }
    Ok(Weights::from_tensors(tensors))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use super::{
        CORE_PARAM_ORDER, Weights, core_bound, core_shapes, init_core, init_lm,
        init_lm_with_layers, lm_bound, lm_shapes,
    };
    use crate::config::{CoreConfig, LmConfig};
    use crate::error::Error;
    use crate::tensor::Tensor;

    fn bits(tensor: &Tensor) -> Vec<u64> {
        tensor.data().iter().map(|value| value.to_bits()).collect()
    }

    fn rebuild(weights: &Weights) -> BTreeMap<String, Tensor> {
        weights
            .iter()
            .map(|(name, tensor)| (name.clone(), tensor.clone()))
            .collect()
    }

    #[test]
    fn core_parameter_names_are_the_reference_registration_order() {
        let config = CoreConfig::new(2, 3, 2, 2, 5).unwrap();
        let shapes = core_shapes(&config);
        let names: Vec<&str> = shapes.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, CORE_PARAM_ORDER);
        assert_eq!(core_shapes(&config).len(), 27);
    }

    #[test]
    fn init_core_produces_exactly_the_27_tensors() {
        let config = CoreConfig::new(3, 4, 2, 2, 6).unwrap();
        let weights = init_core(&config, 7);
        assert_eq!(weights.len(), 27);
        let names: Vec<&str> = weights.names().map(String::as_str).collect();
        let mut expected = CORE_PARAM_ORDER;
        expected.sort_unstable();
        assert_eq!(names, expected);
        weights.validate_core(&config).unwrap();
    }

    #[test]
    fn init_core_is_bitwise_reproducible() {
        let config = CoreConfig::new(2, 3, 2, 2, 5).unwrap();
        let first = init_core(&config, 59);
        let second = init_core(&config, 59);
        for name in CORE_PARAM_ORDER {
            assert_eq!(
                bits(first.tensor(name).unwrap()),
                bits(second.tensor(name).unwrap()),
                "tensor {name} differs between identical seeds"
            );
        }
        let other = init_core(&config, 60);
        assert_ne!(
            bits(first.tensor("init_target.weight").unwrap()),
            bits(other.tensor("init_target.weight").unwrap())
        );
    }

    #[test]
    fn initialized_values_stay_inside_the_declared_bounds() {
        let config = CoreConfig::new(5, 3, 2, 2, 5).unwrap();
        let weights = init_core(&config, 3);
        for name in CORE_PARAM_ORDER {
            let bound = core_bound(name, config.input_width, config.width).unwrap();
            for value in weights.tensor(name).unwrap().data() {
                assert!(
                    value.abs() <= bound,
                    "parameter {name} value {value} exceeds bound {bound}"
                );
            }
        }
    }

    #[test]
    fn bounds_cover_all_27_names_including_pair_value_biases() {
        for name in CORE_PARAM_ORDER {
            assert!(core_bound(name, 4, 6).is_some(), "missing bound for {name}");
        }
        let w = 6usize;
        assert_eq!(
            core_bound("pair_value.0.bias", 4, w),
            Some(1.0 / 12.0f64.sqrt())
        );
        assert_eq!(
            core_bound("pair_value.2.bias", 4, w),
            Some(1.0 / 6.0f64.sqrt())
        );
        assert_eq!(
            core_bound("pair_value.0.weight", 4, w),
            Some(1.0 / 12.0f64.sqrt())
        );
        assert_eq!(
            core_bound("output.weight", 4, w),
            Some(1e-3 / 6.0f64.sqrt())
        );
        assert_eq!(core_bound("slot_ids", 4, w), Some(0.02));
        assert_eq!(
            core_bound("read_gate.weight", 4, w),
            Some(1.0 / 10.0f64.sqrt())
        );
        assert_eq!(
            core_bound("write_gate.bias", 4, w),
            Some(1.0 / 16.0f64.sqrt())
        );
        assert!(core_bound("not_a_parameter", 4, w).is_none());
    }

    #[test]
    fn init_lm_produces_exactly_the_31_state_dict_keys() {
        let config = LmConfig::new(7, 3, 2, 2, 6).unwrap();
        let weights = init_lm(&config, 0);
        assert_eq!(weights.len(), 31);
        weights.validate_lm(&config).unwrap();
        let expected: Vec<String> = lm_shapes(&config)
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(expected.len(), 31);
        for name in &expected {
            assert!(weights.tensor(name).is_some(), "missing {name}");
        }
        assert!(weights.tensor("token_embedding.weight").is_some());
        assert!(weights.tensor("position_embedding.weight").is_some());
        assert!(weights.tensor("lm_head.weight").is_some());
        assert!(weights.tensor("lm_head.bias").is_some());
        for name in CORE_PARAM_ORDER {
            assert!(weights.tensor(&format!("core.{name}")).is_some());
        }
    }

    #[test]
    fn multi_layer_initialization_is_untied_and_preserves_layer_zero_stream() {
        let config = LmConfig::new(7, 3, 2, 2, 6).unwrap();
        let single = init_lm(&config, 11);
        let multi = init_lm_with_layers(&config, 2, 11).unwrap();

        assert_eq!(multi.len(), 58);
        multi.validate_lm_with_layers(&config, 2).unwrap();
        for name in CORE_PARAM_ORDER {
            let historical = single.tensor(&format!("core.{name}")).unwrap();
            let layer_zero = multi.tensor(&format!("core.layers.0.{name}")).unwrap();
            let layer_one = multi.tensor(&format!("core.layers.1.{name}")).unwrap();
            assert_eq!(bits(historical), bits(layer_zero), "layer zero {name}");
            assert_ne!(bits(layer_zero), bits(layer_one), "layers tied at {name}");
        }
        for name in [
            "token_embedding.weight",
            "position_embedding.weight",
            "lm_head.weight",
            "lm_head.bias",
        ] {
            assert_eq!(
                bits(single.tensor(name).unwrap()),
                bits(multi.tensor(name).unwrap())
            );
        }
    }

    #[test]
    fn multi_layer_parameter_count_is_bounded_by_checkpoint_limit() {
        let config = LmConfig::new(7, 3, 2, 2, 6).unwrap();
        assert!(matches!(
            init_lm_with_layers(&config, 0, 1),
            Err(Error::Config(_))
        ));
        assert!(matches!(
            init_lm_with_layers(&config, 38, 1),
            Err(Error::Config(_))
        ));
    }

    #[test]
    fn public_weight_apis_reject_overflowing_caller_built_configurations() {
        let config = LmConfig {
            vocab_size: 8,
            width: usize::MAX,
            slots: 1,
            pair_cap: 1,
            max_tokens: 4,
        };
        assert!(matches!(
            init_lm_with_layers(&config, 2, 1),
            Err(Error::Overflow(_))
        ));
        assert!(matches!(
            Weights::default().validate_lm_with_layers(&config, 2),
            Err(Error::Overflow(_))
        ));
        assert!(matches!(
            Weights::default().validate_lm(&config),
            Err(Error::Overflow(_))
        ));
    }

    #[test]
    fn lm_core_tensors_share_the_standalone_core_stream() {
        let lm_config = LmConfig::new(7, 3, 2, 2, 6).unwrap();
        let core_config = lm_config.core();
        let lm = init_lm(&lm_config, 11);
        let core = init_core(&core_config, 11);
        for name in CORE_PARAM_ORDER {
            assert_eq!(
                bits(lm.tensor(&format!("core.{name}")).unwrap()),
                bits(core.tensor(name).unwrap()),
                "LM prefix must not affect the seed stream for {name}"
            );
        }
        assert_eq!(
            lm_bound("core.init_target.weight", 7, 3, 3),
            Some(1.0 / 3.0f64.sqrt())
        );
        assert_eq!(lm_bound("token_embedding.weight", 7, 3, 3), Some(0.04));
        assert_eq!(lm_bound("position_embedding.weight", 7, 3, 3), Some(0.04));
        assert_eq!(
            lm_bound("lm_head.weight", 7, 3, 3),
            Some(1.0 / 3.0f64.sqrt())
        );
        assert_eq!(lm_bound("lm_head.bias", 7, 3, 3), Some(1.0 / 3.0f64.sqrt()));
        assert!(lm_bound("unknown", 7, 3, 3).is_none());
    }

    #[test]
    fn validation_rejects_missing_extra_and_wrong_shapes() {
        let config = CoreConfig::new(2, 3, 2, 2, 5).unwrap();
        let weights = init_core(&config, 1);

        let mut missing = rebuild(&weights);
        missing.remove("output.weight");
        assert_eq!(
            Weights::from_tensors(missing).validate_core(&config),
            Err(Error::Shape("missing parameter output.weight".into()))
        );

        let mut extra = rebuild(&weights);
        extra.insert("bogus".into(), Tensor::zeros(vec![1]).unwrap());
        assert_eq!(
            Weights::from_tensors(extra).validate_core(&config),
            Err(Error::Shape("unexpected parameter bogus".into()))
        );

        let mut wrong_shape = rebuild(&weights);
        wrong_shape.insert("slot_ids".into(), Tensor::zeros(vec![3, 3]).unwrap());
        match Weights::from_tensors(wrong_shape).validate_core(&config) {
            Err(Error::Shape(message)) => {
                assert!(message.contains("parameter slot_ids has shape"));
            }
            other => panic!("expected shape error, got {other:?}"),
        }
    }

    #[test]
    fn validation_does_not_check_finiteness() {
        let config = CoreConfig::new(2, 2, 1, 1, 1).unwrap();
        let mut tensors = rebuild(&init_core(&config, 1));
        tensors.insert(
            "slot_ids".into(),
            Tensor::from_vec(vec![1, 2], vec![f64::INFINITY, f64::NAN]).unwrap(),
        );
        let weights = Weights::from_tensors(tensors);
        weights.validate_core(&config).unwrap();
    }

    #[test]
    fn tensor_mut_updates_in_place() {
        let config = CoreConfig::new(2, 2, 1, 1, 1).unwrap();
        let mut weights = init_core(&config, 1);
        weights.tensor_mut("init_target.bias").unwrap().data_mut()[0] = 42.0;
        assert_eq!(weights.tensor("init_target.bias").unwrap().data()[0], 42.0);
        assert!(weights.tensor_mut("missing").is_none());
    }

    #[test]
    fn cloned_weights_share_read_only_storage_and_copy_only_mutated_tensors() {
        let config = CoreConfig::new(2, 2, 1, 1, 1).unwrap();
        let original = init_core(&config, 11);
        let mut clone = original.clone();
        let names = ["init_target.weight", "slot_ids", "output.weight"];
        let original_values: Vec<Vec<f64>> = names
            .iter()
            .map(|name| original.tensor(name).unwrap().data().to_vec())
            .collect();

        for name in names {
            let left = original.shared_tensor(name).unwrap();
            let right = clone.shared_tensor(name).unwrap();
            assert!(
                Arc::ptr_eq(&left, &right),
                "{name} should share before mutation"
            );
        }

        clone.tensor_mut(names[0]).unwrap().data_mut()[0] += 1.0;
        clone.tensor_mut(names[1]).unwrap().data_mut()[0] -= 1.0;

        assert_eq!(
            original.tensor(names[0]).unwrap().data(),
            original_values[0]
        );
        assert_eq!(
            original.tensor(names[1]).unwrap().data(),
            original_values[1]
        );
        assert_ne!(
            clone.tensor(names[0]).unwrap().data(),
            original.tensor(names[0]).unwrap().data()
        );
        assert_ne!(
            clone.tensor(names[1]).unwrap().data(),
            original.tensor(names[1]).unwrap().data()
        );
        assert!(Arc::ptr_eq(
            &original.shared_tensor(names[2]).unwrap(),
            &clone.shared_tensor(names[2]).unwrap()
        ));
        assert!(!Arc::ptr_eq(
            &original.shared_tensor(names[0]).unwrap(),
            &clone.shared_tensor(names[0]).unwrap()
        ));
    }

    #[test]
    fn empty_weights_are_empty() {
        let weights = Weights::default();
        assert!(weights.is_empty());
        assert_eq!(weights.len(), 0);
        let config = CoreConfig::new(2, 2, 1, 1, 1).unwrap();
        assert!(matches!(
            weights.validate_core(&config),
            Err(Error::Shape(_))
        ));
    }
}
