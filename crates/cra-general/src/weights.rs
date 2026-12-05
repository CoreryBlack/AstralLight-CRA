//! Parameter containers, exact key/shape validation, and deterministic
//! initialization.
//!
//! Three key sets are used:
//!
//! * [`CORE_PARAM_ORDER`] — the 27 `named_parameters()` names of
//!   `GeneralCRACore`, in Python registration order.
//! * A core [`Weights`] holds exactly those 27 relative names.
//! * An LM [`Weights`] holds 31 `torch` `state_dict` keys: the 27 core tensors
//!   prefixed with `core.` plus `token_embedding.weight`,
//!   `position_embedding.weight`, `lm_head.weight`, and `lm_head.bias`.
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

fn core_shapes(config: &CoreConfig) -> Vec<(String, Vec<usize>)> {
    let d = config.input_width;
    let w = config.width;
    let s = config.slots;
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

fn lm_shapes(config: &LmConfig) -> Vec<(String, Vec<usize>)> {
    let core = config.core();
    let mut shapes: Vec<(String, Vec<usize>)> = core_shapes(&core)
        .into_iter()
        .map(|(name, shape)| (format!("core.{name}"), shape))
        .collect();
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
    shapes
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
        _ => {
            let core_name = name.strip_prefix("core.")?;
            core_bound(core_name, d, w)
        }
    }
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
    tensors: BTreeMap<String, Tensor>,
}

impl Weights {
    /// Wrap an explicit name-to-tensor map without validation.
    pub fn from_tensors(tensors: BTreeMap<String, Tensor>) -> Self {
        Self { tensors }
    }

    /// Read a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// Mutate a tensor by name.
    pub fn tensor_mut(&mut self, name: &str) -> Option<&mut Tensor> {
        self.tensors.get_mut(name)
    }

    /// Iterate over `(name, tensor)` in sorted name order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Tensor)> {
        self.tensors.iter()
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

    /// Require exactly the 27 core keys with their expected shapes.
    pub fn validate_core(&self, config: &CoreConfig) -> Result<()> {
        self.validate_against(&core_shapes(config))
    }

    /// Require exactly the 31 LM keys (`core.*` plus embeddings and head).
    pub fn validate_lm(&self, config: &LmConfig) -> Result<()> {
        self.validate_against(&lm_shapes(config))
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

/// Build the 27 core tensors with the deterministic initialization scheme.
pub fn init_core(config: &CoreConfig, seed: u64) -> Weights {
    let mut tensors = BTreeMap::new();
    for (name, shape) in core_shapes(config) {
        let bound = core_bound(&name, config.input_width, config.width)
            .expect("every core parameter has a bound");
        tensors.insert(name.clone(), init_tensor(&name, &shape, seed, bound));
    }
    Weights { tensors }
}

/// Build the 31 LM tensors with the deterministic initialization scheme.
///
/// Core tensors are keyed with the `core.` prefix, but their seed name strips
/// that prefix, so `core.init_target.weight` and a standalone core
/// `init_target.weight` share the same stream.
pub fn init_lm(config: &LmConfig, seed: u64) -> Weights {
    let core = config.core();
    let d = core.input_width;
    let w = core.width;
    let mut tensors = BTreeMap::new();
    for (name, shape) in lm_shapes(config) {
        let seed_name = name.strip_prefix("core.").unwrap_or(&name);
        let bound =
            lm_bound(&name, config.vocab_size, d, w).expect("every LM parameter has a bound");
        tensors.insert(name.clone(), init_tensor(seed_name, &shape, seed, bound));
    }
    Weights { tensors }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{
        CORE_PARAM_ORDER, Weights, core_bound, core_shapes, init_core, init_lm, lm_bound, lm_shapes,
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
