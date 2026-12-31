//! Deterministic, shared data protocol for the object-binding architecture arms.
//!
//! Each example is a causal sequence
//! `BOS (object, value) x 4 QUERY object answer`. The target token is stored at
//! position 11 and used as the label for logits at position 10. Training may
//! pass the full transcript tensor, but causal attention prevents row 10 from
//! reading position 11; evaluation passes only the 11-token prefix. Mappings
//! and the shared schedule are independent of model initialization seeds.

use std::collections::BTreeSet;

pub const BOS: i64 = 0;
pub const QUERY: i64 = 1;
pub const OBJECT_BASE: i64 = 2;
pub const VALUE_BASE: i64 = 6;
pub const VOCAB_SIZE: usize = 10;
pub const OBJECT_COUNT: usize = 4;
pub const MAPPING_COUNT: usize = 24;
pub const EXAMPLES_PER_MAPPING: usize = 16;
pub const EXAMPLES_PER_SPLIT: usize = 192;
pub const SEQUENCE_LEN: usize = 12;
pub const TARGET_POSITION: usize = 11;
pub const LOGITS_POSITION: usize = 10;

/// Mapping parity is computed from the number of inversions in the value
/// permutation `[value(object 0), ..., value(object 3)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Parity {
    Even,
    Odd,
}

/// The two pre-registered partitions. Odd mappings train; even mappings are
/// held out. Both partitions contain every object-value pair exactly three
/// times across their 12 mappings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Split {
    Train,
    Holdout,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapping {
    /// Stable lexicographic permutation index in `0..24`.
    pub id: usize,
    /// Attribute value for each object ID `0..4`.
    pub values_by_object: [u8; OBJECT_COUNT],
    pub parity: Parity,
    pub split: Split,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Example {
    pub mapping_id: usize,
    /// Public copy of the mapping, useful for grouping metrics; never serialized
    /// into the model input.
    pub mapping: [u8; OBJECT_COUNT],
    pub parity: Parity,
    pub split: Split,
    pub query_object: u8,
    /// The protocol-fixed base fact order before applying the cycle rotation.
    pub base_order: [u8; OBJECT_COUNT],
    /// Rotation index `0..4` of `base_order`.
    pub cycle_order: u8,
    /// `BOS,(object,value)*4,QUERY,query_object,target`. Training stores the
    /// target at position 11 for causal next-token supervision of row 10.
    pub tokens: [i64; SEQUENCE_LEN],
    pub target_position: usize,
    pub logits_position: usize,
}

#[derive(Debug, Clone)]
pub struct Dataset {
    pub mappings: Vec<Mapping>,
    pub train: Vec<Example>,
    pub holdout: Vec<Example>,
    /// Separate, never-trained order-generalization diagnostic. It uses the
    /// alternate fixed base order `[1,0,2,3]` and all four cyclic rotations
    /// for every mapping/query; it is not mixed into train or mapping holdout.
    pub order_generalization: Vec<Example>,
}

/// A fixed, architecture-independent train permutation for each epoch. The
/// constant seed intentionally does not depend on model seed or arm, so every
/// architecture and initialization receives the same examples per update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedSchedule {
    pub seed: u64,
    pub batch_size: usize,
}

impl Default for SharedSchedule {
    fn default() -> Self {
        Self {
            seed: 0x4352_415f_4f42_4a31,
            batch_size: 8,
        }
    }
}

impl Dataset {
    pub fn new() -> Self {
        let mappings = all_mappings();
        let mut train = Vec::with_capacity(EXAMPLES_PER_SPLIT);
        let mut holdout = Vec::with_capacity(EXAMPLES_PER_SPLIT);
        let mut order_generalization = Vec::with_capacity(MAPPING_COUNT * EXAMPLES_PER_MAPPING);
        for mapping in &mappings {
            for query_object in 0..OBJECT_COUNT as u8 {
                // The order schedule is deliberately independent of mapping,
                // query, target, and split. Every mapping/query pair receives
                // this same set of four cyclic orders.
                let base_order = base_order();
                for cycle_order in 0..OBJECT_COUNT as u8 {
                    let order = rotate_left(base_order, cycle_order as usize);
                    let example =
                        make_example(mapping, query_object, base_order, cycle_order, order);
                    match mapping.split {
                        Split::Train => train.push(example),
                        Split::Holdout => holdout.push(example),
                    }

                    let order = rotate_left(alternate_base_order(), cycle_order as usize);
                    order_generalization.push(make_example(
                        mapping,
                        query_object,
                        alternate_base_order(),
                        cycle_order,
                        order,
                    ));
                }
            }
        }
        let dataset = Self {
            mappings,
            train,
            holdout,
            order_generalization,
        };
        debug_assert!(dataset.validate().is_ok());
        dataset
    }

    pub fn examples(&self, split: Split) -> &[Example] {
        match split {
            Split::Train => &self.train,
            Split::Holdout => &self.holdout,
        }
    }

    pub fn order_generalization_examples(&self) -> &[Example] {
        &self.order_generalization
    }

    /// Return an epoch's deterministic permutation of training-example indices.
    pub fn epoch_indices(&self, epoch: usize, schedule: SharedSchedule) -> Vec<usize> {
        let mut indices: Vec<_> = (0..self.train.len()).collect();
        let mut state = mix64(schedule.seed ^ (epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for i in (1..indices.len()).rev() {
            state = splitmix64_next(&mut state);
            let j = (state as usize) % (i + 1);
            indices.swap(i, j);
        }
        indices
    }

    /// Batch `update` in the shared, endlessly cycled epoch schedule. With the
    /// pre-registered batch size 8, each 192-example epoch is consumed once
    /// before the next independently shuffled epoch begins.
    pub fn batch_for_update(&self, update: usize, schedule: SharedSchedule) -> Vec<Example> {
        assert!(schedule.batch_size > 0, "batch size must be nonzero");
        assert!(!self.train.is_empty(), "training split must be nonempty");
        let start = update.saturating_mul(schedule.batch_size);
        (0..schedule.batch_size)
            .map(|offset| {
                let absolute = start + offset;
                let epoch = absolute / self.train.len();
                let within_epoch = absolute % self.train.len();
                let index = self.epoch_indices(epoch, schedule)[within_epoch];
                self.train[index].clone()
            })
            .collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.mappings.len() != MAPPING_COUNT {
            return Err(format!("expected 24 mappings, got {}", self.mappings.len()));
        }
        if self.train.len() != EXAMPLES_PER_SPLIT || self.holdout.len() != EXAMPLES_PER_SPLIT {
            return Err(format!(
                "expected 192 examples per split, got train={} holdout={}",
                self.train.len(),
                self.holdout.len()
            ));
        }
        if self.order_generalization.len() != MAPPING_COUNT * EXAMPLES_PER_MAPPING {
            return Err(format!(
                "expected {} separate order-generalization examples, got {}",
                MAPPING_COUNT * EXAMPLES_PER_MAPPING,
                self.order_generalization.len()
            ));
        }
        let train_ids: BTreeSet<_> = self
            .train
            .iter()
            .map(|example| example.mapping_id)
            .collect();
        let holdout_ids: BTreeSet<_> = self
            .holdout
            .iter()
            .map(|example| example.mapping_id)
            .collect();
        if !train_ids.is_disjoint(&holdout_ids) || train_ids.len() != 12 || holdout_ids.len() != 12
        {
            return Err("mapping train/holdout split is not disjoint 12/12".into());
        }

        let mut pair_counts = [[[0usize; OBJECT_COUNT]; OBJECT_COUNT]; 2];
        let mut seen_prefixes = BTreeSet::new();
        for example in self.train.iter().chain(&self.holdout) {
            if example.target_position != TARGET_POSITION
                || example.logits_position != LOGITS_POSITION
            {
                return Err(format!(
                    "mapping {} has incorrect target/logit positions",
                    example.mapping_id
                ));
            }
            if example.tokens.len() != SEQUENCE_LEN
                || example.tokens[0] != BOS
                || example.tokens[9] != QUERY
            {
                return Err(format!(
                    "mapping {} has invalid token framing",
                    example.mapping_id
                ));
            }
            if example.tokens[10] != OBJECT_BASE + i64::from(example.query_object) {
                return Err(format!(
                    "mapping {} query object token mismatch",
                    example.mapping_id
                ));
            }
            let split_index = usize::from(example.split == Split::Holdout);
            for (position, object) in example_order(example).into_iter().enumerate() {
                let object_token = example.tokens[1 + position * 2];
                let value_token = example.tokens[2 + position * 2];
                let expected_object = OBJECT_BASE + i64::from(object);
                let expected_value = VALUE_BASE + i64::from(example.mapping[object as usize]);
                if object_token != expected_object || value_token != expected_value {
                    return Err(format!(
                        "mapping {} fact/object-value mismatch",
                        example.mapping_id
                    ));
                }
                pair_counts[split_index][object as usize]
                    [example.mapping[object as usize] as usize] += 1;
            }
            if example.tokens[TARGET_POSITION]
                != VALUE_BASE + i64::from(example.mapping[example.query_object as usize])
            {
                return Err(format!("mapping {} target mismatch", example.mapping_id));
            }
            if !seen_prefixes.insert((example.split, example.tokens[..TARGET_POSITION].to_vec())) {
                return Err("duplicate input prefix inside a split".into());
            }
        }
        for split in 0..2 {
            for object in 0..OBJECT_COUNT {
                for value in 0..OBJECT_COUNT {
                    if pair_counts[split][object][value] != 48 {
                        return Err(format!(
                            "object/value marginal should be 48 examples per split, got {}",
                            pair_counts[split][object][value]
                        ));
                    }
                }
            }
        }
        if !prefix_sets_disjoint(&self.train, &self.holdout) {
            return Err("train/holdout input prefixes overlap".into());
        }
        for example in &self.order_generalization {
            if example.base_order != alternate_base_order()
                || example.split != mapping_split_from_parity(example.parity)
            {
                return Err(
                    "order-generalization example has incorrect order/mapping metadata".into(),
                );
            }
            if example.target_position != TARGET_POSITION
                || example.logits_position != LOGITS_POSITION
            {
                return Err(
                    "order-generalization example has invalid target/logit positions".into(),
                );
            }
            if example.tokens[TARGET_POSITION]
                != VALUE_BASE + i64::from(example.mapping[example.query_object as usize])
            {
                return Err("order-generalization target is inconsistent with its mapping".into());
            }
        }
        if !prefix_sets_disjoint(&self.train, &self.order_generalization)
            || !prefix_sets_disjoint(&self.holdout, &self.order_generalization)
        {
            return Err(
                "order-generalization prefixes overlap canonical evaluation prefixes".into(),
            );
        }
        Ok(())
    }
}

impl Default for Dataset {
    fn default() -> Self {
        Self::new()
    }
}

fn all_mappings() -> Vec<Mapping> {
    let mut permutations = Vec::with_capacity(MAPPING_COUNT);
    let mut values = [0u8, 1, 2, 3];
    permute(&mut values, 0, &mut permutations);
    permutations.sort_unstable();
    permutations
        .into_iter()
        .enumerate()
        .map(|(id, values_by_object)| {
            let parity = permutation_parity(&values_by_object);
            let split = mapping_split_from_parity(parity);
            Mapping {
                id,
                values_by_object,
                parity,
                split,
            }
        })
        .collect()
}

fn mapping_split_from_parity(parity: Parity) -> Split {
    if parity == Parity::Odd {
        Split::Train
    } else {
        Split::Holdout
    }
}

fn permute(values: &mut [u8; OBJECT_COUNT], index: usize, output: &mut Vec<[u8; OBJECT_COUNT]>) {
    if index == OBJECT_COUNT {
        output.push(*values);
        return;
    }
    for next in index..OBJECT_COUNT {
        values.swap(index, next);
        permute(values, index + 1, output);
        values.swap(index, next);
    }
}

fn permutation_parity(values: &[u8; OBJECT_COUNT]) -> Parity {
    let inversions = (0..OBJECT_COUNT)
        .flat_map(|left| (left + 1..OBJECT_COUNT).map(move |right| (left, right)))
        .filter(|&(left, right)| values[left] > values[right])
        .count();
    if inversions % 2 == 0 {
        Parity::Even
    } else {
        Parity::Odd
    }
}

fn make_example(
    mapping: &Mapping,
    query_object: u8,
    base_order: [u8; OBJECT_COUNT],
    cycle_order: u8,
    order: [u8; OBJECT_COUNT],
) -> Example {
    let mut tokens = [0i64; SEQUENCE_LEN];
    tokens[0] = BOS;
    for (position, object) in order.into_iter().enumerate() {
        tokens[1 + position * 2] = OBJECT_BASE + i64::from(object);
        tokens[2 + position * 2] =
            VALUE_BASE + i64::from(mapping.values_by_object[object as usize]);
    }
    tokens[9] = QUERY;
    tokens[10] = OBJECT_BASE + i64::from(query_object);
    tokens[11] = VALUE_BASE + i64::from(mapping.values_by_object[query_object as usize]);
    Example {
        mapping_id: mapping.id,
        mapping: mapping.values_by_object,
        parity: mapping.parity,
        split: mapping.split,
        query_object,
        base_order,
        cycle_order,
        tokens,
        target_position: TARGET_POSITION,
        logits_position: LOGITS_POSITION,
    }
}

fn base_order() -> [u8; OBJECT_COUNT] {
    // Fixed by protocol and independent of the label, mapping, query, split,
    // and model seed. The four rotations cover each object at each position.
    [0, 1, 2, 3]
}

fn alternate_base_order() -> [u8; OBJECT_COUNT] {
    [1, 0, 2, 3]
}

fn rotate_left(mut order: [u8; OBJECT_COUNT], amount: usize) -> [u8; OBJECT_COUNT] {
    order.rotate_left(amount % OBJECT_COUNT);
    order
}

fn example_order(example: &Example) -> [u8; OBJECT_COUNT] {
    rotate_left(example.base_order, example.cycle_order as usize)
}

fn prefix_sets_disjoint(train: &[Example], holdout: &[Example]) -> bool {
    let train_prefixes: BTreeSet<_> = train
        .iter()
        .map(|example| example.tokens[..TARGET_POSITION].to_vec())
        .collect();
    holdout
        .iter()
        .all(|example| !train_prefixes.contains(&example.tokens[..TARGET_POSITION].to_vec()))
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    mix64(*state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_mapping_split_and_marginals_match_protocol() {
        let dataset = Dataset::new();
        dataset.validate().unwrap();
        assert_eq!(
            dataset
                .mappings
                .iter()
                .filter(|m| m.split == Split::Train && m.parity == Parity::Odd)
                .count(),
            12
        );
        assert_eq!(
            dataset
                .mappings
                .iter()
                .filter(|m| m.split == Split::Holdout && m.parity == Parity::Even)
                .count(),
            12
        );
        for split in [Split::Train, Split::Holdout] {
            let mappings: Vec<_> = dataset
                .mappings
                .iter()
                .filter(|m| m.split == split)
                .collect();
            for object in 0..OBJECT_COUNT {
                for value in 0..OBJECT_COUNT {
                    assert_eq!(
                        mappings
                            .iter()
                            .filter(|m| m.values_by_object[object] as usize == value)
                            .count(),
                        3
                    );
                }
            }
        }
    }

    #[test]
    fn cycle_orders_are_unique_balanced_and_independent_of_mapping_and_query() {
        let dataset = Dataset::new();
        let expected_orders: BTreeSet<_> = (0..OBJECT_COUNT)
            .map(|cycle| rotate_left(base_order(), cycle))
            .collect();
        for mapping in &dataset.mappings {
            for query in 0..OBJECT_COUNT as u8 {
                let examples: Vec<_> = dataset
                    .examples(mapping.split)
                    .iter()
                    .filter(|example| {
                        example.mapping_id == mapping.id && example.query_object == query
                    })
                    .collect();
                assert_eq!(examples.len(), 4);
                let mut observed = BTreeSet::new();
                let mut position_counts = [[0usize; OBJECT_COUNT]; OBJECT_COUNT];
                for example in examples {
                    let order = example_order(example);
                    assert_eq!(example.base_order, base_order());
                    assert!(observed.insert(order));
                    for (position, object) in order.into_iter().enumerate() {
                        position_counts[object as usize][position] += 1;
                    }
                }
                for row in position_counts {
                    assert_eq!(row, [1, 1, 1, 1]);
                }
                assert_eq!(observed, expected_orders);
            }
        }
    }

    #[test]
    fn examples_obey_causal_target_and_full_vocabulary_contract() {
        let dataset = Dataset::new();
        for example in dataset.train.iter().chain(&dataset.holdout) {
            assert_eq!(example.tokens.len(), SEQUENCE_LEN);
            assert_eq!(example.tokens[0], BOS);
            assert_eq!(example.tokens[9], QUERY);
            assert_eq!(
                example.tokens[10],
                OBJECT_BASE + i64::from(example.query_object)
            );
            assert!((0..VOCAB_SIZE as i64).contains(&example.tokens[TARGET_POSITION]));
            assert_eq!(example.target_position, 11);
            assert_eq!(example.logits_position, 10);
            assert_eq!(
                example.tokens[TARGET_POSITION],
                VALUE_BASE + i64::from(example.mapping[example.query_object as usize])
            );
        }
    }

    #[test]
    fn alternate_order_diagnostic_is_separate_uniform_and_never_trained() {
        let dataset = Dataset::new();
        assert_eq!(dataset.order_generalization_examples().len(), 24 * 16);
        let expected: BTreeSet<_> = (0..OBJECT_COUNT)
            .map(|cycle| rotate_left(alternate_base_order(), cycle))
            .collect();
        for mapping in &dataset.mappings {
            for query in 0..OBJECT_COUNT as u8 {
                let examples: Vec<_> = dataset
                    .order_generalization
                    .iter()
                    .filter(|example| {
                        example.mapping_id == mapping.id && example.query_object == query
                    })
                    .collect();
                assert_eq!(examples.len(), 4);
                let actual: BTreeSet<_> = examples
                    .iter()
                    .map(|example| example_order(example))
                    .collect();
                assert_eq!(actual, expected);
                assert!(
                    examples
                        .iter()
                        .all(|example| example.base_order == alternate_base_order())
                );
            }
        }
        let order_ids: BTreeSet<_> = dataset
            .order_generalization
            .iter()
            .map(|example| example.mapping_id)
            .collect();
        assert_eq!(order_ids.len(), MAPPING_COUNT);
        assert!(
            dataset
                .train
                .iter()
                .all(|example| example.base_order == base_order())
        );
    }

    #[test]
    fn shared_schedule_is_seed_independent_and_shuffles_whole_epochs() {
        let dataset = Dataset::new();
        let schedule = SharedSchedule::default();
        let a = dataset.epoch_indices(0, schedule);
        let b = dataset.epoch_indices(0, schedule);
        assert_eq!(a, b);
        assert_eq!(a.len(), EXAMPLES_PER_SPLIT);
        let set: BTreeSet<_> = a.iter().copied().collect();
        assert_eq!(set.len(), EXAMPLES_PER_SPLIT);
        assert_ne!(a, dataset.epoch_indices(1, schedule));
        for update in 0..EXAMPLES_PER_SPLIT / schedule.batch_size {
            assert_eq!(
                dataset.batch_for_update(update, schedule).len(),
                schedule.batch_size
            );
        }
        let next_epoch =
            dataset.batch_for_update(EXAMPLES_PER_SPLIT / schedule.batch_size, schedule);
        assert_ne!(
            next_epoch,
            dataset.batch_for_update(
                0,
                SharedSchedule {
                    seed: schedule.seed,
                    batch_size: schedule.batch_size
                }
            )
        );
    }
}
