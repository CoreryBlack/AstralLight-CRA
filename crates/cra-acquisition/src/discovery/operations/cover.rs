//! Bounded set cover over predicted effects. The planner has no access to
//! answers. A caller must recheck the remaining effects after each query.
use std::{cmp::Reverse, collections::BTreeMap};

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub questions: Vec<u8>,
    pub visits: usize,
    pub exhausted: bool,
}

fn bits(mut set: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if set == 0 {
            return None;
        }
        let bit = set.trailing_zeros() as u8;
        set &= set - 1;
        Some(bit)
    })
}

struct Effects {
    rows: [u64; 64],
    columns: [u64; 64],
    questions: u64,
}

impl Effects {
    fn build(offers: &[(u8, u64)], goal: u64) -> Option<Self> {
        let mut rows = [0; 64];
        let mut columns = [0; 64];
        let mut questions = 0;
        for &(id, mask) in offers {
            let row = rows.get_mut(id as usize)?;
            let relevant = mask & goal;
            // A repeated identifier must have a single unambiguous effect.
            if questions & (1 << id) != 0 && *row != relevant {
                return None;
            }
            questions |= 1 << id;
            *row = relevant;
            for c in bits(relevant) {
                columns[c as usize] |= 1 << id;
            }
        }
        if bits(goal).any(|c| columns[c as usize] == 0) {
            return None;
        }
        Some(Self {
            rows,
            columns,
            questions,
        })
    }

    fn priority(&self, q: u8, left: u64) -> (u32, u32, Reverse<u8>) {
        let gain = self.rows[q as usize] & left;
        let rarity = bits(gain)
            .map(|c| 4096 / self.columns[c as usize].count_ones())
            .sum();
        (gain.count_ones(), rarity, Reverse(q))
    }

    // Used for the initial upper bound and again on the final cover, so
    // execution order need not follow the rarest-column branching order.
    fn greedy(&self, mut left: u64, pool: u64) -> Vec<u8> {
        let mut order = Vec::new();
        while left != 0 {
            let q = bits(pool)
                .max_by_key(|&q| self.priority(q, left))
                .expect("complete cover");
            debug_assert_ne!(left & self.rows[q as usize], 0);
            left &= !self.rows[q as usize];
            order.push(q);
        }
        order
    }

    fn bound_and_pivot(&self, left: u64) -> (usize, u64) {
        let gain = bits(self.questions)
            .map(|q| (self.rows[q as usize] & left).count_ones())
            .max()
            .expect("nonempty cover");
        let volume = left.count_ones().div_ceil(gain) as usize;
        let mut columns: Vec<_> = bits(left).map(|c| self.columns[c as usize]).collect();
        columns.sort_unstable_by_key(|c| (c.count_ones(), *c));
        // Obligations with disjoint sets of providers require distinct asks.
        let mut taken = 0;
        let mut independent = 0;
        for &c in &columns {
            if c & taken == 0 {
                taken |= c;
                independent += 1;
            }
        }
        (volume.max(independent), columns[0])
    }
}

struct Search {
    best: u64,
    visits: usize,
    limit: usize,
    exhausted: bool,
    depths: BTreeMap<u64, u32>,
}

impl Search {
    fn visit(&mut self, effects: &Effects, left: u64, chosen: u64) {
        if self.visits >= self.limit {
            self.exhausted = true;
            return;
        }
        self.visits += 1;
        let depth = chosen.count_ones();
        if left == 0 {
            if depth < self.best.count_ones() {
                self.best = chosen;
            }
            return;
        }
        // Chosen questions have zero gain on every remaining obligation.
        // Thus equal residuals have the same possible continuations.
        if depth + 1 >= self.best.count_ones()
            || self.depths.get(&left).is_some_and(|&d| d <= depth)
        {
            return;
        }
        self.depths.insert(left, depth);
        let (bound, pivot) = effects.bound_and_pivot(left);
        let floor = depth as usize + bound;
        if floor >= self.best.count_ones() as usize {
            return;
        }
        let mut branches: Vec<_> = bits(pivot).collect();
        branches.sort_unstable_by_key(|&q| Reverse(effects.priority(q, left)));
        for q in branches {
            self.visit(effects, left & !effects.rows[q as usize], chosen | (1 << q));
            if self.exhausted || floor >= self.best.count_ones() as usize {
                break;
            }
        }
    }
}

/// Return a complete cover or None for an impossible goal / malformed offer.
/// The limit counts search nodes, including the root, after greedy planning.
/// When exhausted, the plan is feasible but may be longer than necessary.
pub(super) fn plan(offers: &[(u8, u64)], goal: u64, limit: usize) -> Option<Plan> {
    let effects = Effects::build(offers, goal)?;
    let greedy = effects.greedy(goal, effects.questions);
    let mut best = greedy.iter().fold(0u64, |mask, &q| mask | (1 << q));
    for &q in greedy.iter().rev() {
        let others = best & !(1 << q);
        if bits(goal).all(|c| effects.columns[c as usize] & others != 0) {
            best = others;
        }
    }
    let mut search = Search {
        best,
        visits: 0,
        limit,
        exhausted: false,
        depths: BTreeMap::new(),
    };
    if goal != 0 {
        search.visit(&effects, goal, 0);
    }
    Some(Plan {
        questions: effects.greedy(goal, search.best),
        visits: search.visits,
        exhausted: search.exhausted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(offers: &[(u8, u64)], mut left: u64, result: &Plan) {
        for q in &result.questions {
            let mask = offers.iter().find(|(id, _)| id == q).unwrap().1;
            assert_ne!(left & mask, 0);
            left &= !mask;
        }
        assert_eq!(left, 0);
    }

    #[test]
    fn bounds_and_ambiguous_offers() {
        assert!(plan(&[], 0, 0).unwrap().questions.is_empty());
        assert!(plan(&[(0, 1)], 3, 10).is_none());
        assert!(plan(&[(64, 1)], 1, 1).is_none());
        assert!(plan(&[(0, 1), (0, 2)], 3, 1).is_none());
        let offers = [(63, 1 << 63), (63, 1 << 63), (0, 2)];
        assert_eq!(plan(&offers, 1 << 63, 2).unwrap().questions, [63]);
    }

    #[test]
    fn truncation_keeps_a_cover_search_shrinks_it() {
        let mut offers = [
            (0, 0b001111),
            (1, 0b010000),
            (2, 0b100000),
            (3, 0b010011),
            (4, 0b101100),
        ];
        for limit in 0..=1 {
            let approx = plan(&offers, 63, limit).unwrap();
            assert!(approx.exhausted);
            assert_eq!(approx.visits, limit);
            assert_eq!(approx.questions.len(), 3);
            check(&offers, 63, &approx);
        }
        let exact = plan(&offers, 63, 100).unwrap();
        assert_eq!(exact.questions, [3, 4]);
        assert!(!exact.exhausted);
        offers.reverse();
        assert_eq!(plan(&offers, 63, 100).unwrap(), exact);
    }

    #[test]
    fn all_small_covers_match_an_exhaustive_reference() {
        for code in 0..4096u64 {
            let offers: Vec<_> = (0..4).map(|q| (q, (code >> (q * 3)) & 7)).collect();
            let optimal = (0..16u64)
                .filter(|&qs| bits(qs).fold(0, |union, q| union | offers[q as usize].1) == 7)
                .map(u64::count_ones)
                .min();
            let result = plan(&offers, 7, 100);
            if let Some(ref r) = result {
                check(&offers, 7, r);
                assert!(!r.exhausted);
            }
            assert_eq!(result.map(|r| r.questions.len() as u32), optimal);
        }
    }

    #[test]
    fn joint_projection_cover_reaches_the_volume_bound() {
        let mut offers = vec![];
        for q in 0..64u8 {
            let (a, b, c) = (q / 16, q / 4 % 4, q % 4);
            if (a + b + c) % 4 != 0 {
                offers.push((
                    q,
                    (1 << (4 * a + b)) | (1 << (16 + 4 * b + c)) | (1 << (32 + 4 * c + a)),
                ));
            }
        }
        let goal = (1 << 48) - 1;
        let result = plan(&offers, goal, 1024).unwrap();
        check(&offers, goal, &result);
        assert_eq!(result.questions.len(), 16);
        assert!(!result.exhausted);
    }
}
