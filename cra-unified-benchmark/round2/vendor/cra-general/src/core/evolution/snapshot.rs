//! A portable, bounded account of real activations. Reconstruct all derived
//! receptive fields and verify the corresponding contact graph on reload.
use super::{
    Edge, Evolution,
    contact::Synapse,
    memory::{
        MAX_CONTACT_VALUES, MAX_EVENTS, MAX_ROLES, MAX_UNITS, MAX_VALUES, Population, Trace, Unit,
        WINDOW,
    },
};
use crate::{CoreConfig, Error, Result, Weights};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

const MAGIC: &[u8; 8] = b"CRAGROW1";
pub(crate) const LIMIT: usize = 64 * 1024 * 1024;

pub(crate) fn identity(weights: &Weights, domain: &[u8], dims: &[usize]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(domain);
    for &x in dims {
        h.update((x as u64).to_le_bytes());
    }
    for (name, t) in weights.iter() {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        for x in t.data() {
            h.update(x.to_le_bytes());
        }
    }
    h.finalize().into()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    clock: u64,
    next_id: u64,
    units: Vec<(u64, Vec<Trace>)>,
    links: Vec<(Edge, Synapse)>,
    #[serde(default, skip_serializing_if = "super::discovery::Inquiry::is_default")]
    inquiry: super::discovery::Inquiry,
}

fn invalid() -> Error {
    Error::Value("invalid or incompatible native activity".into())
}

impl Evolution {
    pub(crate) fn encode(&self, tag: [u8; 32]) -> Result<Vec<u8>> {
        let p = &self.population;
        let r = Record {
            clock: p.clock,
            inquiry: p.inquiry.clone(),
            next_id: p.next_id,
            units: p.units.iter().map(|u| (u.id, u.rows.clone())).collect(),
            links: p.links.iter().map(|(&e, s)| (e, s.clone())).collect(),
        };
        let mut bytes = MAGIC.to_vec();
        bytes.extend(tag);
        serde_json::to_writer(&mut bytes, &r).map_err(|_| invalid())?;
        bytes.extend(Sha256::digest(&bytes));
        if bytes.len() > LIMIT {
            return Err(invalid());
        }
        Ok(bytes)
    }

    pub(crate) fn decode(tag: [u8; 32], c: &CoreConfig, bytes: &[u8]) -> Result<Self> {
        if !(72..=LIMIT).contains(&bytes.len()) || &bytes[..8] != MAGIC || bytes[8..40] != tag {
            return Err(invalid());
        }
        let (stored, sum) = bytes.split_at(bytes.len() - 32);
        if Sha256::digest(stored)[..] != *sum {
            return Err(invalid());
        }
        let r: Record = serde_json::from_slice(&stored[40..]).map_err(|_| invalid())?;
        if r.clock > MAX_EVENTS
            || r.next_id > r.clock
            || (r.clock == 0) != r.units.is_empty()
            || r.units.len() > MAX_UNITS
            || r.links.len() > MAX_UNITS * MAX_UNITS * MAX_ROLES
        {
            return Err(invalid());
        }
        let mut population = Population {
            clock: r.clock,
            inquiry: r.inquiry,
            next_id: r.next_id,
            ..Default::default()
        };
        let mut stamps = BTreeSet::new();
        let mut scalars = 0usize;
        for (id, rows) in r.units {
            if id == 0
                || id > r.next_id
                || population.units.last().is_some_and(|u| u.id >= id)
                || !(1..=WINDOW).contains(&rows.len())
                || rows.windows(2).any(|x| x[0].when >= x[1].when)
            {
                return Err(invalid());
            }
            for t in &rows {
                scalars += t.keys.len() + t.pair.len() + t.effect.len();
                if scalars > MAX_VALUES
                    || t.width != c.width
                    || t.keys.len() % t.width != 0
                    || !(2..=MAX_ROLES.min(c.max_tokens)).contains(&t.arity())
                    || t.keys.len() != rows[0].keys.len()
                    || t.pair.len() != usize::from(t.arity() == 2) * c.width
                    || t.effect.len() != c.width + c.input_width
                    || t.when == 0
                    || t.when > r.clock
                    || !stamps.insert(t.when)
                    || t.keys
                        .iter()
                        .chain(&t.pair)
                        .chain(&t.effect)
                        .any(|x| !x.is_finite() || x.abs() > 1e60)
                {
                    return Err(invalid());
                }
            }
            let u = Unit::new(id, rows);
            if !u.read.surprise.is_finite() || u.read.contrast.iter().any(|x| !x.is_finite()) {
                return Err(invalid());
            }
            population.units.push(u);
        }
        population.reconnect();
        if population.links.len() != r.links.len() {
            return Err(invalid());
        }
        let mut contacts = 0;
        let mut episodes = 0;
        for ((edge, slot), (saved, mut s)) in population.links.iter_mut().zip(r.links) {
            contacts += s.scalars();
            episodes += s.recall.scalars();
            if *edge != saved
                || contacts > MAX_CONTACT_VALUES
                || episodes > super::memory::MAX_RECALL_VALUES
                || !s.valid(c.width, r.clock)
                || (c.slots != 0 && s.samples() != 0)
            {
                return Err(invalid());
            }
            s.recall.rebuild();
            *slot = s;
        }
        if !population
            .inquiry
            .valid(&population, c.input_width, c.width, c.max_tokens)
        {
            return Err(invalid());
        }
        for case in &mut population.inquiry.cases {
            case.partition = super::contrast::Partition::build(&case.orders);
        }
        Ok(Self {
            population,
            ..Default::default()
        })
    }
}
