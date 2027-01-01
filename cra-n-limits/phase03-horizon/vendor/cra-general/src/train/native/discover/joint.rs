//! Joint adaptation and inference through one event encoder. No task labels,
//! answer table, or decoder for the experimental alphabet live here.
use super::*;
use crate::{
    Error, Result, core::evolution::ReadMode, lm::working::EventBatch, train::ports::PairRule,
};

impl Plastic {
    pub fn train_stream(&mut self, batch: &EventBatch, y: &[i64], lr: f64) -> Result<f64> {
        let Encoder::Cra(t, f, k) = &mut self.base else {
            return Err(Error::Value("need event encoder".into()));
        };
        Ok(t.train_events(&[], batch, y, f.mode(*k), lr)?.loss)
    }
    pub fn train_pair(
        &mut self,
        evidence: &Evidence,
        batch: &EventBatch,
        y: &[i64],
        lr: f64,
        rule: PairRule,
    ) -> Result<[f64; 5]> {
        let rows = evidence.rows(self.shape());
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| Error::Shape("missing graph".into()))?;
        if rows.is_empty() || graph.spec.continuous {
            return Err(Error::Shape("need observed local relations".into()));
        }
        let Encoder::Cra(t, f, k) = &mut self.base else {
            return Err(Error::Value("need event encoder".into()));
        };
        let mut dg = vec![];
        let obs = signal::events(&signal::atoms())?;
        let info = t.paired_objective(&obs, (batch, y), f.mode(*k), lr, rule, |x| {
            let (v, dx, g) = graph.objective(rows, x);
            dg = g;
            (v, dx)
        })?;
        self.apply_graph(lr, dg);
        Ok(info)
    }
    /// Control for whether gradients from the graph must reach the common representation.
    pub fn graph_only(&mut self, table: &Evidence, lr: f64) -> f64 {
        let rows = table.rows(self.shape());
        let (loss, _, dg) = self
            .graph
            .as_ref()
            .unwrap()
            .objective(rows, &self.base.signals());
        self.apply_graph(lr, dg);
        loss
    }
    pub fn picture(&self, read: Option<Read>) -> JointFile {
        JointFile {
            family: self.base.family(),
            key: self.base.routing_key(),
            weights: self.base.weights(),
            read,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointFile {
    pub family: Family,
    pub key: u64,
    pub weights: BTreeMap<String, Vec<f64>>,
    pub read: Option<Read>,
}
impl JointFile {
    pub fn sizes(&self) -> [usize; 3] {
        let (g, c) = match &self.read {
            Some(Read::Network(g, c)) => (g.params.len(), c.scalars()),
            None => (0, 0),
            #[cfg(feature = "anchor")]
            _ => unreachable!(),
        };
        [self.weights.values().map(Vec::len).sum(), g, c]
    }
    pub fn open(self) -> Result<Joint> {
        if !matches!(self.family, Family::Prior | Family::Heads)
            || self.key != 0
            || self.sizes()[0] != 2175
            || self.sizes().iter().sum::<usize>() > CAP
        {
            return Err(Error::Value("invalid shared event encoder".into()));
        }
        // A frozen inference model. No Adam buffers or independent copy per capability.
        let mut lm = GeneralCraLm::fresh(V, W, 5, 0)?;
        if self.weights.len() != lm.weights().iter().count() {
            return Err(Error::Shape("missing weights".into()));
        }
        for (name, data) in self.weights {
            let x = lm
                .weights_mut()
                .tensor_mut(&name)
                .ok_or_else(|| Error::Shape(name.clone()))?
                .data_mut();
            if x.len() != data.len() || !data.iter().all(|x| x.is_finite()) {
                return Err(Error::Shape(name));
            }
            x.copy_from_slice(&data);
        }
        let mode = self.family.mode(self.key);
        let graph = self.read.map(|read| Deploy {
            family: self.family,
            routing_key: self.key,
            read,
            base: Default::default(),
        });
        let features = if graph.is_some() {
            lm.port_signals(mode)?
        } else {
            Vec::new()
        };
        let compact = if matches!(self.family,Family::Prior|Family::Heads) {
            let mut kernel=super::horizon::scan::Kernel::new(&lm)?;
            kernel.prior=self.family==Family::Prior;
            Some(kernel)
        } else {None};
        Ok(Joint {
            compact,
            lm,
            mode,
            graph,
            features,
        })
    }
}
pub struct Joint {
    compact:Option<super::horizon::scan::Kernel>,
    lm: GeneralCraLm,
    mode: WorkingMode,
    graph: Option<Deploy>,
    features: Vec<f64>,
}
impl Joint {
    pub fn compact_size(&self)->usize{
        self.feature_bytes()+self.compact.as_ref().map_or(0,std::mem::size_of_val)
    }
    pub fn compact(&self,b:&EventBatch,window:usize)->Result<(Vec<u8>,usize)>{
        if let Some(k)=&self.compact {k.respond(&self.lm,b,window)}else{self.recall(b,window)}
    }
    pub fn feature_bytes(&self) -> usize {
        self.features.len() * 8
    }
    pub fn has_graph(&self) -> bool {
        self.graph.is_some()
    }
    pub fn predict(&self, q: &Query, probe: Intervention) -> Result<Vec<Pair>> {
        if q.context as usize >= signal::Z
            || q.frames.is_empty()
            || q.frames.iter().flatten().any(|&x| x as usize >= signal::N)
        {
            return Err(Error::Shape("invalid frame stream".into()));
        }
        let g = self
            .graph
            .as_ref()
            .ok_or_else(|| Error::Shape("no graph".into()))?;
        Ok(g.predict(&self.features, q, probe).0)
    }
    pub fn recall(&self, batch: &EventBatch, window: usize) -> Result<(Vec<u8>, usize)> {
        if batch.steps.is_empty() || window == 0 {
            return Err(Error::Shape("empty query".into()));
        }
        let mut prev = None;
        let mut peak = 0;
        for steps in batch.steps.chunks(4) {
            let part = EventBatch {
                events: batch.events.clone(),
                steps: steps.to_vec(),
            };
            let next = self.lm.continue_events_with_window(
                &part,
                ReadMode::Full,
                self.mode,
                prev.as_ref(),
                window,
            )?;
            peak = peak.max(next.attention_cache_bytes());
            prev = Some(next);
        }
        let f = prev.unwrap();
        let mut result = vec![];
        for row in f.logits().data().chunks_exact(V) {
            if row.iter().any(|v| !v.is_finite()) {
                return Err(Error::Value("invalid stream logits".into()));
            }
            result.push(
                row.iter()
                    .enumerate()
                    .max_by(|x, y| x.1.total_cmp(y.1))
                    .unwrap()
                    .0 as u8,
            );
        }
        Ok((result, peak))
    }
    /// Fixed, public wiring control. Every argument is a query, never an
    /// answer or a fallback. A token outside the graph alphabet abstains.
    pub fn compose(
        &self,
        context: u8,
        inputs: &EventBatch,
        window: usize,
        probe: Intervention,
    ) -> Result<Composed> {
        // Chunk the batch axis only. Each argument retains its entire time axis.
        let count = inputs.steps.first().map_or(0, Vec::len);
        if count == 0 || count > 128 || inputs.steps.iter().any(|v| v.len() != count) {
            return Err(Error::Shape("ragged or oversized stream".into()));
        }
        let mut ids = Vec::with_capacity(count);
        let mut cache = 0;
        for start in (0..count).step_by(16) {
            let stop = (start + 16).min(count);
            let part = EventBatch {
                events: inputs.events.clone(),
                steps: inputs
                    .steps
                    .iter()
                    .map(|row| row[start..stop].to_vec())
                    .collect(),
            };
            let (values, bytes) = self.recall(&part, window)?;
            ids.extend(values);
            cache = cache.max(bytes);
        }
        let (pairs, tail) = ids.as_chunks::<2>();
        if !tail.is_empty() || pairs.is_empty() {
            return Err(Error::Shape("incomplete pair".into()));
        }
        let out = if ids.iter().any(|&x| x as usize >= signal::N) {
            None
        } else {
            Some(self.predict(
                &Query {
                    context,
                    frames: pairs.to_vec(),
                },
                probe,
            )?)
        };
        Ok(Composed {
            inputs: ids,
            outputs: out,
            cache,
        })
    }
}
pub struct Composed {
    pub inputs: Vec<u8>,
    pub outputs: Option<Vec<Pair>>,
    pub cache: usize,
}

/// Anchor a previously learned interface in activation space. The stored
/// target is a short, continuous activation trace, not a table of answers.
/// No graph, calibration value or other parameter changes outside this encoder.
impl Plastic {
    pub fn preserve_and_learn(
        &mut self,
        anchor: &[f64],
        batch: &EventBatch,
        labels: &[i64],
        strength: f64,
        lr: f64,
    ) -> Result<[f64; 5]> {
        let Encoder::Cra(t, f, k) = &mut self.base else {
            return Err(Error::Value("need event encoder".into()));
        };
        let obs = signal::events(&signal::atoms())?;
        if !strength.is_finite()
            || strength < 0.
            || anchor.len() != signal::N * signal::Z * signal::V
            || !anchor.iter().all(|v| v.is_finite())
        {
            return Err(Error::Value("invalid prior activation trace".into()));
        }
        t.paired_objective(
            &obs,
            (batch, labels),
            f.mode(*k),
            lr,
            PairRule::Mean,
            |current| {
                let scale = strength / current.len() as f64;
                let mut l = 0.;
                let d = current
                    .iter()
                    .zip(anchor)
                    .map(|(x, y)| {
                        let e = x - y;
                        l += e * e;
                        2. * scale * e
                    })
                    .collect();
                (l * scale, d)
            },
        )
    }
}
