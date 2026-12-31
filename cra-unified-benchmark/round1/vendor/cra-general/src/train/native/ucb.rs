//! UCB scalar input path. All learned methods, graph execution and memory
//! live inside CRA. The environment supplies only one real outcome per step.
use super::*;
use crate::lm::relation::DeltaTrace;
use serde_json::{Value, json};
#[derive(Serialize, Deserialize)]
pub struct Stream {
    full: bool,
    channel: usize,
    past: Vec<[f64; 2]>,
    trace: DeltaTrace,
    pending: Option<Acquired>,
    wins: usize,
    saved: Vec<Acquired>,
}
impl Stream {
    pub fn new(full: bool, channel: usize) -> Result<Self> {
        Ok(Self {
            full,
            channel,
            past: vec![],
            trace: if full {
                DeltaTrace::with_history(32, channel)?
            } else {
                DeltaTrace::new(32, channel)?
            },
            pending: None,
            wins: 0,
            saved: vec![],
        })
    }
    pub fn bytes(&self) -> usize {
        serde_json::to_vec(self).unwrap().len()
    }
}
fn token(x: f64) -> i64 {
    (x.round() as i64).rem_euclid(30)
}
impl NativeCra {
    pub fn ucb_archive(&mut self, archive: Archive) {
        self.state.archive = archive;
    }
    pub fn ucb_history(&self) -> Result<Vec<u8>> {
        self.model().snapshot()
    }
    pub fn ucb_restore(&mut self, data: &[u8]) -> Result<()> {
        self.trainer.model.restore(data)
    }
    pub fn ucb_reset(&mut self, s: &mut Stream) -> Result<()> {
        let mut next = Stream::new(s.full, s.channel)?;
        next.saved = std::mem::take(&mut s.saved);
        if let Some(g) = self.state.task.take() {
            next.saved.push(g);
        }
        *s = next;
        Ok(())
    }
    pub fn ucb_predict(&self, s: &Stream, x: f64) -> Result<(f64, bool)> {
        if s.full
            && let Some(g) = &self.state.task
        {
            let net = self.components()?.0;
            if let Some(y) = g.predict(&net, &[x]).filter(|z| z.is_finite()) {
                return Ok((y, true));
            }
        }
        Ok((self.model().predict_relation(s.channel, &[x])?, false))
    }
    pub fn ucb_counts(&self, s: &Stream) -> [usize; 5] {
        let e = self.model().evolution();
        let n = self.nodes()
            + s.pending
                .iter()
                .chain(&s.saved)
                .map(Acquired::nodes)
                .sum::<usize>()
            + self.state.archive.stored_nodes();
        [e.units().len(), e.edges().count(), n, 2 * n, self.nodes()]
    }
    pub fn ucb_choose(&self, s: &Stream, options: &[f64]) -> Result<(usize, Value)> {
        if !s.full {
            return Ok((0, Value::Null));
        }
        let recent: Vec<_> = s.past.iter().rev().take(4).rev().collect();
        let data = recent
            .iter()
            .flat_map(|r| [s.channel as i64, token(r[0]), token(r[1])])
            .collect();
        let batch = EventBatch {
            events: TokenBatch::from_i64(vec![recent.len(), 3], data, None)?,
            steps: (0..recent.len()).map(|i| vec![i as u32]).collect(),
        };
        let wm = self
            .model()
            .forward_events(&batch, ReadMode::Full, WorkingMode::Learned)?;
        let scores: Vec<_> = options
            .iter()
            .map(|x| wm.logits().data()[token(*x) as usize])
            .collect();
        let i = (0..scores.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .ok_or_else(invalid)?;
        Ok((
            i,
            json!({"working_logits":scores,"working_state":wm.state(recent.len()-1).unwrap().data()}),
        ))
    }
    pub fn ucb_learn(&mut self, s: &mut Stream, x: f64, y: f64) -> Result<Value> {
        let mut event = json!({});
        let raw = self.trainer.model.observe_relation(&mut s.trace, &[x], y)?;
        event["prior"] = json!(raw);
        if !s.full {
            return Ok(event);
        }
        let net = self.components()?.0;
        let ids = vec![s.channel as i64, token(x)];
        let batch = TokenBatch::from_i64(vec![1, 2], ids, None)?;
        let f = self.model().forward(&batch)?;
        event["evolution"] = json!(self.trainer.model.observe(f, token(y))?);
        s.past.push([x, y]);
        if let Some(g) = &self.state.task
            && g.predict(&net, &[x]) != Some(y)
        {
            self.state.task = None;
            event["revoked"] = json!(true);
        }
        if let Some(g) = s.pending.take() {
            let p = g.predict(&net, &[x]);
            event["check"] = json!([p, y]);
            if p == Some(y) {
                s.wins += 1;
                if s.wins == 2 {
                    self.state.task = Some(g);
                    event["accepted"] = json!(true);
                } else {
                    s.pending = Some(g)
                }
            } else {
                event["rejected"] = json!(true);
            }
        }
        if self.state.task.is_none() && s.pending.is_none() && matches!(s.past.len(), 9 | 11) {
            let (candidate, log) = self.state.archive.scalar_proposal(
                &net,
                &s.past[s.past.len() - 9..],
                &s.saved,
                if s.past.len() == 9 { 30000 } else { 120000 },
            );
            event["search"] = json!(log);
            event["proposal"] = json!(candidate);
            s.wins = 0;
            s.pending = candidate.filter(|g| {
                s.past
                    .iter()
                    .all(|[a, b]| g.predict(&net, &[*a]) == Some(*b))
            });
            event["consistent"] = json!(s.pending.is_some());
        }
        Ok(event)
    }
}
