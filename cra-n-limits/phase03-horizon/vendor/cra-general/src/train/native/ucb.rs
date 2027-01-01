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
        self.scalar_update(s, x, y, true)
    }
    fn scalar_update(&mut self, s: &mut Stream, x: f64, y: f64, evolve: bool) -> Result<Value> {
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
        if evolve {
            event["evolution"] = json!(self.trainer.model.observe(f, token(y))?);
        }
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

#[derive(Serialize, Deserialize)]
pub struct Life {
    warm: Vec<Acquired>,
    streams: Vec<Stream>,
    graphs: Vec<Option<Acquired>>,
    rows: Vec<Vec<[f64; 3]>>,
    reuse: bool,
    evolve: bool,
}
impl Life {
    pub fn new(old: Stream, reuse: bool, transfer: bool, evolve: bool) -> Result<Self> {
        let mut streams = vec![];
        for c in 0..5 {
            let mut s = Stream::new(old.full, c)?;
            if !transfer {
                s.trace = DeltaTrace::new(32, c)?;
            }
            streams.push(s);
        }
        Ok(Self {
            warm: old.saved,
            streams,
            graphs: vec![None; 5],
            rows: vec![vec![]; 5],
            reuse,
            evolve,
        })
    }
    pub fn recall(&self, c: usize, i: usize) -> [f64; 3] {
        self.rows[c][i]
    }
}
impl NativeCra {
    pub fn life_counts(&self, l: &Life) -> [usize; 5] {
        let mut a = self.ucb_counts(&l.streams[0]);
        let n = l
            .graphs
            .iter()
            .flatten()
            .map(Acquired::nodes)
            .sum::<usize>();
        a[2] += n
            + l.warm.iter().map(Acquired::nodes).sum::<usize>()
            + l.streams
                .iter()
                .skip(1)
                .filter_map(|s| s.pending.as_ref())
                .map(Acquired::nodes)
                .sum::<usize>();
        a[3] = 2 * a[2];
        a[4] = n;
        a
    }
    pub fn life_predict(&self, l: &Life, c: usize, x: &[f64], bypass: bool) -> Result<(f64, bool)> {
        if !bypass
            && let Some(g) = &l.graphs[c]
            && let Some(y) = g
                .predict(&self.components()?.0, x)
                .filter(|z| z.is_finite())
        {
            return Ok((y, true));
        }
        Ok((self.model().predict_relation(c, x)?, false))
    }
    pub fn life_choose(&self, l: &Life, c: usize, q: &[[f64; 2]]) -> Result<(usize, Value)> {
        self.ucb_choose(
            &l.streams[c],
            &q.iter().map(|r| r[0] + 3. * r[1]).collect::<Vec<_>>(),
        )
    }
    pub fn life_learn(&mut self, l: &mut Life, c: usize, x: &[f64], y: f64) -> Result<Value> {
        self.trial(l, c, x, y, "main", &[])
    }
    pub fn trial(
        &mut self,
        l: &mut Life,
        c: usize,
        x: &[f64],
        y: f64,
        mode: &str,
        plan: &[[usize; 3]],
    ) -> Result<Value> {
        let row = [x[0], *x.get(1).unwrap_or(&0.), y];
        if l.streams[c].full {
            l.rows[c].push(row);
        }
        if x.len() == 1 {
            self.state.task = l.graphs[c].take();
            let s = &mut l.streams[c];
            s.saved = l.warm.clone();
            if l.reuse {
                s.saved.extend(l.graphs.iter().flatten().cloned());
            }
            let result = self.scalar_update(s, x[0], y, l.evolve);
            s.saved.clear();
            l.graphs[c] = self.state.task.take();
            return result;
        }
        let mut event =
            json!({"prior":self.trainer.model.observe_relation(&mut l.streams[c].trace,x,y)?});
        if !l.streams[c].full {
            return Ok(event);
        }
        let net = self.components()?.0;
        let s = &mut l.streams[c];
        let batch =
            TokenBatch::from_i64(vec![1, 3], vec![c as i64, token(x[0]), token(x[1])], None)?;
        let f = self.model().forward(&batch)?;
        if l.evolve {
            event["evolution"] = json!(self.trainer.model.observe(f, token(y))?);
        }
        s.past.push([x[0] + 3. * x[1], y]);
        if let Some(g) = &l.graphs[c]
            && g.predict(&net, x) != Some(y)
        {
            l.graphs[c] = None;
            event["revoked"] = json!(true);
        }
        if let Some(g) = s.pending.take() {
            let p = g.predict(&net, x);
            event["check"] = json!([p, y]);
            if p == Some(y) {
                s.wins += 1;
                if s.wins == 2 {
                    l.graphs[c] = Some(g);
                    event["accepted"] = json!(true);
                } else {
                    s.pending = Some(g)
                }
            } else {
                event["rejected"] = json!(true);
            }
        }
        let rows = &l.rows[c];
        let n = rows.len();
        if l.graphs[c].is_none() && l.streams[c].pending.is_none() && matches!(n, 9 | 11) {
            if mode == "blocked" {
                return Ok(event);
            }
            if mode == "residual" {
                let misses = rows
                    .iter()
                    .filter(|r| self.model().predict_relation(c, &r[..2]).unwrap().round() != r[2])
                    .count();
                event["misses"] = json!(misses);
                if misses == 0 {
                    return Ok(event);
                }
            }
            if !plan.is_empty() {
                let candidate = Acquired::supplied(plan);
                let valid = rows
                    .iter()
                    .all(|r| candidate.predict(&net, &r[..2]) == Some(r[2]));
                event["supplied"] = json!(candidate);
                event["consistent"] = json!(valid);
                l.streams[c].wins = 0;
                if valid {
                    l.streams[c].pending = Some(candidate)
                }
                return Ok(event);
            }
            let mut ids = vec![];
            let mut saved = vec![];
            if l.reuse {
                for (i, g) in l.graphs.iter().enumerate() {
                    if let Some(g) = g {
                        saved.push(g);
                        ids.push(i);
                    }
                }
            }
            saved.extend(&l.warm);
            let (candidate, log, used) = self.state.archive.pair_proposal(
                &net,
                &rows[n - 9..],
                &saved,
                if n == 9 { 30000 } else { 120000 },
            );
            event["search"] = json!(log);
            event["proposal"] = json!(candidate);
            event["imports"] = json!(used);
            event["prior_channels"] = json!(ids);
            let s = &mut l.streams[c];
            s.wins = 0;
            s.pending =
                candidate.filter(|g| rows.iter().all(|r| g.predict(&net, &r[..2]) == Some(r[2])));
            event["consistent"] = json!(s.pending.is_some());
        }
        Ok(event)
    }
}

impl NativeCra {
    pub fn extend_ports(&self, l: &mut Life, frozen: bool, reuse: bool) {
        let n = self.model().config().max_tokens;
        assert!(n >= 8, "position bank collision: {n}");
        assert_eq!(l.streams.len(), 5);
        for i in 5..7 {
            l.streams.push(Stream::new(l.streams[0].full, i).unwrap());
            l.rows.push(vec![]);
            l.graphs.push(None);
        }
        l.evolve = !frozen;
        l.reuse = reuse;
    }
}
impl NativeCra {
    // Optional native diagnostic. Only the two observation ports, one, and
    // the inherited reader are available. No task labels or oracle hypotheses.
    pub fn witnesses(&self, l: &Life, c: usize, x: &[f64]) -> Result<Vec<(usize, f64)>> {
        use crate::reversible::fold::circuit::morph::run;
        let reader = self.components()?.0;
        let mut out = vec![];
        for id in 0..39 {
            let eval = |v: &[f64]| {
                let p = [v[0], v[1], 1.];
                if id < 3 {
                    Some(p[id])
                } else {
                    let k = id - 3;
                    run(&reader, k / 9, p[k / 3 % 3], p[k % 3]).filter(|y| y.is_finite())
                }
            };
            if l.rows[c].iter().all(|r| eval(r) == Some(r[2]))
                && let Some(y) = eval(x)
            {
                out.push((id, y));
            }
        }
        Ok(out)
    }
    pub fn contested(&self, l: &Life, c: usize, x: &[f64]) -> Result<bool> {
        let v = self.witnesses(l, c, x)?;
        Ok(v.is_empty() || v.iter().any(|p| p.1.round() != v[0].1.round()))
    }
}
