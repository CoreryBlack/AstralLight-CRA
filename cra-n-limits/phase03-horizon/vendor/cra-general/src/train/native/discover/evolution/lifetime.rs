//! A single persistent evaluator. The state kept for learning is serialized
//! separately from the small inference graph. Its state contains no answers
//! to unopened questions. The intervention to stop changing its criterion
//! snapshots only the available evidence, never the neural learner.
use super::*;

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Lifetime {
    pub history: History,
    frozen: Option<History>,
    pending: DelayedUse,
}
impl Lifetime {
    pub fn decide(&self, preview: Preview, method: Method, answers: &[Vec<u8>]) -> Choice {
        assert_eq!(self.history.events.len(), preview.round);
        let view = self.frozen.as_ref().unwrap_or(&self.history);
        if self.frozen.is_some() {
            assert_eq!(method, Method::Frozen);
        }
        preview.select(view, method, answers)
    }
    pub fn observe(
        &mut self,
        later: Delayed,
        opened: &[Vec<u8>],
        sealed: [Vec<Vec<u8>>; 2],
    ) -> (State, Record, Vec<Revision>) {
        let n = later.choice.early[0].predictions.len();
        assert_eq!(opened.len(), n + later.future[0].predictions.len());
        assert_eq!(sealed[0].len(), sealed[1].len());
        let changes = self
            .pending
            .release(&mut self.history, opened, later.choice.method);
        let (s, r) = later.settle(&mut self.history, &opened[n..]);
        self.pending.escrow(sealed);
        (s, r, changes)
    }
    pub fn freeze_criterion(&mut self) {
        assert!(self.frozen.is_none());
        self.frozen = Some(self.history.clone());
    }
    pub fn store(&self) -> &DelayedUse {
        &self.pending
    }
    pub fn complete(&self) -> bool {
        self.pending.empty()
    }
}
