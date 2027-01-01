//! A forecast is an immutable sequence of predicted tokens. No prior network,
//! support examples, target labels or additional trainable weights survive.
//! These are prequential TRAINING questions. The current round has already
//! committed before they are passed to this module. Keep it out of deployment.
use super::*;
use std::collections::VecDeque;
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct DelayedUse {
    pending: Vec<[VecDeque<Vec<u8>>; 2]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Revision {
    pub index: usize,
    pub before: i8,
    pub after: i8,
    pub hits: [Mark; 2],
    pub cumulative: [Mark; 2],
}
impl DelayedUse {
    pub fn empty(&self) -> bool {
        self.pending.iter().all(|v| v.iter().all(|a| a.is_empty()))
    }
    /// The history receives no access to predictions until those exact
    /// episodes have been observed. No information from tests enters here.
    pub fn release(&mut self, h: &mut History, answers: &[Vec<u8>], mode: Method) -> Vec<Revision> {
        assert_eq!(self.pending.len(), h.events.len());
        let mut list = vec![];
        for (i, (entry, tape)) in h.events.iter_mut().zip(&mut self.pending).enumerate() {
            // Completed earlier sessions retain their judgments, with no
            // outstanding predictions for a fresh series of questions.
            if tape.iter().all(|t| t.is_empty()) {
                continue;
            }
            let mut hits = [Mark::default(); 2];
            for j in 0..2 {
                for y in answers {
                    let pred = tape[j].pop_front().expect("exhausted prior predictions");
                    assert_eq!(pred.len(), y.len());
                    hits[j].whole += u16::from(pred == *y);
                    hits[j].symbols += pred.iter().zip(y).filter(|(p, t)| p == t).count() as u16;
                }
                entry.total[j].whole += hits[j].whole;
                entry.total[j].symbols += hits[j].symbols;
            }
            entry.count += answers.len();
            let before = entry.vote;
            entry.vote = entry.label(mode);
            list.push(Revision {
                index: i,
                before,
                after: entry.vote,
                hits,
                cumulative: entry.total,
            });
        }
        list
    }
    pub fn escrow(&mut self, forecasts: [Vec<Vec<u8>>; 2]) {
        self.pending.push(forecasts.map(VecDeque::from));
    }
}

impl Delayed {
    pub fn project(&self, seen: &[Episode], unlabelled: &[Query]) -> Result<[Vec<Vec<u8>>; 2]> {
        let table = Evidence::from(seen);
        let run = |s: &State| -> Result<_> {
            let m = s.load()?;
            let (p, tokens) = m.calibrate(&table);
            Ok(unlabelled
                .iter()
                .map(|q| {
                    p.predict(&tokens, q, Intervention::Original)
                        .0
                        .into_iter()
                        .map(|z| z[0])
                        .collect()
                })
                .collect())
        };
        Ok([run(&self.states()[0])?, run(&self.states()[1])?])
    }
}
