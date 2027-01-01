//! Signed pair preferences learned online. The persistent representation
//! consists of observations, not another trained neural network.
use super::*;
use std::cmp::Ordering;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Method {
    Learned,
    Speed,
    Blind,
    Rate,
    Adaptive,
    Frozen,
    FirstWindow,
    Stay,
    Coin,
    Reversed,
    EarlyOnly,
    Hindsight,
    Plain,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Mark {
    pub whole: u16,
    pub symbols: u16,
}
impl Mark {
    pub fn compare(&self, old: &Self) -> i8 {
        signed((self.whole, self.symbols).cmp(&(old.whole, old.symbols)))
    }
    pub fn fast(&self, old: &Self) -> i8 {
        signed((self.symbols, self.whole).cmp(&(old.symbols, old.whole)))
    }
}
pub(super) fn signed(v: Ordering) -> i8 {
    match v {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

pub const FIELDS: [&str; 18] = [
    "replace",
    "whole",
    "symbols",
    "confidence",
    "support",
    "loss_start",
    "loss_end",
    "loss_drop",
    "retained",
    "edges",
    "parameters",
    "nodes",
    "shared",
    "source_edit",
    "link_edit",
    "activation_edit",
    "share_edit",
    "width_edit",
];
pub type Input = [i8; FIELDS.len()];
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub cues: Input,
    pub quick: i8,
    pub late: i8,
    pub vote: i8,
    pub pick: bool,
    pub flip: bool,
    pub total: [Mark; 2],
    pub quick_total: [Mark; 2],
    pub initial: [Mark; 2],
    pub early_count: usize,
    pub window: usize,
    pub count: usize,
    pub selected_whole: u16,
    pub other_whole: u16,
}
impl Event {
    pub(super) fn label(&self, method: Method) -> i8 {
        let result = self.total[1].compare(&self.total[0]);
        match method {
            Method::EarlyOnly => self.quick,
            Method::FirstWindow => self.late,
            Method::Reversed if self.flip => -result,
            Method::Learned
            | Method::Blind
            | Method::Rate
            | Method::Frozen
            | Method::Adaptive
            | Method::Reversed
            | Method::Hindsight => result,
            _ => 0,
        }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct History {
    pub events: Vec<Event>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Verdict {
    pub margin: i32,
    pub model: Model,
    pub fast: i8,
    pub estimate: i8,
    pub called: bool,
    pub coin: bool,
    pub prior: usize,
}
impl History {
    /// Compute a forecast from completed past choices only. Controls with a
    /// fixed action still receive both outcomes, but never consult a model.
    pub fn predict(&self, input: Input, fast: i8, method: Method, coin: bool) -> Verdict {
        let model = match method {
            Method::Stay | Method::Plain | Method::Speed | Method::Coin | Method::Hindsight => {
                Model::default()
            }
            _ => self.induce(&input, method),
        };
        let margin = model.net;
        let estimate = margin.signum() as i8;
        let called = match method {
            Method::Stay | Method::Plain => false,
            Method::Speed => fast > 0,
            Method::Coin => coin,
            _ => estimate > 0,
        };
        Verdict {
            model,
            margin,
            fast,
            estimate,
            called,
            coin,
            prior: self.events.len(),
        }
    }
    pub fn remember(
        &mut self,
        method: Method,
        x: Input,
        v: &Verdict,
        quick_total: [Mark; 2],
        early_count: usize,
        m: [Mark; 2],
        window: usize,
        pick: bool,
        flip: bool,
    ) {
        let late = m[1].compare(&m[0]);
        self.events.push(Event {
            cues: x,
            flip,
            total: m,
            initial: m,
            quick_total,
            early_count,
            window,
            count: window,
            quick: v.fast,
            late,
            vote: 0,
            pick,
            selected_whole: m[pick as usize].whole,
            other_whole: m[(!pick) as usize].whole,
        });
        let entry = self.events.last_mut().unwrap();
        entry.vote = entry.label(method);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evidence_can_overturn_a_previous_preference() {
        let mut p = History::default();
        let mut x = [0; 18];
        x[0] = 1;
        x[3] = -1;
        let mut v = p.predict(x, 1, Method::Learned, false);
        assert!(!v.called);
        let w = Mark {
            whole: 1,
            symbols: 4,
        };
        let z = Mark::default();
        p.remember(Method::Learned, x, &v, [w, z], 1, [w, z], 1, true, false);
        v = p.predict(x, 1, Method::Learned, false);
        assert!(!v.called && v.prior == 1);
        for _ in 0..2 {
            p.remember(Method::Learned, x, &v, [z, w], 1, [z, w], 1, false, false);
        }
        assert!(p.predict(x, -1, Method::Learned, false).called);
    }
}
