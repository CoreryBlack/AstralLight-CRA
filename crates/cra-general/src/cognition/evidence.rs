use super::{Fault, Outcome};
use serde::{Deserialize, Serialize};

/// This boundary concerns provenance, not the meaning or quality of a rule.
/// The environment supplies the demonstration and review budgets. It cannot
/// pass review events to the constructor of the tentative method.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize, Deserialize)]
pub enum Phase {
    Collecting,
    Reviewing,
    Accepted,
    Rejected,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evidence<E, H> {
    examples: Vec<E>,
    review: Vec<E>,
    quota: [usize; 2],
    tentative: Option<H>,
    verdict: Option<bool>,
}

impl<E, H> Evidence<E, H> {
    pub fn new(learn: usize, review: usize) -> Outcome<Self> {
        if learn == 0 || review == 0 {
            return Err(Fault::Invalid);
        }
        Ok(Self {
            examples: vec![],
            review: vec![],
            quota: [learn, review],
            tentative: None,
            verdict: None,
        })
    }
    pub fn validate(&self) -> Outcome<()> {
        let [learn, review] = self.quota;
        if learn == 0
            || review == 0
            || self.examples.len() > learn
            || self.review.len() > review
            || (self.examples.len() == learn) != self.tentative.is_some()
            || (!self.review.is_empty() && self.tentative.is_none())
            || (self.review.len() == review) != self.verdict.is_some()
        {
            return Err(Fault::Invalid);
        }
        Ok(())
    }
    pub fn phase(&self) -> Phase {
        match self.verdict {
            Some(true) => Phase::Accepted,
            Some(false) => Phase::Rejected,
            None if self.tentative.is_some() => Phase::Reviewing,
            None => Phase::Collecting,
        }
    }
    pub fn examples(&self) -> &[E] {
        &self.examples
    }
    pub fn checks(&self) -> &[E] {
        &self.review
    }
    pub fn candidate(&self) -> Option<&H> {
        self.tentative.as_ref()
    }
    pub fn quota(&self) -> [usize; 2] {
        self.quota
    }

    /// Commit a genuine observation once. A failed operation leaves the
    /// previous state available for recovery. Rejection is a completed review.
    pub fn receive<X: From<Fault>>(
        &mut self,
        event: E,
        propose: impl FnOnce(&[E]) -> Result<H, X>,
        verify: impl FnOnce(&[E], &H, &[E]) -> Result<bool, X>,
    ) -> Result<Phase, X> {
        self.validate()?;
        match self.phase() {
            Phase::Accepted | Phase::Rejected => return Err(Fault::Invalid.into()),
            Phase::Collecting => {
                self.examples.push(event);
                if self.examples.len() == self.quota[0] {
                    match propose(&self.examples) {
                        Ok(h) => self.tentative = Some(h),
                        Err(e) => {
                            self.examples.pop();
                            return Err(e);
                        }
                    }
                }
            }
            Phase::Reviewing => {
                let h = self.tentative.as_ref().ok_or(Fault::Invalid)?;
                self.review.push(event);
                if self.review.len() == self.quota[1] {
                    match verify(&self.examples, h, &self.review) {
                        Ok(v) => self.verdict = Some(v),
                        Err(e) => {
                            self.review.pop();
                            return Err(e);
                        }
                    }
                }
            }
        }
        Ok(self.phase())
    }
}
