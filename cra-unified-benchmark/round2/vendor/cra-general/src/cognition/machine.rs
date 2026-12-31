use serde::{Deserialize, Serialize};
use std::fmt;

pub type Outcome<T> = Result<T, Fault>;

/// Only a real read of an unavailable input produces `Missing`. A failed
/// primitive, an invalid reference and exhaustion are never evidence of a gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Missing(usize),
    Unavailable(usize),
    Invalid,
    Exhausted,
    Stalled,
}
impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cognitive program: {self:?}")
    }
}
impl std::error::Error for Fault {}

/// Roles are positional. A shared method never merges equal-valued inputs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Term<V> {
    Slot(usize),
    Literal(V),
    Call {
        unit: usize,
        port: usize,
        args: [Box<Self>; 2],
    },
    Select {
        test: [Box<Self>; 2],
        yes: Box<Self>,
        no: Box<Self>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Body<V> {
    Leaf,
    Emit(Vec<Term<V>>),
    /// Consume a finite sequence. Start expressions read the other argument.
    /// A transition reads `[other, item, previous state ...]` synchronously.
    Scan {
        axis: usize,
        start: Vec<Term<V>>,
        alternate: Option<Vec<Term<V>>>,
        step: Vec<Term<V>>,
    },
    /// Use an earlier scan with a different input role or initial boundary.
    Share {
        source: usize,
        axis: usize,
        alternate: Option<Vec<Term<V>>>,
    },
    /// A guarded state transition with an explicit physical budget.
    Iterate {
        test: [Term<V>; 2],
        finish: Term<V>,
        update: [Term<V>; 2],
        limit: usize,
    },
}

pub enum Effect<V> {
    Shared(usize),
    Transition { item: V, old: [V; 2], new: [V; 2] },
    Moved([V; 2]),
}

/// The host does not select subroutines or decide when to stop computing.
/// All calls, including nested ones, spend the same host-owned budget.
pub trait Host<V> {
    fn enter(&mut self, id: usize, input: [V; 2]) -> Outcome<()>;
    fn leaf(&mut self, id: usize, input: [V; 2]) -> Outcome<V>;
    fn test(&mut self, left: V, right: V) -> bool;
    fn stream(&self, value: V) -> Outcome<(bool, Vec<V>)>;
    fn effect(&mut self, _id: usize, _input: [V; 2], _event: Effect<V>) -> Outcome<()> {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Catalog<V> {
    bodies: Vec<Body<V>>,
    widths: Vec<usize>,
}

impl<V: Copy + Eq + Default> Catalog<V> {
    /// Entries can only refer to earlier entries. Validate all branches,
    /// including dormant ones, before making the catalog callable.
    pub fn new(bodies: Vec<Body<V>>) -> Outcome<Self> {
        if bodies.len() > 256 {
            return Err(Fault::Invalid);
        }
        let mut catalog = Self {
            bodies: Vec::new(),
            widths: Vec::new(),
        };
        for body in bodies {
            let check = |terms: &[Term<V>], arity| -> Outcome<()> {
                if !(1..=2).contains(&terms.len()) {
                    return Err(Fault::Invalid);
                }
                for t in terms {
                    catalog.validate(t, arity)?;
                }
                Ok(())
            };
            let width = match &body {
                Body::Leaf => 1,
                Body::Emit(out) => {
                    check(out, 2)?;
                    out.len()
                }
                Body::Iterate {
                    test,
                    finish,
                    update,
                    limit,
                } => {
                    if *limit == 0 {
                        return Err(Fault::Invalid);
                    }
                    check(test, 2)?;
                    catalog.validate(finish, 2)?;
                    check(update, 2)?;
                    1
                }
                Body::Scan {
                    axis,
                    start,
                    alternate,
                    step,
                } => {
                    if *axis > 1 || start.len() != step.len() {
                        return Err(Fault::Invalid);
                    }
                    check(start, 1)?;
                    if let Some(v) = alternate {
                        if v.len() != start.len() {
                            return Err(Fault::Invalid);
                        }
                        check(v, 1)?;
                    }
                    check(step, 2 + step.len())?;
                    step.len()
                }
                Body::Share {
                    source,
                    axis,
                    alternate,
                } => {
                    if *axis > 1 || !matches!(catalog.bodies.get(*source), Some(Body::Scan { .. }))
                    {
                        return Err(Fault::Invalid);
                    }
                    let width = catalog.widths[*source];
                    if let Some(v) = alternate {
                        if v.len() != width {
                            return Err(Fault::Invalid);
                        }
                        check(v, 1)?;
                    }
                    width
                }
            };
            catalog.widths.push(width);
            catalog.bodies.push(body);
        }
        Ok(catalog)
    }
    pub fn bodies(&self) -> &[Body<V>] {
        &self.bodies
    }
    pub fn has_port(&self, unit: usize, port: usize) -> bool {
        self.widths.get(unit).is_some_and(|width| port < *width)
    }
    pub fn validate(&self, term: &Term<V>, arity: usize) -> Outcome<()> {
        let mut pending = vec![(term, 0)];
        while let Some((t, d)) = pending.pop() {
            if d > 128 {
                return Err(Fault::Invalid);
            }
            match t {
                Term::Slot(i) if *i >= arity => return Err(Fault::Invalid),
                Term::Slot(_) | Term::Literal(_) => (),
                Term::Call { unit, port, args } => {
                    if *port >= *self.widths.get(*unit).ok_or(Fault::Invalid)? {
                        return Err(Fault::Invalid);
                    }
                    pending.extend(args.iter().map(|t| (&**t, d + 1)));
                }
                Term::Select { test, yes, no } => {
                    pending.extend(test.iter().map(|t| (&**t, d + 1)));
                    pending.extend([(&**yes, d + 1), (&**no, d + 1)]);
                }
            }
        }
        Ok(())
    }

    pub fn evaluate(&self, host: &mut impl Host<V>, term: &Term<V>, inputs: &[V]) -> Outcome<V> {
        self.eval(host, term, inputs, 0)
    }
    pub fn run(&self, host: &mut impl Host<V>, id: usize, pair: [V; 2]) -> Outcome<[V; 2]> {
        self.call(host, id, pair, 0)
    }

    fn eval(&self, h: &mut impl Host<V>, term: &Term<V>, input: &[V], depth: usize) -> Outcome<V> {
        if depth > 160 {
            return Err(Fault::Exhausted);
        }
        Ok(match term {
            Term::Slot(i) => *input.get(*i).ok_or(Fault::Missing(*i))?,
            Term::Literal(x) => *x,
            Term::Call { unit, port, args } => {
                if *port >= *self.widths.get(*unit).ok_or(Fault::Invalid)? {
                    return Err(Fault::Invalid);
                }
                let a = self.eval(h, &args[0], input, depth + 1)?;
                let b = self.eval(h, &args[1], input, depth + 1)?;
                self.call(h, *unit, [a, b], depth + 1)?[*port]
            }
            Term::Select { test, yes, no } => {
                let a = self.eval(h, &test[0], input, depth + 1)?;
                let b = self.eval(h, &test[1], input, depth + 1)?;
                let selected = if h.test(a, b) { yes } else { no };
                self.eval(h, selected, input, depth + 1)?
            }
        })
    }

    fn project(
        &self,
        h: &mut impl Host<V>,
        terms: &[Term<V>],
        slots: &[V],
        depth: usize,
    ) -> Outcome<[V; 2]> {
        let mut out = [V::default(); 2];
        for (v, t) in out.iter_mut().zip(terms) {
            *v = self.eval(h, t, slots, depth + 1)?;
        }
        Ok(out)
    }

    fn call(&self, h: &mut impl Host<V>, id: usize, x: [V; 2], depth: usize) -> Outcome<[V; 2]> {
        if depth > 160 {
            return Err(Fault::Exhausted);
        }
        let body = self.bodies.get(id).ok_or(Fault::Invalid)?;
        h.enter(id, x)?;
        let (source, axis, override_start) = match body {
            Body::Leaf => return Ok([h.leaf(id, x)?, V::default()]),
            Body::Emit(terms) => return self.project(h, terms, &x, depth),
            Body::Iterate {
                test,
                finish,
                update,
                limit,
            } => {
                let mut state = x;
                for _ in 0..*limit {
                    let [a, b] = self.project(h, test, &state, depth)?;
                    if h.test(a, b) {
                        return Ok([self.eval(h, finish, &state, depth + 1)?, V::default()]);
                    }
                    let new = self.project(h, update, &state, depth)?;
                    if state == new {
                        return Err(Fault::Stalled);
                    }
                    h.effect(id, x, Effect::Moved(new))?;
                    state = new;
                }
                return Err(Fault::Exhausted);
            }
            Body::Scan { axis, .. } => (id, *axis, None),
            Body::Share {
                source,
                axis,
                alternate,
            } => {
                h.effect(id, x, Effect::Shared(*source))?;
                (*source, *axis, alternate.as_deref())
            }
        };
        let Body::Scan {
            start,
            alternate,
            step,
            ..
        } = &self.bodies[source]
        else {
            return Err(Fault::Invalid);
        };
        let (second, items) = h.stream(x[axis])?;
        let seed = if second {
            override_start
                .or(alternate.as_deref())
                .ok_or(Fault::Unavailable(id))?
        } else {
            start
        };
        let other = x[1 - axis];
        let mut state = self.project(h, seed, &[other], depth)?;
        for item in items {
            let slots = [other, item, state[0], state[1]];
            let new = self.project(h, step, &slots[..2 + step.len()], depth)?;
            h.effect(
                source,
                x,
                Effect::Transition {
                    item,
                    old: state,
                    new,
                },
            )?;
            state = new;
        }
        Ok(state)
    }
}
