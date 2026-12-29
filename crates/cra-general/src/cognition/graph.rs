//! Share only syntactically identical pure computations. No algebraic
//! equivalence, value matching or commutativity is assumed.
use super::{Agenda, Catalog, Execution, Fault, Host, Link, Outcome, Term};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    inputs: usize,
    links: Vec<Link>,
    roots: Vec<usize>,
    unshared: usize,
}

impl Graph {
    /// Compile a collection of straight-line proposals. Side effects, guards
    /// and literals are deliberately excluded. Call Catalog::evaluate directly
    /// for a lazy or open term. Refusing to flatten it protects unread inputs.
    pub fn compile<'a, V: 'a>(
        inputs: usize,
        roots: impl IntoIterator<Item = &'a Term<V>>,
    ) -> Outcome<Self> {
        let mut g = Self {
            inputs,
            links: vec![],
            roots: vec![],
            unshared: 0,
        };
        let mut index = BTreeMap::new();
        for root in roots {
            let slot = g.walk(root, &mut index, 0)?;
            g.roots.push(slot);
        }
        if g.roots.is_empty() {
            return Err(Fault::Invalid);
        }
        Ok(g)
    }
    fn walk<V>(
        &mut self,
        t: &Term<V>,
        index: &mut BTreeMap<Link, usize>,
        depth: usize,
    ) -> Outcome<usize> {
        if depth > 128 {
            return Err(Fault::Exhausted);
        }
        match t {
            Term::Slot(i) if *i < self.inputs => Ok(*i),
            Term::Slot(i) => Err(Fault::Missing(*i)),
            Term::Call { unit, port, args } => {
                let left = self.walk(&args[0], index, depth + 1)?;
                let right = self.walk(&args[1], index, depth + 1)?;
                let link = Link {
                    unit: *unit,
                    port: *port,
                    left,
                    right,
                };
                self.unshared += 1;
                if let Some(&slot) = index.get(&link) {
                    return Ok(slot);
                }
                let slot = self
                    .inputs
                    .checked_add(self.links.len())
                    .ok_or(Fault::Invalid)?;
                self.links.push(link);
                index.insert(link, slot);
                Ok(slot)
            }
            _ => Err(Fault::Invalid),
        }
    }
    pub fn links(&self) -> &[Link] {
        &self.links
    }
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }
    pub fn unshared(&self) -> usize {
        self.unshared
    }

    pub fn run<V: Copy + Default + Eq>(
        &self,
        catalog: &Catalog<V>,
        host: &mut impl Host<V>,
        agenda: &Agenda,
        inputs: &[V],
    ) -> Outcome<Execution<V>> {
        if inputs.len() != self.inputs {
            return Err(Fault::Invalid);
        }
        for link in &self.links {
            if !catalog.has_port(link.unit, link.port) {
                return Err(Fault::Invalid);
            }
        }
        agenda.execute(inputs, &self.links, |link, args| {
            Ok(catalog.run(host, link.unit, args)?[link.port])
        })
    }
}
