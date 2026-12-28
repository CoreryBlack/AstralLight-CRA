//! The conventions live only in the examiner. It evaluates by a stack,
//! independently of the learner's recursive cut and slot planner.
use super::*;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug)]
pub enum World {
    A,
    B,
    C,
}
impl World {
    pub fn named(s: &str) -> Result<Self> {
        match s {
            "A" => Ok(Self::A),
            "B" => Ok(Self::B),
            "C" => Ok(Self::C),
            _ => bail!("unknown world"),
        }
    }
}
fn reduce(values: &mut Vec<Number>, op: usize) -> Result<()> {
    let rhs = values.pop().context("missing rhs")?;
    let lhs = values.pop().context("missing lhs")?;
    values.push(lhs.apply(op, rhs)?);
    Ok(())
}
impl Teacher for World {
    fn answer(&mut self, q: &str) -> Result<Number> {
        Ok(self.evaluate(q)?.0)
    }
}
impl World {
    pub(super) fn evaluate(self, q: &str) -> Result<(Number, Vec<usize>)> {
        let mut order = vec![];
        let e = Expression::parse(q)?;
        let mut values = vec![e.values[0]];
        let mut stack: Vec<(usize, usize, usize)> = vec![];
        let tier = |op: usize| match self {
            Self::A => usize::from(op >= 2),
            Self::B => usize::from(op < 2),
            Self::C => 0,
        };
        for (i, &op) in e.ops.iter().enumerate() {
            let level = e.depths[i] * 2 + tier(op);
            while let Some(&(priority, prior, pos)) = stack.last() {
                if priority < level || priority == level && matches!(self, Self::C) {
                    break;
                }
                stack.pop();
                order.push(pos);
                reduce(&mut values, prior)?;
            }
            stack.push((level, op, i + 1));
            values.push(e.values[i + 1]);
        }
        while let Some((_, op, pos)) = stack.pop() {
            order.push(pos);
            reduce(&mut values, op)?
        }
        Ok((values[0], order))
    }
}

pub fn cycle() -> Result<(Memory, Value)> {
    let mut memory = Memory::default();
    let mut reviews = BTreeMap::new();
    for key in ["A", "B", "C"] {
        let review = memory.study(key, &mut World::named(key)?, 16)?;
        ensure!(review.approved, "failed {key}: {review:?}");
        reviews.insert(key, review);
    }
    Ok((
        memory,
        json!({"optimizer_steps":0,"hypotheses":hypotheses().len(),"reviews":reviews}),
    ))
}

pub fn revise(memory: &mut Memory, key: &str, teacher: &mut impl Teacher) -> Result<Value> {
    struct Cached<'a, T>(&'a mut T, BTreeMap<String, Number>);
    impl<T: Teacher> Teacher for Cached<'_, T> {
        fn answer(&mut self, q: &str) -> Result<Number> {
            if let Some(y) = self.1.get(q) {
                return Ok(*y);
            }
            let y = self.0.answer(q)?;
            self.1.insert(q.into(), y);
            Ok(y)
        }
    }
    let mut source = Cached(teacher, BTreeMap::new());
    let prior = memory
        .events
        .iter()
        .rev()
        .find(|e| e.key == key && e.review.approved)
        .context("missing prior")?;
    for o in prior.review.discovery.iter().chain(&prior.review.checks) {
        let y = source.answer(&o.question)?;
        if y.to_string() == o.answer {
            continue;
        }
        let witness = json!({"question":o.question,"old":o.answer,"new":y});
        let mut next = memory.clone();
        let review = next.study(key, &mut source, 16)?;
        if review.approved {
            for (q, value) in &source.1 {
                ensure!(
                    next.solve(key, q)?.execution.answer == *value,
                    "inconsistent revised controller"
                );
            }
            *memory = next;
        }
        return Ok(
            json!({"changed":review.approved,"first_contradiction":witness,"review":review}),
        );
    }
    Ok(json!({"changed":false,"first_contradiction":null}))
}

pub fn fixture() -> Result<Value> {
    let (memory, reviews) = cycle()?;
    let bytes = memory.encode()?;
    let mut memory = Memory::decode(&bytes)?;
    let mut panels = BTreeMap::new();
    for key in ["A", "B", "C"] {
        let world = World::named(key)?;
        let mut questions = vec![];
        for n in 2..=17 {
            for q in [
                format!("{}+3*(4+1)", n),
                format!("{}*3+4*5", n),
                format!("({n}+4)*(6-(3-1))"),
                format!("({n}+5)*((3+2)*(8-6))"),
                format!("{n}-(11-3-2)+7"),
                format!("({n}*6)/(8/4/2)"),
                format!("{n}/(3+2*4)+1"),
                format!("({n}+1)*(4+(8/(5-3)))"),
            ] {
                questions.push(q)
            }
        }
        let rules = &memory.rules[key];
        let mut matched = 0;
        let mut verified = 0;
        let mut same = 0;
        let mut left = 0;
        let mut right = 0;
        let fixed = |direction| Rule {
            rank: [0; 4],
            right_associative: [direction; 4],
            respect_groups: true,
        };
        for q in &questions {
            ensure!(
                !EXAMPLES.contains(&q.as_str())
                    && !CHECKS.contains(&q.as_str())
                    && !pool().contains(q),
                "reused question"
            );
            let (y, order) = world.evaluate(q)?;
            let s = memory.solve(key, q)?;
            matched += usize::from(s.execution.plan.iter().map(|a| a.position).eq(order));
            verified += usize::from(s.execution.answer == y);
            same += usize::from(s.same_dependencies);
            left += usize::from(predict(&fixed(false), q).ok() == Some(y));
            right += usize::from(predict(&fixed(true), q).ok() == Some(y));
        }
        panels.insert(
            key,
            json!({"tasks":questions.len(),"verified":verified,"matched_plan":matched,"same_dependencies":same,
            "fixed_left":left,"fixed_right":right,"remaining":rules.len(),
            "example":memory.solve(key,"2+3×(4+1)")?,"diagnostic":memory.solve(key,"2*3+4*5")?}),
        );
    }
    let prior = memory.solve("A", "2*3+4*5")?.execution.answer;
    let patch = revise(&mut memory, "A", &mut World::B)?;
    let revised = memory.solve("A", "2*3+4*5")?.execution.answer;
    memory.rollback("A")?;
    ensure!(bytes == memory.encode()?, "rollback mismatch");
    Ok(
        json!({"cycle":reviews,"unseen":panels,"revision":patch,"before":prior,"after":revised,"rollback_exact":true}),
    )
}
