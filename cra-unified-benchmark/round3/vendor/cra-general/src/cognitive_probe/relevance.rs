//! Remove redundant observation fields by out-of-sample prediction of
//! measured action outcomes. No interpretation of symbols or field roles.
use crate::{Error, Result};
use std::collections::HashMap;
#[derive(Clone)]
pub struct Event {
    pub fields: Vec<u32>,
    pub action: u32,
    pub response: bool,
}
pub fn project(x: &[u32], omitted: &[usize]) -> Vec<u32> {
    x.iter()
        .enumerate()
        .filter_map(|(i, &v)| (!omitted.contains(&i)).then_some(v))
        .collect()
}
fn loss(train: &[Event], valid: &[Event], mask: &[usize]) -> f64 {
    let mut counts = HashMap::new();
    let key = |x: &Event| (project(&x.fields, mask), x.action);
    for x in train {
        counts.entry(key(x)).or_insert([1usize; 2])[x.response as usize] += 1;
    }
    valid
        .iter()
        .map(|x| {
            let n = counts.get(&key(x)).copied().unwrap_or([1; 2]);
            ((n[0] + n[1]) as f64 / n[x.response as usize] as f64).ln()
        })
        .sum::<f64>()
        / valid.len() as f64
}
/// Backward feature selection. A tie removes the redundant field.
pub fn discover(train: &[Event], valid: &[Event]) -> Result<(Vec<usize>, Vec<f64>)> {
    let width = train.first().map_or(0, |x| x.fields.len());
    if width == 0 || valid.is_empty() || train.iter().chain(valid).any(|x| x.fields.len() != width)
    {
        return Err(Error::Value("incompatible observation streams".into()));
    }
    let mut mask = vec![];
    let mut curve = vec![loss(train, valid, &mask)];
    while mask.len() < width {
        let mut best = *curve.last().unwrap();
        let mut found = None;
        for i in 0..width {
            if mask.contains(&i) {
                continue;
            }
            mask.push(i);
            let v = loss(train, valid, &mask);
            mask.pop();
            if v <= best {
                best = v;
                found = Some(i);
            }
        }
        if let Some(i) = found {
            mask.push(i);
            curve.push(best);
        } else {
            break;
        }
    }
    Ok((mask, curve))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interaction_survives_uninformative_marginals() {
        let mut data = vec![];
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..4 {
                    data.push(Event {
                        fields: vec![a, c, b],
                        action: 0,
                        response: a != b,
                    });
                }
            }
        }
        assert_eq!(discover(&data, &data).unwrap().0, [1]);
        assert!(discover(&[], &data).is_err());
    }
}
