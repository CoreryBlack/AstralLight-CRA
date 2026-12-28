//! A closed, versioned rule store. The serializer has no transcript or evaluator field.
use crate::language::{Chapter, Rule, Transform};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::Path};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Default)]
pub struct Archive {
    pub(crate) chapters: [Chapter; 2],
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    format: String,
    digest: String,
    rules: StoredRules,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredRules {
    chapters: [Chapter; 2],
}

impl Archive {
    pub fn bindings(&self, world: u8) -> Result<&[Option<Rule>; 5]> {
        Ok(&self
            .chapters
            .get(world as usize)
            .context("unknown world")?
            .0)
    }
    pub fn fingerprint(&self) -> Result<String> {
        Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(self)?)))
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        for book in &self.chapters {
            book.validate()?;
        }
        Ok(serde_json::to_vec(&File {
            format: "cra-rule-book-v1".into(),
            digest: self.fingerprint()?,
            rules: StoredRules {
                chapters: self.chapters.clone(),
            },
        })?)
    }
    /// Corruption detection for local artifacts. A checksum does not establish provenance.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() <= 16_384, "oversized rule file");
        let file: File = serde_json::from_slice(bytes)?;
        let decoded = Self {
            chapters: file.rules.chapters,
        };
        ensure!(
            file.format == "cra-rule-book-v1" && decoded.fingerprint()? == file.digest,
            "different schema or damaged rule data"
        );
        for book in &decoded.chapters {
            book.validate()?;
        }
        Ok(decoded)
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(fs::metadata(path)?.len() <= 16_384, "oversized rule file");
        Self::decode(&fs::read(path)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.encode()?;
        let mut file = fs::File::create_new(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
    pub(crate) fn resolve(
        &self,
        world: u8,
        input: u8,
        path: &[u8],
    ) -> Result<Option<Vec<(u8, Transform)>>> {
        ensure!(
            world < 2 && input < 64 && (1..=8).contains(&path.len()) && path.iter().all(|&i| i < 5),
            "bad inference query"
        );
        let book = &self.chapters[world as usize];
        let mut steps = vec![];
        for &op in path {
            if book.expand(op, &mut steps).is_none() {
                return Ok(None);
            }
        }
        steps
            .into_iter()
            .map(|i| match book.0[i as usize] {
                Some(Rule::Primitive(t)) => Ok((i, t)),
                _ => anyhow::bail!("unresolved rule"),
            })
            .collect::<Result<_>>()
            .map(Some)
    }
    /// Deterministic rule executor for comparison and checking written work.
    pub fn reason(&self, world: u8, input: u8, path: &[u8]) -> Result<Option<u8>> {
        Ok(self
            .resolve(world, input, path)?
            .map(|steps| steps.into_iter().fold(input, |x, (_, t)| t.apply(x))))
    }
    /// Re-derive the entire conclusion from the initial state. A wrong line is never
    /// substituted into the following step. Missing rules lead to abstention.
    pub fn review(
        &self,
        world: u8,
        input: u8,
        path: &[u8],
        claimed: &[u8],
    ) -> Result<Option<Review>> {
        ensure!(
            path.len() == claimed.len() && claimed.iter().all(|&x| x < 64),
            "bad proposed derivation"
        );
        if self.resolve(world, input, path)?.is_none() {
            return Ok(None);
        }
        let mut state = input;
        let mut trace = Vec::with_capacity(path.len());
        for &op in path {
            state = self
                .reason(world, state, &[op])?
                .context("missing parent")?;
            trace.push(state);
        }
        Ok(Some(Review {
            first_bad_line: trace
                .iter()
                .zip(claimed)
                .position(|(x, y)| x != y)
                .map(|i| i + 1),
            trace,
        }))
    }
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Review {
    pub first_bad_line: Option<usize>,
    pub trace: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Strategy, World};

    #[test]
    fn checksum_is_not_a_structural_proof() -> Result<()> {
        let mut valid = Archive::default();
        valid.inspect(&World::new(0, 17)?, Strategy::Disagreement, 16)?;
        for invalid in [
            Some(Rule::Compose([4, 0])),
            Some(Rule::Compose([0, 0])),
            None,
        ] {
            let mut broken = valid.clone();
            broken.chapters[0].0[3] = invalid;
            let envelope = File {
                format: "cra-rule-book-v1".into(),
                digest: broken.fingerprint()?,
                rules: StoredRules {
                    chapters: broken.chapters.clone(),
                },
            };
            assert!(Archive::decode(&serde_json::to_vec(&envelope)?).is_err());
            assert!(broken.encode().is_err());
        }
        Ok(())
    }
}
