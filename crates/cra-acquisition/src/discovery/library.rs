//! A concept names an equivalence relation on tuples, independent of the
//! observed output names. Bindings can nest and can rename all result classes.
use crate::{
    Executor,
    language::{digits, pack},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
};

pub(super) const CELLS: usize = 16;
pub(super) const NODES: usize = 15;
const LIMIT: usize = 256 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) enum Feature {
    Axis(u8),
    Call { id: usize, args: Vec<Feature> },
}

impl Feature {
    pub(super) fn nodes(&self) -> usize {
        match self {
            Self::Axis(_) => 1,
            Self::Call { args, .. } => 1 + args.iter().map(Self::nodes).sum::<usize>(),
        }
    }
    pub(super) fn rebind(&self, order: [u8; 3]) -> Self {
        match self {
            Self::Axis(i) => Self::Axis(order[*i as usize]),
            Self::Call { id, args } => Self::Call {
                id: *id,
                args: args.iter().map(|arg| arg.rebind(order)).collect(),
            },
        }
    }
    pub(super) fn eval(&self, lib: &Library, x: [u8; 3]) -> u8 {
        match self {
            Self::Axis(i) => x[*i as usize],
            Self::Call { id, args } => {
                let def = &lib.concepts[*id];
                let index = args.iter().zip(&def.shape).fold(0, |n, (arg, &width)| {
                    n * width as usize + arg.eval(lib, x) as usize
                });
                def.classes[index]
            }
        }
    }
    fn validate(&self, lib: &Library, used: &mut BTreeSet<usize>) -> Result<u8> {
        match self {
            Self::Axis(i) => {
                ensure!(*i < 3, "invalid input");
                Ok(4)
            }
            Self::Call { id, args } => {
                let def = lib.concepts.get(*id).context("missing concept")?;
                used.insert(*id);
                ensure!(args.len() == def.shape.len(), "invalid arity");
                for (arg, &width) in args.iter().zip(&def.shape) {
                    ensure!(arg.validate(lib, used)? == width, "incompatible concept");
                }
                let reachable: BTreeSet<_> = (0..64)
                    .map(|x| {
                        args.iter().zip(&def.shape).fold(0, |n, (arg, &width)| {
                            n * width as usize + arg.eval(lib, digits(x)) as usize
                        })
                    })
                    .collect();
                ensure!(
                    reachable.len() == def.classes.len(),
                    "unreachable argument tuples"
                );
                Ok(def.cardinality())
            }
        }
    }
    // The host selects a row using the other arguments, never the final
    // column. Nested calls also pass through the frozen reader.
    fn row(&self, lib: &Library, x: [u8; 3], reader: &Executor) -> Result<Option<(u8, [u8; 4])>> {
        let Self::Call { id, args } = self else {
            return Ok(Some((self.eval(lib, x), [0, 1, 2, 3])));
        };
        let def = &lib.concepts[*id];
        let mut offset = 0;
        let mut column = 0;
        for (i, (arg, &width)) in args.iter().zip(&def.shape).enumerate() {
            let value = match arg {
                Self::Axis(k) => x[*k as usize],
                Self::Call { .. } => {
                    let Some((input, row)) = arg.row(lib, x, reader)? else {
                        return Ok(None);
                    };
                    let Some(values) = reader.read_rows([input; 3], [row; 3])? else {
                        return Ok(None);
                    };
                    values[0]
                }
            };
            if value >= width {
                return Ok(None);
            }
            offset *= width as usize;
            if i + 1 == args.len() {
                column = value;
            } else {
                offset += value as usize;
            }
        }
        let mut row = [0; 4];
        let width = def.shape.last().copied().unwrap_or(1) as usize;
        row[..width].copy_from_slice(&def.classes[offset..offset + width]);
        Ok(Some((column, row)))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Concept {
    shape: Vec<u8>,
    classes: Vec<u8>,
}

impl Concept {
    fn cardinality(&self) -> u8 {
        self.classes.iter().copied().max().unwrap_or_default() + 1
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Binding {
    pub(super) key: Feature,
    pub(super) labels: Vec<u8>,
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "StoredLibrary")]
pub struct Library {
    concepts: Vec<Concept>,
    pub(super) chapters: Vec<BTreeMap<u8, [Binding; 3]>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredLibrary {
    concepts: Vec<Concept>,
    chapters: Vec<BTreeMap<u8, [Binding; 3]>>,
}
impl TryFrom<StoredLibrary> for Library {
    type Error = anyhow::Error;
    fn try_from(raw: StoredLibrary) -> Result<Self> {
        let library = Self {
            concepts: raw.concepts,
            chapters: raw.chapters,
        };
        library.validate()?;
        Ok(library)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    format: String,
    digest: String,
    library: Library,
}

/// Canonical names in order of first occurrence. Equalities survive any
/// bijective relabelling. A many-to-one map is a different hypothesis.
pub(super) fn partition(values: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut labels = Vec::new();
    let classes = values
        .iter()
        .map(|&v| {
            if let Some(i) = labels.iter().position(|&label| label == v) {
                i as u8
            } else {
                labels.push(v);
                (labels.len() - 1) as u8
            }
        })
        .collect();
    (classes, labels)
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut all = vec![vec![]];
    for k in 0..n {
        all = all
            .into_iter()
            .flat_map(|prev| {
                (0..=k).map(move |i| {
                    let mut next = prev.clone();
                    next.insert(i, k);
                    next
                })
            })
            .collect();
    }
    all
}
impl Library {
    pub fn concept_count(&self) -> usize {
        self.concepts.len()
    }
    pub fn chapters(&self) -> usize {
        self.chapters.len()
    }
    pub fn symbols(&self, chapter: usize) -> Result<Vec<u8>> {
        Ok(self
            .chapters
            .get(chapter)
            .context("unknown chapter")?
            .keys()
            .copied()
            .collect())
    }

    /// Post hoc inspection of internal calls, excluding the output itself.
    /// Class numbers are local names. Only equality is meaningful across tasks.
    pub fn intermediates(
        &self,
        chapter: usize,
        op: u8,
        axis: usize,
        x: u8,
    ) -> Result<Vec<(usize, u8)>> {
        ensure!(x < 64 && axis < 3, "invalid inspection query");
        let binding = &self
            .chapters
            .get(chapter)
            .context("unknown chapter")?
            .get(&op)
            .context("unverified symbol")?[axis];
        fn visit(f: &Feature, lib: &Library, x: [u8; 3], out: &mut Vec<(usize, u8)>) {
            if let Feature::Call { args, .. } = f {
                for child in args {
                    if let Feature::Call { id, .. } = child {
                        visit(child, lib, x, out);
                        out.push((*id, child.eval(lib, x)));
                    }
                }
            }
        }
        let mut out = vec![];
        visit(&binding.key, self, digits(x), &mut out);
        Ok(out)
    }
    pub(super) fn bind(&mut self, args: &[Feature], shape: &[u8], outputs: &[u8]) -> Binding {
        let (classes, labels) = partition(outputs);
        if args.len() == 1 && labels.len() == classes.len() {
            return Binding {
                key: args[0].clone(),
                labels,
            };
        }
        // Choose one representative under both argument and output renaming.
        let (def, args, labels) = permutations(args.len())
            .into_iter()
            .map(|order| {
                let mut values = vec![0; outputs.len()];
                for (index, &value) in outputs.iter().enumerate() {
                    let mut digits = [0; 4];
                    let mut n = index;
                    for (i, &radix) in shape.iter().enumerate().rev() {
                        digits[i] = n % radix as usize;
                        n /= radix as usize;
                    }
                    let target = order
                        .iter()
                        .fold(0, |n, &i| n * shape[i] as usize + digits[i]);
                    values[target] = value;
                }
                let (classes, labels) = partition(&values);
                let def = Concept {
                    shape: order.iter().map(|&i| shape[i]).collect(),
                    classes,
                };
                (
                    def,
                    order.iter().map(|&i| args[i].clone()).collect::<Vec<_>>(),
                    labels,
                )
            })
            .min()
            .expect("at least one permutation");
        let id = self
            .concepts
            .iter()
            .position(|c| c == &def)
            .unwrap_or_else(|| {
                self.concepts.push(def);
                self.concepts.len() - 1
            });
        Binding {
            key: Feature::Call { id, args },
            labels,
        }
    }

    fn step(
        &self,
        bindings: &[Binding; 3],
        x: u8,
        reader: Option<&Executor>,
    ) -> Result<Option<u8>> {
        let Some(reader) = reader else {
            return Ok(Some(pack(std::array::from_fn(|i| {
                let b = &bindings[i];
                b.labels[b.key.eval(self, digits(x)) as usize]
            }))));
        };
        let mut input = [0; 3];
        let mut rows = [[0; 4]; 3];
        for (i, b) in bindings.iter().enumerate() {
            let Some((v, row)) = b.key.row(self, digits(x), reader)? else {
                return Ok(None);
            };
            input[i] = v;
            rows[i] = row.map(|c| b.labels[c as usize]);
        }
        Ok(reader.read_rows(input, rows)?.map(pack))
    }

    /// Each step consumes the last prediction. No truth labels or teacher.
    pub fn infer(
        &self,
        chapter: usize,
        mut x: u8,
        path: &[u8],
        reader: Option<&Executor>,
    ) -> Result<Option<u8>> {
        ensure!(
            x < 64 && (1..=64).contains(&path.len()),
            "bad discovery query"
        );
        let book = self.chapters.get(chapter).context("unknown chapter")?;
        for op in path {
            let Some(bindings) = book.get(op) else {
                return Ok(None);
            };
            let Some(next) = self.step(bindings, x, reader)? else {
                return Ok(None);
            };
            x = next;
        }
        Ok(Some(x))
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.chapters.len() <= 64 && self.concepts.len() <= 1024,
            "memory capacity exceeded"
        );
        let mut used = BTreeSet::new();
        let mut definitions = BTreeSet::new();
        for def in &self.concepts {
            ensure!(
                def.shape.len() <= 4 && def.shape.iter().all(|v| (2..=4).contains(v)),
                "invalid concept shape"
            );
            let size = def.shape.iter().map(|&n| n as usize).product::<usize>();
            ensure!(
                size <= CELLS
                    && size == def.classes.len()
                    && def.classes.iter().all(|&c| c < 4)
                    && partition(&def.classes).0 == def.classes
                    && definitions.insert(def),
                "invalid partition"
            );
        }
        for chapter in &self.chapters {
            ensure!(chapter.len() <= 16, "too many symbols");
            for b in chapter.values().flatten() {
                ensure!(
                    b.key.nodes() <= NODES
                        && b.key.validate(self, &mut used)? as usize == b.labels.len()
                        && b.labels.iter().all(|&v| v < 4)
                        && partition(&b.labels).1.len() == b.labels.len(),
                    "invalid binding"
                );
            }
        }
        ensure!(used.len() == self.concepts.len(), "orphan concept");
        Ok(())
    }
    pub fn fingerprint(&self) -> Result<String> {
        Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(self)?)))
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec(&File {
            format: "cra-concepts-v2".into(),
            digest: self.fingerprint()?,
            library: self.clone(),
        })?;
        ensure!(bytes.len() <= LIMIT, "oversized concept file");
        Ok(bytes)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() <= LIMIT, "oversized concept file");
        let file: File = serde_json::from_slice(bytes)?;
        ensure!(
            file.format == "cra-concepts-v2" && file.library.fingerprint()? == file.digest,
            "wrong format or corrupt concepts"
        );
        file.library.validate()?;
        Ok(file.library)
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() <= LIMIT as u64,
            "oversized concept file"
        );
        Self::decode(&fs::read(path)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.encode()?;
        let mut file = fs::File::create_new(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
}
