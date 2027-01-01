//! Native shared encoder only. Keep the numeric tags of the two public
//! CRAN-B-261231-006 experiment formats for bit-exact interchange.
use super::network::Residual;
use super::*;
use crate::lm::attention::Attention;
type Weights = BTreeMap<String, Vec<f64>>;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub enum Family {
    Heads,
    Prior,
}
impl TryFrom<u32> for Family {
    type Error = &'static str;
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            4 => Ok(Self::Heads),
            15 => Ok(Self::Prior),
            _ => Err("unsupported event routing"),
        }
    }
}
impl From<Family> for u32 {
    fn from(f: Family) -> Self {
        match f {
            Family::Heads => 4,
            Family::Prior => 15,
        }
    }
}
impl Family {
    pub fn mode(self, _key: u64) -> WorkingMode {
        let attn = Attention::content(4);
        match self {
            Self::Heads => WorkingMode::Attentive(attn),
            Self::Prior => WorkingMode::Prior(attn),
        }
    }
    pub(crate) fn residual(self, _seed: u64) -> Residual {
        Residual::Off
    }
}
pub struct Encoder {
    pub(crate) trainer: Box<Trainer>,
    pub(crate) kind: Family,
}
impl Encoder {
    pub fn new(kind: Family, seed: u64) -> Self {
        Self {
            trainer: Box::new(fresh(seed)),
            kind,
        }
    }
    pub fn routing_key(&self) -> u64 {
        0
    }
    pub fn family(&self) -> Family {
        self.kind
    }
    pub fn weights(&self) -> Weights {
        self.trainer
            .model()
            .weights()
            .iter()
            .map(|(k, x)| (k.to_string(), x.data().to_vec()))
            .collect()
    }
    pub fn import(&mut self, w: &Weights) {
        self.trainer
            .import_ports(w)
            .expect("invalid fresh event encoder")
    }
    pub fn step_count(&self) -> u64 {
        self.trainer.step_count()
    }
    pub fn state(&self) -> Vec<u8> {
        let mut buf = vec![];
        self.trainer
            .write_buffer(&mut buf)
            .expect("in-memory checkpoint");
        buf
    }
    pub fn signals(&self) -> Vec<f64> {
        self.trainer
            .model()
            .port_signals(self.kind.mode(0))
            .expect("invalid event encoder")
    }
    pub fn update<F: FnOnce(&[f64]) -> (f64, Vec<f64>)>(
        &mut self,
        lr: f64,
        f: F,
    ) -> crate::Result<f64> {
        self.trainer.update_events_with(
            &signal::events(&signal::atoms())?,
            self.kind.mode(0),
            lr,
            f,
        )
    }
}

impl Encoder {
    pub(super) fn restored_prior(bytes: &[u8]) -> crate::Result<Self> {
        Ok(Self {trainer: Box::new(Trainer::read_buffer(bytes)?), kind: Family::Prior})
    }
    pub fn clock(&self) -> u64 { self.trainer.step_count() }
}

impl Encoder{
    pub(super) fn trainer(&mut self)->&mut Trainer{&mut self.trainer}
}
