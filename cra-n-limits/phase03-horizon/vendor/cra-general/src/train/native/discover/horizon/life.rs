//! Restartable within-individual state at a closed evidence boundary.
//! A deployment has only a deployed predictor. A resumption also has the
//! optimizer, plastic graph, learning position, and the person's own evidence.
//! No other individual's feedback or environment answer key is included.
use super::*;
use crate::Error;

#[derive(Serialize, Deserialize)]
pub struct Life<I> {
    version: u32,
    pub seed: u64,
    pub protocol: String,
    pub after: usize,
    pub policy: Policy,
    pub cursor: Cursor,
    pub experience: Journal,
    pub image: I,
    pub prefix: [String; 4],
}
impl<I> Life<I> {
    pub fn capture<M: Learner<Image = I>>(
        model: &M,
        cursor: &Cursor,
        experience: &Journal,
        policy: Policy,
        seed: u64,
        protocol: &str,
        after: usize,
        prefix: [String; 4],
    ) -> Self {
        assert_eq!(model.clocks(), cursor.clocks());
        Self {
            version: 1,
            seed,
            protocol: protocol.to_owned(),
            after,
            policy,
            cursor: cursor.clone(),
            experience: experience.clone(),
            image: model.snapshot(),
            prefix,
        }
    }
    pub fn open<M: Learner<Image = I>>(
        self,
        seed: u64,
        protocol: &str,
        policy: Policy,
        prefix: [String; 4],
    ) -> Result<(M, Cursor, Journal)> {
        if self.version != 1
            || self.seed != seed
            || self.protocol != protocol
            || self.policy != policy
            || self.prefix != prefix
            || self.experience.experiences.len() > self.after
        {
            return Err(Error::Value(
                "incompatible individual or feedback prefix".into(),
            ));
        }
        let net = M::resume(&self.image)?;
        if net.clocks() != self.cursor.clocks() {
            return Err(Error::Value("different optimizer clock".into()));
        }
        Ok((net, self.cursor, self.experience))
    }
}
impl Cursor {
    pub fn clocks(&self) -> [usize; 2] {
        [self.math, self.events + self.math - self.joint]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuse_foreign_history() {
        let p = super::super::super::policy::Arm::Locked.anchor().unwrap();
        let z = Fused::start(82, Some(Graph::new(p, 7)));
        let n = || {
            Life::capture(
                &z,
                &Cursor::default(),
                &Journal::default(),
                Policy::Temporal,
                82,
                "test",
                0,
                Default::default(),
            )
        };
        assert!(
            n().open::<Fused>(82, "test", Policy::Temporal, Default::default())
                .is_ok()
        );
        assert!(
            n().open::<Fused>(838, "test", Policy::Temporal, Default::default())
                .is_err()
        );
        assert!(
            n().open::<Fused>(82, "test", Policy::Quick, Default::default())
                .is_err()
        );
        assert!(
            n().open::<Fused>(
                82,
                "test",
                Policy::Temporal,
                std::array::from_fn(|_| "other".into())
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod presets {
    use super::*;
    #[test]
    fn explicit_route_survives_start_and_resume() {
        let shape = super::super::super::policy::Arm::Locked.anchor().unwrap();
        for mask in [[false, false], [true, false], [false, true], [true, true]] {
            let mut g = Graph::new(shape, 771);
            for (i, &on) in mask.iter().enumerate() {
                if on {
                    g.flip_interaction(i);
                }
            }
            let z = Fused::start(142, Some(g));
            assert_eq!(z.mixed(), mask);
            let y = Fused::resume(&z.snapshot()).unwrap();
            assert_eq!(y.mixed(), mask);
        }
    }
}
