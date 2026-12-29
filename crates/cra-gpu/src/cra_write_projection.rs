use std::rc::Rc;

use super::{
    CraSlots, Device, Error, Float, Gemm, Int, Matrix, Result, Stream, WriteInput, WriteOutput,
    extent, ready,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedWriteShape {
    pub rows: usize,
    pub token: usize,
    pub state: usize,
    pub value: usize,
}

impl ProjectedWriteShape {
    fn validate(self) -> Result<()> {
        super::write_extent(self.rows, self.state)?;
        if !(1..=4096).contains(&self.token) || !(1..=128).contains(&self.value) {
            return Err(Error::Invalid("CRA projected write shape"));
        }
        Ok(())
    }
    fn features(self) -> usize {
        self.token + self.state + self.value
    }
}

pub struct ProjectedWriteInput<'a> {
    pub token: &'a Float,
    pub state: &'a Float,
    pub read: &'a Float,
    pub segments: &'a Int,
    pub status: &'a Int,
}

/// Row-major gate `[state, token + state + value]` and delta `[state, value]`.
pub struct ProjectedWriteWeights<'a> {
    pub gate: &'a Float,
    pub bias: &'a Float,
    pub delta: &'a Float,
}

pub struct ProjectedWriteScratch {
    shape: ProjectedWriteShape,
    pub(super) features: Float,
    pub(super) read: Float,
    pub(super) logits: Float,
    pub(super) delta: Float,
}

impl ProjectedWriteScratch {
    pub fn allocate(device: &Device, s: ProjectedWriteShape) -> Result<Self> {
        s.validate()?;
        Ok(Self {
            shape: s,
            features: device.allocate(s.rows * s.features())?,
            read: device.allocate(s.rows * s.value)?,
            logits: device.allocate(s.rows * s.state)?,
            delta: device.allocate(s.rows * s.state)?,
        })
    }
}

impl CraSlots {
    /// Queue one canonical write transition. The read and previous state stay
    /// on the stream. Padding and failed rows are not read during packing.
    /// Scratch may be reused on this stream after the transition is queued.
    #[allow(clippy::too_many_arguments)]
    pub fn write_projected(
        &self,
        stream: &Stream,
        gemm: &mut Gemm,
        s: ProjectedWriteShape,
        i: ProjectedWriteInput<'_>,
        w: ProjectedWriteWeights<'_>,
        b: &mut ProjectedWriteScratch,
        o: &mut WriteOutput,
    ) -> Result<()> {
        s.validate()?;
        let n = s.rows;
        let f = s.features();
        let h = n * s.state;
        if s != b.shape
            || !Rc::ptr_eq(&self.module.ctx, &stream.0.ctx)
            || !gemm.is_bound_to(stream)
            || !ready(stream, i.segments, n)
            || !ready(stream, i.status, n)
            || ![
                (i.token, n * s.token),
                (i.state, h),
                (i.read, n * s.value),
                (w.gate, s.state * f),
                (w.bias, s.state),
                (w.delta, s.state * s.value),
            ]
            .into_iter()
            .all(|(p, l)| ready(stream, p, l))
            || ![
                (&b.features, n * f),
                (&b.read, n * s.value),
                (&b.logits, h),
                (&b.delta, h),
                (&o.next, h),
                (&o.gate, h),
            ]
            .into_iter()
            .all(|(p, l)| extent(stream, p, l))
            || !extent(stream, &o.status, n)
        {
            return Err(Error::Invalid("CRA projected write operand"));
        }
        for flag in [
            &o.next.initialized,
            &o.gate.initialized,
            &o.status.initialized,
        ] {
            flag.set(false);
        }
        let (token, state, read, bias, segments, status) = (
            i.token.ptr,
            i.state.ptr,
            i.read.ptr,
            w.bias.ptr,
            i.segments.ptr,
            i.status.ptr,
        );
        let (features, masked_read, logits) = (b.features.ptr, b.read.ptr, b.logits.ptr);
        let [rows, dt, dh, dv] = [n, s.token, s.state, s.value].map(|x| x as i32);
        self.submit(
            self.prepare_write,
            stream,
            n,
            &mut args![
                token,
                state,
                read,
                bias,
                segments,
                status,
                rows,
                dt,
                dh,
                dv,
                features,
                masked_read,
                logits
            ],
            &[
                &b.features.initialized,
                &b.read.initialized,
                &b.logits.initialized,
            ],
            "CRA projected write packing",
        )?;
        let mat = |rows, cols, transpose| Matrix {
            rows,
            cols,
            batch: 1,
            transpose,
        };
        gemm.multiply(
            (&b.features, mat(n, f, false)),
            (w.gate, mat(s.state, f, true)),
            (&mut b.logits, mat(n, s.state, false)),
            1.0,
            1.0,
        )?;
        gemm.multiply(
            (&b.read, mat(n, s.value, false)),
            (w.delta, mat(s.state, s.value, true)),
            (&mut b.delta, mat(n, s.state, false)),
            1.0,
            0.0,
        )?;
        self.write(
            stream,
            n,
            s.state,
            WriteInput {
                state: i.state,
                logits: &b.logits,
                delta: &b.delta,
                segments: i.segments,
                status: i.status,
            },
            o,
        )
    }
}
