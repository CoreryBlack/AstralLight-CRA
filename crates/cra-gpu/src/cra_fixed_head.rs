use std::ffi::CStr;
use std::rc::Rc;

use super::super::{PairKernel, PairShape};
use super::{
    CraRead, CraSlots, Device, Error, Float, Function, Gemm, Int, Matrix, Module, PairOutput,
    PoolInput, PoolOutput, PoolShape, ProjectedWriteInput, ProjectedWriteScratch,
    ProjectedWriteShape, ProjectedWriteWeights, ReadInput, ReadOutput, ReadShape, Result, Stream,
    WriteOutput, queue, ready,
};

#[path = "cra_fixed_head_vjp.rs"]
mod vjp;
pub use vjp::{FixedHeadGradients, FixedHeadVjp};

/// One normalized-activation head, with learned pair selection and RoPE base 10,000.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedHeadShape {
    pub rows: usize,
    pub context: usize,
    pub token: usize,
    pub head: usize,
    pub state: usize,
    pub relation: usize,
    pub shortlist: usize,
    pub cap: usize,
    pub slots: usize,
    pub rounds: usize,
}

impl FixedHeadShape {
    fn validate(self) -> Result<()> {
        self.read().validate()?;
        if self.head % 2 != 0
            || !(1..=4096).contains(&self.token)
            || !(1..=128).contains(&self.state)
            || !(1..=32).contains(&self.shortlist)
            || !(1..=16).contains(&self.slots)
            || !(1..=8).contains(&self.rounds)
        {
            return Err(Error::Invalid("fixed CRA head shape"));
        }
        Ok(())
    }
    fn read(self) -> ReadShape {
        ReadShape {
            rows: self.rows,
            context: self.context,
            key: self.head,
            value: self.head,
            relation: self.relation,
            cap: self.cap,
        }
    }
    fn pair(self) -> PairShape {
        PairShape {
            batch: self.rows / self.context,
            context: self.context,
            width: self.relation,
            shortlist: self.shortlist,
            pair_cap: self.cap,
        }
    }
    fn write(self) -> ProjectedWriteShape {
        ProjectedWriteShape {
            rows: self.rows,
            token: self.token,
            state: self.state,
            value: self.head,
        }
    }
    fn pool(self) -> PoolShape {
        PoolShape {
            rows: self.rows,
            slots: self.slots,
            key: self.state,
            value: self.head,
        }
    }
}

/// Learned matrices use contiguous row-major `[out, in]` storage; slot IDs use
/// `[slot, state]`, and the bias buffers are scalar (pair) and `[state]` (write).
#[derive(Clone, Copy)]
pub struct FixedHeadWeights<'a> {
    pub query: &'a Float,
    pub key: &'a Float,
    pub value: &'a Float,
    pub state_query: &'a Float,
    pub init: &'a Float,
    pub slot_ids: &'a Float,
    pub left: &'a Float,
    pub right: &'a Float,
    pub relation_query: &'a Float,
    pub pair_weight: &'a Float,
    pub pair_gate: &'a Float,
    pub pair_bias: &'a Float,
    pub write_gate: &'a Float,
    pub write_bias: &'a Float,
    pub write_delta: &'a Float,
    pub pool_query: &'a Float,
    pub pool_state: &'a Float,
}

impl FixedHeadWeights<'_> {
    fn ready(self, stream: &Stream, s: FixedHeadShape) -> bool {
        let (d, k, h, j) = (s.token, s.head, s.state, s.relation);
        [
            (self.query, k * d),
            (self.key, k * d),
            (self.value, k * d),
            (self.state_query, k * h),
            (self.init, h * d),
            (self.slot_ids, s.slots * h),
            (self.left, j * k),
            (self.right, j * k),
            (self.relation_query, j * (d + h)),
            (self.pair_weight, k * (2 * k + j)),
            (self.pair_gate, d + h),
            (self.pair_bias, 1),
            (self.write_gate, h * (d + h + k)),
            (self.write_bias, h),
            (self.write_delta, h * k),
            (self.pool_query, h * d),
            (self.pool_state, h * h),
        ]
        .into_iter()
        .all(|(b, n)| ready(stream, b, n))
    }
}

pub struct FixedHeadOps<'a> {
    pub pair: &'a PairKernel,
    pub read: &'a CraRead,
    pub slots: &'a CraSlots,
}

struct Round {
    joined: Float,
    query: Float,
    relation_query: Float,
    gate_logits: Float,
    pairs: PairOutput,
    read: ReadOutput,
    write: WriteOutput,
}

pub struct FixedRoundTrace<'a> {
    pub pairs: &'a PairOutput,
    pub read: &'a ReadOutput,
    pub write: &'a WriteOutput,
}

/// Explicit baseline tape. Keeps row/context probabilities for every slot and
/// round; its size is not the final tiled or training-memory budget.
pub struct FixedHeadTape {
    shape: FixedHeadShape,
    submitted: bool,
    base_query: Float,
    key: Float,
    value: Float,
    left: Float,
    right: Float,
    projected_init: Float,
    initial: Vec<Float>,
    rounds: Vec<Round>,
    write: ProjectedWriteScratch,
    pool_query: Float,
    slot_key: Float,
    keys: Float,
    reads: Float,
    statuses: Int,
    output: PoolOutput,
}

impl FixedHeadTape {
    pub fn allocate(device: &Device, s: FixedHeadShape) -> Result<Self> {
        s.validate()?;
        let n = s.rows;
        let row = |width| device.allocate(n * width);
        let initial = (0..s.slots)
            .map(|_| row(s.state))
            .collect::<Result<Vec<_>>>()?;
        let rounds = (0..s.slots * s.rounds)
            .map(|_| {
                Ok(Round {
                    joined: row(s.token + s.state)?,
                    query: row(s.head)?,
                    relation_query: row(s.relation)?,
                    gate_logits: row(1)?,
                    pairs: PairOutput::allocate(device, s.pair())?,
                    read: ReadOutput::allocate(device, s.read())?,
                    write: WriteOutput::allocate(device, n, s.state)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            shape: s,
            submitted: false,
            base_query: row(s.head)?,
            key: row(s.head)?,
            value: row(s.head)?,
            left: row(s.relation)?,
            right: row(s.relation)?,
            projected_init: row(s.state)?,
            initial,
            rounds,
            write: ProjectedWriteScratch::allocate(device, s.write())?,
            pool_query: row(s.state)?,
            slot_key: row(s.state)?,
            keys: row(s.slots * s.state)?,
            reads: row(s.slots * s.head)?,
            statuses: device.allocate(n * s.slots)?,
            output: PoolOutput::allocate(device, s.pool())?,
        })
    }

    /// After a successful submission, inspect per-row statuses before using data.
    pub fn round(&self, round: usize, slot: usize) -> Option<FixedRoundTrace<'_>> {
        if !self.submitted || round >= self.shape.rounds || slot >= self.shape.slots {
            return None;
        }
        let t = &self.rounds[round * self.shape.slots + slot];
        Some(FixedRoundTrace {
            pairs: &t.pairs,
            read: &t.read,
            write: &t.write,
        })
    }

    /// The head output before the enclosing layer's multihead output projection.
    pub fn output(&self) -> &PoolOutput {
        &self.output
    }
}

pub struct FixedHead {
    module: Module,
    rotate: Function,
    seed: Function,
    join: Function,
    pack_pool: Function,
}

impl FixedHead {
    /// # Safety
    /// PTX must be the trusted strict-FP32 build of `cra_head.cu`, with the
    /// documented signatures, launch geometry and buffer bounds.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        Ok(Self {
            rotate: module.function(c"cra_head_rotate_fp32")?,
            seed: module.function(c"cra_head_seed_fp32")?,
            join: module.function(c"cra_head_join_fp32")?,
            pack_pool: module.function(c"cra_head_pack_pool_fp32")?,
            module,
        })
    }

    /// Queue all rounds on one stream, reusing shared K/V and relation endpoint
    /// projections. No host reads occur between rounds. Completion and row
    /// validity are separate: the caller checks output status after synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        stream: &mut Stream,
        gemm: &mut Gemm,
        ops: FixedHeadOps<'_>,
        activation: &Float,
        segments: &Int,
        w: FixedHeadWeights<'_>,
        t: &mut FixedHeadTape,
    ) -> Result<()> {
        let s = t.shape;
        let n = s.rows;
        if !Rc::ptr_eq(&self.module.ctx, &stream.0.ctx)
            || !stream.owns(&t.key)
            || !gemm.is_bound_to(stream)
            || !ready(stream, activation, n * s.token)
            || !ready(stream, segments, n)
            || !w.ready(stream, s)
        {
            return Err(Error::Invalid("fixed CRA head operand"));
        }
        t.submitted = false;
        for flag in [
            &t.output.weights.initialized,
            &t.output.pooled.initialized,
            &t.output.status.initialized,
        ] {
            flag.set(false);
        }
        let (dk, dh, dt) = (s.head, s.state, s.token);
        let [rows, context, head, state, token, slots] =
            [n, s.context, dk, dh, dt, s.slots].map(|x| x as i32);
        let seg = segments.ptr;
        project(gemm, n, (activation, dt), w.key, (&mut t.key, dk), 0.0)?;
        let key = t.key.ptr;
        let no_base = 0_u64;
        queue(
            &self.module,
            self.rotate,
            stream,
            n,
            &mut args![key, no_base, seg, rows, context, head],
            "CRA rotate shared keys",
        )?;
        project(gemm, n, (activation, dt), w.value, (&mut t.value, dk), 0.0)?;
        project(
            gemm,
            n,
            (&t.key, dk),
            w.left,
            (&mut t.left, s.relation),
            0.0,
        )?;
        project(
            gemm,
            n,
            (&t.key, dk),
            w.right,
            (&mut t.right, s.relation),
            0.0,
        )?;
        project(
            gemm,
            n,
            (activation, dt),
            w.query,
            (&mut t.base_query, dk),
            0.0,
        )?;
        project(
            gemm,
            n,
            (activation, dt),
            w.init,
            (&mut t.projected_init, dh),
            0.0,
        )?;
        let (init, ids) = (t.projected_init.ptr, w.slot_ids.ptr);
        for (slot, initial) in t.initial.iter_mut().enumerate() {
            let (slot, output) = (slot as i32, initial.ptr);
            initial.initialized.set(false);
            queue(
                &self.module,
                self.seed,
                stream,
                n,
                &mut args![init, ids, seg, rows, state, slots, slot, output],
                "CRA seed slot",
            )?;
            initial.initialized.set(true);
        }
        let (x, base, bias) = (activation.ptr, t.base_query.ptr, w.pair_bias.ptr);
        for index in 0..t.rounds.len() {
            let (done, next) = t.rounds.split_at_mut(index);
            let r = &mut next[0];
            let previous = if index < s.slots {
                &t.initial[index]
            } else {
                &done[index - s.slots].write.next
            };
            let (prev, joined, logits) = (previous.ptr, r.joined.ptr, r.gate_logits.ptr);
            r.joined.initialized.set(false);
            r.gate_logits.initialized.set(false);
            queue(
                &self.module,
                self.join,
                stream,
                n,
                &mut args![x, prev, bias, seg, rows, token, state, joined, logits],
                "CRA join activation and slot",
            )?;
            r.joined.initialized.set(true);
            r.gate_logits.initialized.set(true);
            project(
                gemm,
                n,
                (previous, dh),
                w.state_query,
                (&mut r.query, dk),
                0.0,
            )?;
            let query = r.query.ptr;
            queue(
                &self.module,
                self.rotate,
                stream,
                n,
                &mut args![query, base, seg, rows, context, head],
                "CRA rotate slot queries",
            )?;
            project(
                gemm,
                n,
                (&r.joined, dt + dh),
                w.relation_query,
                (&mut r.relation_query, s.relation),
                0.0,
            )?;
            project(
                gemm,
                n,
                (&r.joined, dt + dh),
                w.pair_gate,
                (&mut r.gate_logits, 1),
                1.0,
            )?;
            ops.pair.launch(
                stream,
                s.pair(),
                &r.relation_query,
                &t.left,
                &t.right,
                segments,
                &mut r.pairs,
            )?;
            ops.read.forward(
                stream,
                gemm,
                s.read(),
                ReadInput {
                    q: &r.query,
                    k: &t.key,
                    v: &t.value,
                    relation_q: &r.relation_query,
                    left: &t.left,
                    right: &t.right,
                    gate_logits: &r.gate_logits,
                    pair_weight: w.pair_weight,
                    segments,
                    pairs: &r.pairs,
                },
                &mut r.read,
            )?;
            ops.slots.write_projected(
                stream,
                gemm,
                s.write(),
                ProjectedWriteInput {
                    token: activation,
                    state: previous,
                    read: &r.read.mixed,
                    segments,
                    status: &r.read.status,
                },
                ProjectedWriteWeights {
                    gate: w.write_gate,
                    bias: w.write_bias,
                    delta: w.write_delta,
                },
                &mut t.write,
                &mut r.write,
            )?;
        }

        project(
            gemm,
            n,
            (activation, dt),
            w.pool_query,
            (&mut t.pool_query, dh),
            0.0,
        )?;
        for flag in [
            &t.keys.initialized,
            &t.reads.initialized,
            &t.statuses.initialized,
        ] {
            flag.set(false);
        }
        let (keys, reads, statuses) = (t.keys.ptr, t.reads.ptr, t.statuses.ptr);
        for (slot, last) in t.rounds[(s.rounds - 1) * s.slots..].iter().enumerate() {
            project(
                gemm,
                n,
                (&last.write.next, dh),
                w.pool_state,
                (&mut t.slot_key, dh),
                0.0,
            )?;
            let (key, latest, status, slot) = (
                t.slot_key.ptr,
                last.read.mixed.ptr,
                last.write.status.ptr,
                slot as i32,
            );
            queue(
                &self.module,
                self.pack_pool,
                stream,
                n,
                &mut args![
                    key, latest, status, rows, state, head, slots, slot, keys, reads, statuses
                ],
                "CRA pack final slots",
            )?;
        }
        for flag in [
            &t.keys.initialized,
            &t.reads.initialized,
            &t.statuses.initialized,
        ] {
            flag.set(true);
        }
        ops.slots.pool(
            stream,
            s.pool(),
            PoolInput {
                query: &t.pool_query,
                keys: &t.keys,
                latest: &t.reads,
                segments,
                slot_status: &t.statuses,
            },
            &mut t.output,
        )?;
        t.submitted = true;
        Ok(())
    }
}

fn project(
    gemm: &mut Gemm,
    rows: usize,
    (input, width): (&Float, usize),
    weight: &Float,
    (out, features): (&mut Float, usize),
    beta: f32,
) -> Result<()> {
    let m = |rows, cols, transpose| Matrix {
        rows,
        cols,
        batch: 1,
        transpose,
    };
    gemm.multiply(
        (input, m(rows, width, false)),
        (weight, m(features, width, true)),
        (out, m(rows, features, false)),
        1.0,
        beta,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formal_head_shape_checks_rope_and_packed_rows() {
        let s = FixedHeadShape {
            rows: 1024,
            context: 1024,
            token: 512,
            head: 64,
            state: 64,
            relation: 32,
            shortlist: 8,
            cap: 16,
            slots: 3,
            rounds: 2,
        };
        assert!(s.validate().is_ok());
        assert!(FixedHeadShape { head: 63, ..s }.validate().is_err());
        assert!(FixedHeadShape { context: 0, ..s }.validate().is_err());
        assert!(FixedHeadShape { rows: 1023, ..s }.validate().is_err());
        assert!(FixedHeadShape { rounds: 0, ..s }.validate().is_err());
        assert!(FixedHeadShape { slots: 17, ..s }.validate().is_err());
    }
}
