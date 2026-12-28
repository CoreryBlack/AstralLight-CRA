use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use super::{Device, DeviceBuffer, Element, Gemm, Matrix, Module, PairOutput, Stream};
use crate::ffi::Handle;
use crate::{Error, Result, check};

type Float = DeviceBuffer<f32>;
type Int = DeviceBuffer<i32>;
type Function = NonNull<c_void>;

#[derive(Clone, Copy, Debug)]
pub struct ReadShape {
    pub rows: usize,
    pub context: usize,
    pub key: usize,
    pub value: usize,
    pub relation: usize,
    pub cap: usize,
}

impl ReadShape {
    fn validate(self) -> Result<()> {
        if (1..=65_536).contains(&self.rows)
            && (1..=1024).contains(&self.context)
            && self.rows % self.context == 0
            && [self.key, self.value, self.relation, self.cap]
                .into_iter()
                .all(|x| (1..=128).contains(&x))
        {
            Ok(())
        } else {
            Err(Error::Invalid("CRA read shape"))
        }
    }
    fn feature(self) -> usize {
        2 * self.value + self.relation
    }
}

#[derive(Clone, Copy)]
pub struct ReadInput<'a> {
    pub q: &'a Float,
    pub k: &'a Float,
    pub v: &'a Float,
    pub relation_q: &'a Float,
    pub left: &'a Float,
    pub right: &'a Float,
    pub gate_logits: &'a Float,
    pub pair_weight: &'a Float,
    pub segments: &'a Int,
    pub pairs: &'a PairOutput,
}

pub struct ReadOutput {
    pub position_weights: Float,
    pub relation_weights: Float,
    pub gate: Float,
    pub mixed: Float,
    pub status: Int,
    features: Float,
    scores: Float,
    values: Float,
    pack_status: Int,
}

impl ReadOutput {
    pub fn allocate(device: &Device, s: ReadShape) -> Result<Self> {
        s.validate()?;
        let pairs = s.rows * s.cap;
        Ok(Self {
            position_weights: device.allocate(s.rows * s.context)?,
            relation_weights: device.allocate(pairs)?,
            gate: device.allocate(s.rows)?,
            mixed: device.allocate(s.rows * s.value)?,
            status: device.allocate(s.rows)?,
            features: device.allocate(pairs * s.feature())?,
            scores: device.allocate(pairs)?,
            values: device.allocate(pairs * s.value)?,
            pack_status: device.allocate(s.rows)?,
        })
    }
}

fn extent<T: Element>(stream: &Stream, buffer: &DeviceBuffer<T>, len: usize) -> bool {
    stream.owns(buffer) && len == buffer.len
}
fn ready<T: Element>(stream: &Stream, buffer: &DeviceBuffer<T>, len: usize) -> bool {
    extent(stream, buffer, len) && buffer.initialized.get()
}
macro_rules! args { ($($x:ident),+ $(,)?) => { [$((&raw const $x).cast_mut().cast()),+] }; }

#[cfg(feature = "v02-parity-probe")]
#[path = "shortlist_v02_probe.rs"]
pub mod v02_probe;

#[path = "cra_fixed_head.rs"]
mod fixed_head;
pub use fixed_head::{
    FixedHead, FixedHeadGradients, FixedHeadOps, FixedHeadShape, FixedHeadTape, FixedHeadVjp,
    FixedHeadWeights, FixedRoundTrace,
};
#[path = "cra_vjp.rs"]
mod vjp;
pub use vjp::{CraReadVjp, ReadGradients};
#[path = "cra_write_projection.rs"]
mod write_projection;
pub use write_projection::{
    ProjectedWriteInput, ProjectedWriteScratch, ProjectedWriteShape, ProjectedWriteWeights,
};

fn queue(
    module: &Module,
    function: Function,
    stream: &Stream,
    rows: usize,
    args: &mut [Handle],
    name: &'static str,
) -> Result<()> {
    if !Rc::ptr_eq(&module.ctx, &stream.0.ctx) {
        return Err(Error::Invalid("CRA module context"));
    }
    module.ctx.with_pending(|api| {
        check(name, unsafe {
            (api.launch)(
                function.as_ptr(),
                rows as u32,
                1,
                1,
                128,
                1,
                1,
                0,
                stream.0.handle.as_ptr(),
                args.as_mut_ptr(),
                null_mut(),
            )
        })
    })
}

/// A single projected head/slot read. The caller owns round order and reuses
/// the same K/V and role tables for every slot and round.
pub struct CraRead {
    module: Module,
    pack: Function,
    read: Function,
}

impl CraRead {
    /// # Safety
    /// PTX must be built from this crate's audited `cra_reads.cu`, using the
    /// documented FP32 flags, symbols and buffer bounds.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        Ok(Self {
            pack: module.function(c"cra_pack_relation_fp32")?,
            read: module.function(c"cra_dual_read_fp32")?,
            module,
        })
    }

    /// Queue relation feature gather, pair value GEMM and independent softmax
    /// reads. Inspect status before publishing any result. Keeps score weights
    /// as a bounded `[rows, context + cap]` tape for parity; not a tiled runtime.
    pub fn forward(
        &self,
        stream: &Stream,
        gemm: &mut Gemm,
        s: ReadShape,
        i: ReadInput<'_>,
        o: &mut ReadOutput,
    ) -> Result<()> {
        s.validate()?;
        let n = s.rows;
        let np = n * s.cap;
        let f = s.feature();
        let input = [
            (i.q, n * s.key),
            (i.k, n * s.key),
            (i.v, n * s.value),
            (i.relation_q, n * s.relation),
            (i.left, n * s.relation),
            (i.right, n * s.relation),
            (i.gate_logits, n),
            (i.pair_weight, f * s.value),
        ];
        let int = [
            (i.segments, n),
            (&i.pairs.pairs, np * 2),
            (&i.pairs.pair_counts, n),
            (&i.pairs.status, n),
        ];
        let output = [
            (&o.features, np * f),
            (&o.scores, np),
            (&o.values, np * s.value),
            (&o.position_weights, n * s.context),
            (&o.relation_weights, np),
            (&o.gate, n),
            (&o.mixed, n * s.value),
        ];
        if !gemm.is_bound_to(stream)
            || !input.into_iter().all(|(p, l)| ready(stream, p, l))
            || !int.into_iter().all(|(p, l)| ready(stream, p, l))
            || !output.into_iter().all(|(p, l)| extent(stream, p, l))
            || !extent(stream, &o.pack_status, n)
            || !extent(stream, &o.status, n)
        {
            return Err(Error::Invalid("CRA read extent or unwritten input"));
        }
        for (buffer, _) in output {
            buffer.initialized.set(false);
        }
        o.pack_status.initialized.set(false);
        o.status.initialized.set(false);
        let (rq, left, right, v) = (i.relation_q.ptr, i.left.ptr, i.right.ptr, i.v.ptr);
        let (pairs, counts, proposal, segments) = (
            i.pairs.pairs.ptr,
            i.pairs.pair_counts.ptr,
            i.pairs.status.ptr,
            i.segments.ptr,
        );
        let [rows, context, dk, dv, j, cap] =
            [n, s.context, s.key, s.value, s.relation, s.cap].map(|x| x as i32);
        let (features, scores, pack_status) = (o.features.ptr, o.scores.ptr, o.pack_status.ptr);
        queue(
            &self.module,
            self.pack,
            stream,
            n,
            &mut args![
                rq,
                left,
                right,
                v,
                pairs,
                counts,
                proposal,
                segments,
                rows,
                context,
                dv,
                j,
                cap,
                features,
                scores,
                pack_status
            ],
            "CRA pack relation",
        )?;
        o.features.initialized.set(true);
        o.scores.initialized.set(true);
        o.pack_status.initialized.set(true);
        let mat = |rows, cols, transpose| Matrix {
            rows,
            cols,
            batch: 1,
            transpose,
        };
        gemm.multiply(
            (&o.features, mat(np, f, false)),
            (i.pair_weight, mat(s.value, f, true)),
            (&mut o.values, mat(np, s.value, false)),
            1.0,
            0.0,
        )?;
        let (q, k, projected, logits) = (i.q.ptr, i.k.ptr, o.values.ptr, i.gate_logits.ptr);
        let (position, relation, gate, mixed, status) = (
            o.position_weights.ptr,
            o.relation_weights.ptr,
            o.gate.ptr,
            o.mixed.ptr,
            o.status.ptr,
        );
        queue(
            &self.module,
            self.read,
            stream,
            n,
            &mut args![
                q,
                k,
                v,
                segments,
                counts,
                pack_status,
                scores,
                projected,
                logits,
                rows,
                context,
                dk,
                dv,
                cap,
                position,
                relation,
                gate,
                mixed,
                status
            ],
            "CRA dual read",
        )?;
        for buffer in [&o.position_weights, &o.relation_weights, &o.gate, &o.mixed] {
            buffer.initialized.set(true);
        }
        o.status.initialized.set(true);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PoolShape {
    pub rows: usize,
    pub slots: usize,
    pub key: usize,
    pub value: usize,
}
impl PoolShape {
    fn validate(self) -> Result<()> {
        if (1..=65_536).contains(&self.rows)
            && (1..=16).contains(&self.slots)
            && [self.key, self.value]
                .into_iter()
                .all(|n| (1..=128).contains(&n))
        {
            Ok(())
        } else {
            Err(Error::Invalid("CRA pool shape"))
        }
    }
}

pub struct PoolInput<'a> {
    pub query: &'a Float,
    pub keys: &'a Float,
    pub latest: &'a Float,
    pub segments: &'a Int,
    pub slot_status: &'a Int,
}
pub struct PoolOutput {
    pub weights: Float,
    pub pooled: Float,
    pub status: Int,
}
impl PoolOutput {
    pub fn allocate(device: &Device, s: PoolShape) -> Result<Self> {
        s.validate()?;
        Ok(Self {
            weights: device.allocate(s.rows * s.slots)?,
            pooled: device.allocate(s.rows * s.value)?,
            status: device.allocate(s.rows)?,
        })
    }
}
pub struct PoolVjp {
    pub query: Float,
    pub keys: Float,
    pub latest: Float,
    pub status: Int,
}
impl PoolVjp {
    pub fn allocate(device: &Device, s: PoolShape) -> Result<Self> {
        s.validate()?;
        Ok(Self {
            query: device.allocate(s.rows * s.key)?,
            keys: device.allocate(s.rows * s.slots * s.key)?,
            latest: device.allocate(s.rows * s.slots * s.value)?,
            status: device.allocate(s.rows)?,
        })
    }
}

pub struct WriteInput<'a> {
    pub state: &'a Float,
    pub logits: &'a Float,
    pub delta: &'a Float,
    pub segments: &'a Int,
    pub status: &'a Int,
}
pub struct WriteOutput {
    pub next: Float,
    pub gate: Float,
    pub status: Int,
}
pub struct WriteVjp {
    pub state: Float,
    pub logits: Float,
    pub delta: Float,
    pub status: Int,
}
impl WriteOutput {
    pub fn allocate(device: &Device, rows: usize, width: usize) -> Result<Self> {
        let n = write_extent(rows, width)?;
        Ok(Self {
            next: device.allocate(n)?,
            gate: device.allocate(n)?,
            status: device.allocate(rows)?,
        })
    }
}
impl WriteVjp {
    pub fn allocate(device: &Device, rows: usize, width: usize) -> Result<Self> {
        let n = write_extent(rows, width)?;
        Ok(Self {
            state: device.allocate(n)?,
            logits: device.allocate(n)?,
            delta: device.allocate(n)?,
            status: device.allocate(rows)?,
        })
    }
}
fn write_extent(rows: usize, width: usize) -> Result<usize> {
    if (1..=65_536).contains(&rows) && (1..=128).contains(&width) {
        Ok(rows * width)
    } else {
        Err(Error::Invalid("CRA write shape"))
    }
}

pub struct CraSlots {
    module: Module,
    prepare_write: Function,
    write: Function,
    write_vjp: Function,
    pool: Function,
    pool_vjp: Function,
}
impl CraSlots {
    /// # Safety
    /// PTX must implement the audited `cra_slots.cu` ABI using strict FP32 flags.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        Ok(Self {
            prepare_write: module.function(c"cra_prepare_write_fp32")?,
            write: module.function(c"cra_write_fp32")?,
            write_vjp: module.function(c"cra_write_vjp_fp32")?,
            pool: module.function(c"cra_pool_fp32")?,
            pool_vjp: module.function(c"cra_pool_vjp_fp32")?,
            module,
        })
    }

    fn submit(
        &self,
        kernel: Function,
        stream: &Stream,
        rows: usize,
        args: &mut [Handle],
        flags: &[&std::cell::Cell<bool>],
        label: &'static str,
    ) -> Result<()> {
        for f in flags {
            f.set(false);
        }
        queue(&self.module, kernel, stream, rows, args, label)?;
        for f in flags {
            f.set(true);
        }
        Ok(())
    }

    pub fn write(
        &self,
        stream: &Stream,
        rows: usize,
        width: usize,
        i: WriteInput<'_>,
        o: &mut WriteOutput,
    ) -> Result<()> {
        let n = write_extent(rows, width)?;
        if ![i.state, i.logits, i.delta]
            .into_iter()
            .all(|p| ready(stream, p, n))
            || !ready(stream, i.segments, rows)
            || !ready(stream, i.status, rows)
            || !extent(stream, &o.next, n)
            || !extent(stream, &o.gate, n)
            || !extent(stream, &o.status, rows)
        {
            return Err(Error::Invalid("CRA write operand"));
        }
        let (state, logits, delta, status, segments) = (
            i.state.ptr,
            i.logits.ptr,
            i.delta.ptr,
            i.status.ptr,
            i.segments.ptr,
        );
        let (next, gate, out_status) = (o.next.ptr, o.gate.ptr, o.status.ptr);
        let (r, d) = (rows as i32, width as i32);
        self.submit(
            self.write,
            stream,
            rows,
            &mut args![
                state, logits, delta, status, segments, r, d, next, gate, out_status
            ],
            &[
                &o.next.initialized,
                &o.gate.initialized,
                &o.status.initialized,
            ],
            "CRA write",
        )
    }

    pub fn write_vjp(
        &self,
        stream: &Stream,
        shape: (usize, usize),
        i: WriteInput<'_>,
        f: &WriteOutput,
        d_next: &Float,
        o: &mut WriteVjp,
    ) -> Result<()> {
        let (rows, width) = shape;
        let n = write_extent(rows, width)?;
        let outputs = [&o.state, &o.logits, &o.delta];
        if ![&f.gate, i.delta, d_next]
            .into_iter()
            .all(|p| ready(stream, p, n))
            || !ready(stream, i.segments, rows)
            || !ready(stream, &f.status, rows)
            || !outputs.into_iter().all(|p| extent(stream, p, n))
            || !extent(stream, &o.status, rows)
        {
            return Err(Error::Invalid("CRA write VJP operand"));
        }
        let (gate, delta, dnext, status, segments) = (
            f.gate.ptr,
            i.delta.ptr,
            d_next.ptr,
            f.status.ptr,
            i.segments.ptr,
        );
        let (ds, dg, dd, out_status) = (o.state.ptr, o.logits.ptr, o.delta.ptr, o.status.ptr);
        let (r, d) = (rows as i32, width as i32);
        self.submit(
            self.write_vjp,
            stream,
            rows,
            &mut args![
                gate, delta, dnext, status, segments, r, d, ds, dg, dd, out_status
            ],
            &[
                &o.state.initialized,
                &o.logits.initialized,
                &o.delta.initialized,
                &o.status.initialized,
            ],
            "CRA write VJP",
        )
    }

    pub fn pool(
        &self,
        stream: &Stream,
        s: PoolShape,
        i: PoolInput<'_>,
        o: &mut PoolOutput,
    ) -> Result<()> {
        s.validate()?;
        let n = s.rows;
        let ns = n * s.slots;
        if !ready(stream, i.query, n * s.key)
            || !ready(stream, i.keys, ns * s.key)
            || !ready(stream, i.latest, ns * s.value)
            || !ready(stream, i.segments, n)
            || !ready(stream, i.slot_status, ns)
            || !extent(stream, &o.weights, ns)
            || !extent(stream, &o.pooled, n * s.value)
            || !extent(stream, &o.status, n)
        {
            return Err(Error::Invalid("CRA pool operand"));
        }
        let (q, k, l, seg, slot) = (
            i.query.ptr,
            i.keys.ptr,
            i.latest.ptr,
            i.segments.ptr,
            i.slot_status.ptr,
        );
        let (w, p, status) = (o.weights.ptr, o.pooled.ptr, o.status.ptr);
        let [rows, slots, dp, dv] = [n, s.slots, s.key, s.value].map(|x| x as i32);
        self.submit(
            self.pool,
            stream,
            n,
            &mut args![q, k, l, seg, slot, rows, slots, dp, dv, w, p, status],
            &[
                &o.weights.initialized,
                &o.pooled.initialized,
                &o.status.initialized,
            ],
            "CRA pool",
        )
    }

    /// Reuse the forward row status; the slot statuses have already been reduced.
    pub fn pool_vjp(
        &self,
        stream: &Stream,
        s: PoolShape,
        i: PoolInput<'_>,
        f: &PoolOutput,
        d_pooled: &Float,
        o: &mut PoolVjp,
    ) -> Result<()> {
        s.validate()?;
        let n = s.rows;
        let ns = n * s.slots;
        if ![
            (i.query, n * s.key),
            (i.keys, ns * s.key),
            (i.latest, ns * s.value),
            (&f.weights, ns),
            (&f.pooled, n * s.value),
            (d_pooled, n * s.value),
        ]
        .into_iter()
        .all(|(p, l)| ready(stream, p, l))
            || !ready(stream, i.segments, n)
            || !ready(stream, &f.status, n)
            || ![
                (&o.query, n * s.key),
                (&o.keys, ns * s.key),
                (&o.latest, ns * s.value),
            ]
            .into_iter()
            .all(|(p, l)| extent(stream, p, l))
            || !extent(stream, &o.status, n)
        {
            return Err(Error::Invalid("CRA pool VJP operand"));
        }
        let (q, k, l, w, p, dp, seg, status) = (
            i.query.ptr,
            i.keys.ptr,
            i.latest.ptr,
            f.weights.ptr,
            f.pooled.ptr,
            d_pooled.ptr,
            i.segments.ptr,
            f.status.ptr,
        );
        let (dq, dk, dl, out_status) = (o.query.ptr, o.keys.ptr, o.latest.ptr, o.status.ptr);
        let [rows, slots, kwidth, vwidth] = [n, s.slots, s.key, s.value].map(|x| x as i32);
        self.submit(
            self.pool_vjp,
            stream,
            n,
            &mut args![
                q, k, l, w, p, dp, seg, status, rows, slots, kwidth, vwidth, dq, dk, dl, out_status
            ],
            &[
                &o.query.initialized,
                &o.keys.initialized,
                &o.latest.initialized,
                &o.status.initialized,
            ],
            "CRA pool VJP",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_relation_width_is_independent() {
        let s = ReadShape {
            rows: 1024,
            context: 1024,
            key: 64,
            value: 64,
            relation: 32,
            cap: 16,
        };
        assert!(s.validate().is_ok());
        assert_eq!(s.feature(), 160);
        assert!(ReadShape { rows: 1023, ..s }.validate().is_err());
        assert!(ReadShape { relation: 129, ..s }.validate().is_err());
        assert!(write_extent(1, 129).is_err());
    }
}
