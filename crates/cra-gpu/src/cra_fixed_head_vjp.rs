use super::{
    CStr, CraSlots, Device, Error, FixedHeadShape, FixedHeadTape, FixedHeadWeights, Float,
    Function, Gemm, Int, Matrix, Module, PoolInput, ProjectedWriteInput, ProjectedWriteScratch,
    ProjectedWriteWeights, Rc, ReadInput, Result, Round, Stream, WriteOutput, queue, ready,
};
use crate::{
    check,
    cuda::{DeviceBuffer, Element, WriteInput},
};

const NAMES: [&str; 17] = [
    "query",
    "key",
    "value",
    "state_query",
    "init",
    "slot_ids",
    "left",
    "right",
    "pair_query",
    "pair_value",
    "pair_gate",
    "pair_bias",
    "write_gate",
    "write_bias",
    "delta",
    "pool_input",
    "pool_state",
];
const QUERY: usize = 0;
const KEY: usize = 1;
const VALUE: usize = 2;
const STATE_QUERY: usize = 3;
const INIT: usize = 4;
const IDS: usize = 5;
const LEFT: usize = 6;
const RIGHT: usize = 7;
const REL: usize = 8;
const PAIR: usize = 9;
const PAIR_GATE: usize = 10;
const PAIR_BIAS: usize = 11;
const WRITE_GATE: usize = 12;
const WRITE_BIAS: usize = 13;
const DELTA: usize = 14;
const POOL_QUERY: usize = 15;
const POOL_STATE: usize = 16;

/// Caller-owned adjoints and reusable workspace. Results are published only
/// after checking every operator status and all exposed gradients on-device.
pub struct FixedHeadGradients {
    shape: FixedHeadShape,
    valid: bool,
    activation: Float,
    parameters: [Float; 17],
    flag: Int,
    masked_activation: Float,
    pool: super::super::PoolVjp,
    read: super::super::ReadGradients,
    write: super::super::WriteVjp,
    write_replay: ProjectedWriteScratch,
    replay_output: WriteOutput,
    state: Float,
    pool_key: Float,
    mixed: Float,
    features: Float,
    joined: Float,
    base: Float,
    key: Float,
    value: Float,
    left: Float,
    right: Float,
    init: Float,
    seed: Float,
}

impl FixedHeadGradients {
    pub fn allocate(device: &Device, s: FixedHeadShape) -> Result<Self> {
        s.validate()?;
        let (d, k, h, j, n) = (s.token, s.head, s.state, s.relation, s.rows);
        let row = |width| device.allocate(n * width);
        let extents = [
            k * d,
            k * d,
            k * d,
            k * h,
            h * d,
            s.slots * h,
            j * k,
            j * k,
            j * (d + h),
            k * (2 * k + j),
            d + h,
            1,
            h * (d + h + k),
            h,
            h * k,
            h * d,
            h * h,
        ];
        let parameters = extents
            .into_iter()
            .map(|n| device.allocate(n))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            shape: s,
            valid: false,
            activation: row(d)?,
            parameters: parameters
                .try_into()
                .map_err(|_| Error::Invalid("fixed CRA parameter inventory"))?,
            flag: device.allocate(1)?,
            masked_activation: row(d)?,
            pool: super::super::PoolVjp::allocate(device, s.pool())?,
            read: super::super::ReadGradients::allocate(device, s.read())?,
            write: super::super::WriteVjp::allocate(device, n, h)?,
            write_replay: ProjectedWriteScratch::allocate(device, s.write())?,
            replay_output: WriteOutput::allocate(device, n, h)?,
            state: row(h)?,
            pool_key: row(h)?,
            mixed: row(k)?,
            features: row(d + h + k)?,
            joined: row(d + h)?,
            base: row(k)?,
            key: row(k)?,
            value: row(k)?,
            left: row(j)?,
            right: row(j)?,
            init: row(h)?,
            seed: row(h)?,
        })
    }

    pub fn activation(&self) -> Option<&Float> {
        self.valid.then_some(&self.activation)
    }

    /// Names match the scalar reference's per-head parameters, without `h0.`.
    pub fn parameters(&self) -> Option<[(&'static str, &Float); 17]> {
        self.valid
            .then(|| std::array::from_fn(|i| (NAMES[i], &self.parameters[i])))
    }
}

pub struct FixedHeadVjp {
    module: Module,
    tile: Function,
    inverse_rope: Function,
    seed: Function,
    sum_rows: Function,
    check: Function,
}

impl FixedHeadVjp {
    /// # Safety
    /// PTX must be the strict-FP32 build of `cra_head_vjp.cu` with its audited ABI.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        Ok(Self {
            tile: module.function(c"cra_vjp_tile_fp32")?,
            inverse_rope: module.function(c"cra_vjp_inverse_rope_fp32")?,
            seed: module.function(c"cra_vjp_seed_fp32")?,
            sum_rows: module.function(c"cra_vjp_sum_rows_fp32")?,
            check: module.function(c"cra_vjp_check_fp32")?,
            module,
        })
    }

    /// Transpose the saved recurrent graph. Activation, segments and weights
    /// must be the unchanged operands of this tape's forward invocation.
    /// Ordered pair IDs are held fixed. Only one aggregate status word per
    /// verification phase crosses the host boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        stream: &Stream,
        gemm: &mut Gemm,
        slots: &CraSlots,
        read: &super::super::CraReadVjp,
        activation: &Float,
        segments: &Int,
        w: FixedHeadWeights<'_>,
        t: &FixedHeadTape,
        d_pooled: &Float,
        g: &mut FixedHeadGradients,
    ) -> Result<()> {
        g.valid = false;
        let s = t.shape;
        let (n, d, k, h, j) = (s.rows, s.token, s.head, s.state, s.relation);
        if g.shape != s
            || !t.submitted
            || !Rc::ptr_eq(&self.module.ctx, &stream.0.ctx)
            || !stream.owns(&t.key)
            || !stream.owns(&g.flag)
            || !gemm.is_bound_to(stream)
            || !ready(stream, activation, n * d)
            || !ready(stream, segments, n)
            || !ready(stream, d_pooled, n * k)
            || !w.ready(stream, s)
        {
            return Err(Error::Invalid("fixed CRA head VJP operand"));
        }
        zero(stream, &mut g.flag)?;
        self.check_status(stream, &t.output.status, &g.flag)?;
        for r in &t.rounds {
            for status in [&r.pairs.status, &r.read.status, &r.write.status] {
                self.check_status(stream, status, &g.flag)?;
            }
        }
        assert_clear(&g.flag, "fixed CRA forward row failed")?;
        for b in g.parameters.iter_mut().chain([
            &mut g.activation,
            &mut g.base,
            &mut g.key,
            &mut g.value,
            &mut g.left,
            &mut g.right,
            &mut g.init,
        ]) {
            zero(stream, b)?;
        }
        let ops = RowOps {
            kernels: self,
            stream,
            segments,
            shape: s,
        };
        ops.copy(activation, d, &mut g.masked_activation)?;
        slots.pool_vjp(
            stream,
            s.pool(),
            PoolInput {
                query: &t.pool_query,
                keys: &t.keys,
                latest: &t.reads,
                segments,
                slot_status: &t.statuses,
            },
            &t.output,
            d_pooled,
            &mut g.pool,
        )?;
        self.check_status(stream, &g.pool.status, &g.flag)?;
        linear_vjp(
            gemm,
            n,
            (&g.masked_activation, d),
            (&g.pool.query, h),
            w.pool_query,
            (&mut g.activation, 1.0),
            &mut g.parameters[POOL_QUERY],
        )?;

        for slot in 0..s.slots {
            let last = &t.rounds[(s.rounds - 1) * s.slots + slot];
            ops.tile(
                (&g.pool.keys, s.slots * h, slot * h),
                (&mut g.pool_key, h, 0),
                h,
                false,
            )?;
            linear_vjp(
                gemm,
                n,
                (&last.write.next, h),
                (&g.pool_key, h),
                w.pool_state,
                (&mut g.state, 0.0),
                &mut g.parameters[POOL_STATE],
            )?;
            for round in (0..s.rounds).rev() {
                let index = round * s.slots + slot;
                let r = &t.rounds[index];
                let previous = if round == 0 {
                    &t.initial[slot]
                } else {
                    &t.rounds[index - s.slots].write.next
                };
                self.round_vjp(
                    &ops,
                    gemm,
                    slots,
                    read,
                    previous,
                    w,
                    t,
                    r,
                    (round == s.rounds - 1).then_some(slot),
                    g,
                )?;
            }
            ops.seed(&t.initial[slot], &g.state, &mut g.seed)?;
            ops.sum(&g.seed, h, &mut g.parameters[IDS], slot * h, false)?;
            ops.add(&g.seed, h, &mut g.init)?;
        }
        linear_vjp(
            gemm,
            n,
            (&t.key, k),
            (&g.left, j),
            w.left,
            (&mut g.key, 1.0),
            &mut g.parameters[LEFT],
        )?;
        linear_vjp(
            gemm,
            n,
            (&t.key, k),
            (&g.right, j),
            w.right,
            (&mut g.key, 1.0),
            &mut g.parameters[RIGHT],
        )?;
        ops.inverse_rope(&mut g.key)?;
        for (dy, width, weight, i) in [
            (&g.base, k, w.query, QUERY),
            (&g.key, k, w.key, KEY),
            (&g.value, k, w.value, VALUE),
            (&g.init, h, w.init, INIT),
        ] {
            linear_vjp(
                gemm,
                n,
                (&g.masked_activation, d),
                (dy, width),
                weight,
                (&mut g.activation, 1.0),
                &mut g.parameters[i],
            )?;
        }
        for b in g.parameters.iter().chain([&g.activation]) {
            self.check_buffer(stream, b.ptr, 0, b.len(), &g.flag)?;
        }
        assert_clear(&g.flag, "fixed CRA reverse status or nonfinite gradient")?;
        g.valid = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn round_vjp(
        &self,
        ops: &RowOps<'_>,
        gemm: &mut Gemm,
        slots: &CraSlots,
        read: &super::super::CraReadVjp,
        previous: &Float,
        w: FixedHeadWeights<'_>,
        t: &FixedHeadTape,
        r: &Round,
        terminal_slot: Option<usize>,
        g: &mut FixedHeadGradients,
    ) -> Result<()> {
        let s = ops.shape;
        let (n, d, k, h, j) = (s.rows, s.token, s.head, s.state, s.relation);
        let stream = ops.stream;
        let segments = ops.segments;
        let features = d + h + k;
        // Recompute the bounded write projections from saved operands. The
        // sigmoid cotangent uses the original forward gate and row status.
        slots.write_projected(
            stream,
            gemm,
            s.write(),
            ProjectedWriteInput {
                token: &g.masked_activation,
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
            &mut g.write_replay,
            &mut g.replay_output,
        )?;
        slots.write_vjp(
            stream,
            (n, h),
            WriteInput {
                state: previous,
                logits: &g.write_replay.logits,
                delta: &g.write_replay.delta,
                segments,
                status: &r.read.status,
            },
            &r.write,
            &g.state,
            &mut g.write,
        )?;
        self.check_status(stream, &g.replay_output.status, &g.flag)?;
        self.check_status(stream, &g.write.status, &g.flag)?;
        ops.sum(&g.write.logits, h, &mut g.parameters[WRITE_BIAS], 0, true)?;
        linear_vjp(
            gemm,
            n,
            (&g.write_replay.features, features),
            (&g.write.logits, h),
            w.write_gate,
            (&mut g.features, 0.0),
            &mut g.parameters[WRITE_GATE],
        )?;
        ops.copy(&g.write.state, h, &mut g.state)?;
        ops.tile(
            (&g.features, features, 0),
            (&mut g.activation, d, 0),
            d,
            true,
        )?;
        ops.tile((&g.features, features, d), (&mut g.state, h, 0), h, true)?;
        ops.tile(
            (&g.features, features, d + h),
            (&mut g.mixed, k, 0),
            k,
            false,
        )?;
        linear_vjp(
            gemm,
            n,
            (&g.write_replay.read, k),
            (&g.write.delta, h),
            w.write_delta,
            (&mut g.mixed, 1.0),
            &mut g.parameters[DELTA],
        )?;
        if let Some(slot) = terminal_slot {
            ops.tile(
                (&g.pool.latest, s.slots * k, slot * k),
                (&mut g.mixed, k, 0),
                k,
                true,
            )?;
        }
        read.backward(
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
            &r.read,
            &g.mixed,
            &mut g.read,
        )?;
        self.check_status(stream, &g.read.query_status, &g.flag)?;
        self.check_status(stream, &g.read.endpoint_status, &g.flag)?;
        for (source, width, target) in [
            (&g.read.k, k, &mut g.key),
            (&g.read.v, k, &mut g.value),
            (&g.read.left, j, &mut g.left),
            (&g.read.right, j, &mut g.right),
        ] {
            ops.add(source, width, target)?;
        }
        let pair_width = 2 * k + j;
        self.tile_rows(
            stream,
            None,
            k,
            (&g.read.pair_weight, pair_width, 0),
            (&mut g.parameters[PAIR], pair_width, 0),
            pair_width,
            true,
        )?;
        ops.sum(
            &g.read.gate_logits,
            1,
            &mut g.parameters[PAIR_BIAS],
            0,
            true,
        )?;
        linear_vjp(
            gemm,
            n,
            (&r.joined, d + h),
            (&g.read.relation_q, j),
            w.relation_query,
            (&mut g.joined, 0.0),
            &mut g.parameters[REL],
        )?;
        linear_vjp(
            gemm,
            n,
            (&r.joined, d + h),
            (&g.read.gate_logits, 1),
            w.pair_gate,
            (&mut g.joined, 1.0),
            &mut g.parameters[PAIR_GATE],
        )?;
        ops.tile((&g.joined, d + h, 0), (&mut g.activation, d, 0), d, true)?;
        ops.tile((&g.joined, d + h, d), (&mut g.state, h, 0), h, true)?;
        ops.inverse_rope(&mut g.read.q)?;
        ops.add(&g.read.q, k, &mut g.base)?;
        linear_vjp(
            gemm,
            n,
            (previous, h),
            (&g.read.q, k),
            w.state_query,
            (&mut g.state, 1.0),
            &mut g.parameters[STATE_QUERY],
        )
    }
}

impl FixedHeadVjp {
    #[allow(clippy::too_many_arguments)]
    fn tile_rows(
        &self,
        stream: &Stream,
        segments: Option<&Int>,
        n: usize,
        (src, src_stride, src_offset): (&Float, usize, usize),
        (dst, dst_stride, dst_offset): (&mut Float, usize, usize),
        width: usize,
        add: bool,
    ) -> Result<()> {
        if !ready(stream, src, n * src_stride)
            || !stream.owns(dst)
            || dst.len() != n * dst_stride
            || src_offset + width > src_stride
            || dst_offset + width > dst_stride
            || (add && !dst.initialized.get())
        {
            return Err(Error::Invalid("fixed CRA reverse tile"));
        }
        let (src, out, seg) = (src.ptr, dst.ptr, segments.map_or(0, |s| s.ptr));
        let [rows, width, src_stride, src_offset, dst_stride, dst_offset] =
            [n, width, src_stride, src_offset, dst_stride, dst_offset].map(|x| x as i32);
        let mode = i32::from(add);
        queue(
            &self.module,
            self.tile,
            stream,
            n,
            &mut args![
                src, out, seg, rows, width, src_stride, src_offset, dst_stride, dst_offset, mode
            ],
            "CRA reverse tile",
        )?;
        dst.initialized.set(true);
        Ok(())
    }

    fn check_status(&self, stream: &Stream, status: &Int, flag: &Int) -> Result<()> {
        self.check_buffer(stream, 0, status.ptr, status.len(), flag)
    }

    fn check_buffer(
        &self,
        stream: &Stream,
        values: u64,
        status: u64,
        n: usize,
        flag: &Int,
    ) -> Result<()> {
        let count = i32::try_from(n).map_err(|_| Error::Overflow)?;
        let failed = flag.ptr;
        queue(
            &self.module,
            self.check,
            stream,
            n.div_ceil(128).clamp(1, 256),
            &mut args![values, status, count, failed],
            "CRA check reverse status",
        )
    }
}

struct RowOps<'a> {
    kernels: &'a FixedHeadVjp,
    stream: &'a Stream,
    segments: &'a Int,
    shape: FixedHeadShape,
}

impl RowOps<'_> {
    fn tile(
        &self,
        input: (&Float, usize, usize),
        output: (&mut Float, usize, usize),
        width: usize,
        add: bool,
    ) -> Result<()> {
        self.kernels.tile_rows(
            self.stream,
            Some(self.segments),
            self.shape.rows,
            input,
            output,
            width,
            add,
        )
    }

    fn copy(&self, input: &Float, width: usize, output: &mut Float) -> Result<()> {
        self.tile((input, width, 0), (output, width, 0), width, false)
    }

    fn add(&self, input: &Float, width: usize, output: &mut Float) -> Result<()> {
        self.tile((input, width, 0), (output, width, 0), width, true)
    }

    fn inverse_rope(&self, values: &mut Float) -> Result<()> {
        let s = self.shape;
        let (values, seg) = (values.ptr, self.segments.ptr);
        let [rows, context, width] = [s.rows, s.context, s.head].map(|x| x as i32);
        queue(
            &self.kernels.module,
            self.kernels.inverse_rope,
            self.stream,
            s.rows,
            &mut args![values, seg, rows, context, width],
            "CRA transpose RoPE",
        )
    }

    fn seed(&self, state: &Float, gradient: &Float, output: &mut Float) -> Result<()> {
        let (state, grad, seg, out) = (state.ptr, gradient.ptr, self.segments.ptr, output.ptr);
        let [rows, width] = [self.shape.rows, self.shape.state].map(|x| x as i32);
        queue(
            &self.kernels.module,
            self.kernels.seed,
            self.stream,
            self.shape.rows,
            &mut args![state, grad, seg, rows, width, out],
            "CRA transpose seed",
        )?;
        output.initialized.set(true);
        Ok(())
    }

    fn sum(
        &self,
        input: &Float,
        width: usize,
        output: &mut Float,
        offset: usize,
        add: bool,
    ) -> Result<()> {
        let (values, out) = (input.ptr, output.ptr);
        let [rows, width, offset] = [self.shape.rows, width, offset].map(|x| x as i32);
        let mode = i32::from(add);
        queue(
            &self.kernels.module,
            self.kernels.sum_rows,
            self.stream,
            1,
            &mut args![values, rows, width, out, offset, mode],
            "CRA accumulate bias or slot ID",
        )
    }
}

fn linear_vjp(
    gemm: &mut Gemm,
    rows: usize,
    (x, input): (&Float, usize),
    (dy, output): (&Float, usize),
    w: &Float,
    (dx, beta): (&mut Float, f32),
    dw: &mut Float,
) -> Result<()> {
    let m = |rows, cols, transpose| Matrix {
        rows,
        cols,
        batch: 1,
        transpose,
    };
    gemm.multiply(
        (dy, m(rows, output, true)),
        (x, m(rows, input, false)),
        (dw, m(output, input, false)),
        1.0,
        1.0,
    )?;
    gemm.multiply(
        (dy, m(rows, output, false)),
        (w, m(output, input, false)),
        (dx, m(rows, input, false)),
        1.0,
        beta,
    )
}

fn zero<T: Element>(stream: &Stream, b: &mut DeviceBuffer<T>) -> Result<()> {
    debug_assert_eq!(std::mem::size_of::<T>(), 4);
    b.initialized.set(false);
    stream.0.ctx.with_pending(|api| {
        check("cuMemsetD32Async", unsafe {
            (api.memset_d32)(b.ptr, 0, b.len(), stream.0.handle.as_ptr())
        })
    })?;
    b.initialized.set(true);
    Ok(())
}

fn assert_clear(flag: &Int, error: &'static str) -> Result<()> {
    let mut value = [0_i32];
    flag.download(&mut value)?;
    if value[0] == 0 {
        Ok(())
    } else {
        Err(Error::Invalid(error))
    }
}
