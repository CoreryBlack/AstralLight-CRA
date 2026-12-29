use super::{
    Device, Error, Float, Function, Gemm, Int, Matrix, Module, ReadInput, ReadOutput, ReadShape,
    Result, Stream, extent, queue, ready,
};
use std::ffi::CStr;
use std::rc::Rc;

pub struct ReadGradients {
    pub q: Float,
    pub k: Float,
    pub v: Float,
    pub relation_q: Float,
    pub left: Float,
    pub right: Float,
    /// Cotangent for the biased gate logit. Bias reduction belongs to the caller.
    pub gate_logits: Float,
    pub pair_weight: Float,
    pub query_status: Int,
    pub endpoint_status: Int,
    d_position_score: Float,
    d_relation_score: Float,
    d_pair_value: Float,
    d_position_value: Float,
    d_features: Float,
}

impl ReadGradients {
    pub fn allocate(device: &Device, s: ReadShape) -> Result<Self> {
        s.validate()?;
        let n = s.rows;
        let np = n * s.cap;
        let f = s.feature();
        Ok(Self {
            q: device.allocate(n * s.key)?,
            k: device.allocate(n * s.key)?,
            v: device.allocate(n * s.value)?,
            relation_q: device.allocate(n * s.relation)?,
            left: device.allocate(n * s.relation)?,
            right: device.allocate(n * s.relation)?,
            gate_logits: device.allocate(n)?,
            pair_weight: device.allocate(s.value * f)?,
            query_status: device.allocate(n)?,
            endpoint_status: device.allocate(n)?,
            d_position_score: device.allocate(n * s.context)?,
            d_relation_score: device.allocate(np)?,
            d_pair_value: device.allocate(np * s.value)?,
            d_position_value: device.allocate(n * s.value)?,
            d_features: device.allocate(np * f)?,
        })
    }
}

/// Analytic VJP at the projected head/slot boundary. Shared endpoint gradients
/// are gathered in deterministic order, not accumulated atomically.
pub struct CraReadVjp {
    module: Module,
    query: Function,
    endpoints: Function,
}
impl CraReadVjp {
    /// # Safety
    /// The supplied PTX must be trusted output from `cra_read_vjp.cu` using
    /// the audited strict FP32 ABI, preserving signatures and memory bounds.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        Ok(Self {
            query: module.function(c"cra_read_vjp_query_fp32")?,
            endpoints: module.function(c"cra_read_vjp_endpoints_fp32")?,
            module,
        })
    }

    /// The caller must supply the unchanged inputs and ledger that produced
    /// `saved`; no gradient flows through ranking or pair IDs. Results are
    /// unpublished until both status arrays and aggregate gradient finiteness
    /// have been checked, including the GEMM-produced weight cotangent.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        stream: &Stream,
        gemm: &mut Gemm,
        s: ReadShape,
        i: ReadInput<'_>,
        saved: &ReadOutput,
        d_mixed: &Float,
        g: &mut ReadGradients,
    ) -> Result<()> {
        s.validate()?;
        let n = s.rows;
        let np = n * s.cap;
        let f = s.feature();
        let inputs = [
            (i.q, n * s.key),
            (i.k, n * s.key),
            (i.v, n * s.value),
            (i.relation_q, n * s.relation),
            (i.left, n * s.relation),
            (i.right, n * s.relation),
            (i.pair_weight, f * s.value),
            (&saved.features, np * f),
            (&saved.values, np * s.value),
            (&saved.position_weights, n * s.context),
            (&saved.relation_weights, np),
            (&saved.gate, n),
            (d_mixed, n * s.value),
        ];
        let int = [
            (i.segments, n),
            (&i.pairs.pairs, np * 2),
            (&i.pairs.pair_counts, n),
            (&saved.pack_status, n),
            (&saved.status, n),
        ];
        let floats = [
            (&g.q, n * s.key),
            (&g.k, n * s.key),
            (&g.v, n * s.value),
            (&g.relation_q, n * s.relation),
            (&g.left, n * s.relation),
            (&g.right, n * s.relation),
            (&g.gate_logits, n),
            (&g.pair_weight, s.value * f),
            (&g.d_position_score, n * s.context),
            (&g.d_relation_score, np),
            (&g.d_pair_value, np * s.value),
            (&g.d_position_value, n * s.value),
            (&g.d_features, np * f),
        ];
        if !Rc::ptr_eq(&self.module.ctx, &stream.0.ctx)
            || !gemm.is_bound_to(stream)
            || !inputs.into_iter().all(|(b, l)| ready(stream, b, l))
            || !int.into_iter().all(|(b, l)| ready(stream, b, l))
            || !floats.into_iter().all(|(b, l)| extent(stream, b, l))
            || !extent(stream, &g.query_status, n)
            || !extent(stream, &g.endpoint_status, n)
        {
            return Err(Error::Invalid("CRA read VJP operand"));
        }
        for (b, _) in floats {
            b.initialized.set(false);
        }
        g.query_status.initialized.set(false);
        g.endpoint_status.initialized.set(false);
        let (q, k, v, rq, left, right) = (
            i.q.ptr,
            i.k.ptr,
            i.v.ptr,
            i.relation_q.ptr,
            i.left.ptr,
            i.right.ptr,
        );
        let (seg, pairs, counts) = (i.segments.ptr, i.pairs.pairs.ptr, i.pairs.pair_counts.ptr);
        let (pack_status, read_status, features, values) = (
            saved.pack_status.ptr,
            saved.status.ptr,
            saved.features.ptr,
            saved.values.ptr,
        );
        let (pos, rel, gate, dm) = (
            saved.position_weights.ptr,
            saved.relation_weights.ptr,
            saved.gate.ptr,
            d_mixed.ptr,
        );
        let [rows, ctx, dk, dv, j, cap] =
            [n, s.context, s.key, s.value, s.relation, s.cap].map(|x| x as i32);
        let (dq, drq, dg, dp, dr, dpv, dx, qs) = (
            g.q.ptr,
            g.relation_q.ptr,
            g.gate_logits.ptr,
            g.d_position_score.ptr,
            g.d_relation_score.ptr,
            g.d_pair_value.ptr,
            g.d_position_value.ptr,
            g.query_status.ptr,
        );
        queue(
            &self.module,
            self.query,
            stream,
            n,
            &mut args![
                q,
                k,
                v,
                rq,
                seg,
                pairs,
                counts,
                pack_status,
                read_status,
                features,
                values,
                pos,
                rel,
                gate,
                dm,
                rows,
                ctx,
                dk,
                dv,
                j,
                cap,
                dq,
                drq,
                dg,
                dp,
                dr,
                dpv,
                dx,
                qs
            ],
            "CRA query VJP",
        )?;
        g.d_pair_value.initialized.set(true);
        let mat = |rows, cols, transpose| Matrix {
            rows,
            cols,
            batch: 1,
            transpose,
        };
        let update = (|| {
            gemm.multiply(
                (&g.d_pair_value, mat(np, s.value, true)),
                (&saved.features, mat(np, f, false)),
                (&mut g.pair_weight, mat(s.value, f, false)),
                1.0,
                0.0,
            )?;
            gemm.multiply(
                (&g.d_pair_value, mat(np, s.value, false)),
                (i.pair_weight, mat(s.value, f, false)),
                (&mut g.d_features, mat(np, f, false)),
                1.0,
                0.0,
            )?;
            let (df, ok, ov, ol, orr, es) = (
                g.d_features.ptr,
                g.k.ptr,
                g.v.ptr,
                g.left.ptr,
                g.right.ptr,
                g.endpoint_status.ptr,
            );
            queue(
                &self.module,
                self.endpoints,
                stream,
                n,
                &mut args![
                    q, rq, left, right, seg, pairs, counts, pos, dp, dr, dx, df, qs, rows, ctx, dk,
                    dv, j, cap, ok, ov, ol, orr, es
                ],
                "CRA endpoint VJP",
            )
        })();
        if let Err(err) = update {
            g.pair_weight.initialized.set(false);
            return Err(err);
        }
        for b in [
            &g.q,
            &g.k,
            &g.v,
            &g.relation_q,
            &g.left,
            &g.right,
            &g.gate_logits,
        ] {
            b.initialized.set(true);
        }
        g.query_status.initialized.set(true);
        g.endpoint_status.initialized.set(true);
        Ok(())
    }
}
