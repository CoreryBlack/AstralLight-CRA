//! Standalone diagnostic for one contiguous, valid sample, head and slot.
//! Does not accept expected outputs or a preselected ledger as inputs.
use super::{Device, DeviceBuffer, Element, Error, Gemm, Matrix, Module, Result, queue};
use crate::{PairKernel, PairOutput, PairShape};
use std::ffi::CStr;

pub struct Operands<'a> {
    pub rows: usize,
    pub query: &'a [f32],
    pub left: &'a [f32],
    pub right: &'a [f32],
    pub weight: &'a [f32],
    pub cotangent: &'a [f32],
}

impl Operands<'_> {
    fn validate(&self) -> Result<()> {
        let n = self.rows;
        if !(1..=64).contains(&n) {
            return Err(Error::Invalid("v02 probe row budget"));
        }
        for (v, size) in [
            (self.query, n * 32),
            (self.left, n * 96),
            (self.right, n * 96),
            (self.weight, 64 * 160),
            (self.cotangent, n * 64),
        ] {
            if v.len() != size || !v.iter().all(|x| x.is_finite()) {
                return Err(Error::Invalid("v02 probe operand"));
            }
        }
        Ok(())
    }
}

pub struct Readback {
    pub pairs: Vec<i32>,
    pub probabilities: Vec<f32>,
    pub output: Vec<f32>,
    pub d_query: Vec<f32>,
    pub d_left: Vec<f32>,
    pub d_right: Vec<f32>,
    pub d_weight: Vec<f32>,
}

fn download<T: Element + Default>(x: &DeviceBuffer<T>) -> Result<Vec<T>> {
    let mut v = vec![T::default(); x.len()];
    x.download(&mut v)?;
    Ok(v)
}

/// Execute an independent native proposal, the beta=.25 read and its local VJP.
/// # Safety
/// Both images must be built from the checked `pair_proposal.cu` and
/// `shortlist_v02_probe.cu` respectively, with their original ABIs.
pub unsafe fn evaluate(
    device: &Device,
    pair_ptx: &CStr,
    read_ptx: &CStr,
    x: &Operands<'_>,
) -> Result<Readback> {
    x.validate()?;
    if device.compute_capability() != (8, 0) {
        return Err(Error::Invalid("requires SM80"));
    }
    let n = x.rows;
    let mut stream = device.stream()?;
    let mut gemm = Gemm::new(&stream)?;
    let selector = unsafe { PairKernel::load(device, pair_ptx) }?;
    let module = unsafe { Module::load(device, read_ptx) }?;
    let role = |v: &[f32]| -> Result<_> {
        device.upload(
            &v.chunks_exact(96)
                .flat_map(|x| x[..32].iter().copied())
                .collect::<Vec<_>>(),
        )
    };
    let query = device.upload(x.query)?;
    let lrole = role(x.left)?;
    let rrole = role(x.right)?;
    let segment = device.upload(&vec![0i32; n])?;
    let shape = PairShape {
        batch: 1,
        context: n,
        width: 32,
        shortlist: 8,
        pair_cap: 16,
    };
    let mut selected = PairOutput::allocate(device, shape)?;
    selector.launch(
        &mut stream,
        shape,
        &query,
        &lrole,
        &rrole,
        &segment,
        &mut selected,
    )?;
    stream.synchronize()?;
    let pairs = download(&selected.pairs)?;
    let counts = download(&selected.pair_counts)?;
    if download(&selected.status)?.iter().any(|&s| s != 0) {
        return Err(Error::Invalid("nonzero native proposal status"));
    }
    for (row, (&count, ids)) in counts.iter().zip(pairs.chunks_exact(32)).enumerate() {
        if !(0..=16).contains(&count) {
            return Err(Error::Invalid("proposal count"));
        }
        for (i, p) in ids.chunks_exact(2).enumerate() {
            let invalid = if i < count as usize {
                p[0] == p[1] || p.iter().any(|&k| k < 0 || k as usize > row)
            } else {
                p != [-1, -1]
            };
            if invalid {
                return Err(Error::Invalid("proposal endpoint"));
            }
        }
    }
    let l = device.upload(x.left)?;
    let r = device.upload(x.right)?;
    let w = device.upload(x.weight)?;
    let u = device.upload(x.cotangent)?;
    let prob = device.allocate::<f32>(n * 16)?;
    let pooled = device.allocate::<f32>(n * 160)?;
    let mut out = device.allocate(n * 64)?;
    let mut cot = device.allocate::<f32>(n * 160)?;
    let mut dw = device.allocate(64 * 160)?;
    let (q, lp, rp, ids, cs, pp, po) = (
        query.ptr,
        l.ptr,
        r.ptr,
        selected.pairs.ptr,
        selected.pair_counts.ptr,
        prob.ptr,
        pooled.ptr,
    );
    queue(
        &module,
        module.function(c"v02_read")?,
        &stream,
        n,
        &mut args![q, lp, rp, ids, cs, pp, po],
        "v02 read",
    )?;
    pooled.initialized.set(true);
    prob.initialized.set(true);
    let mat = |rows, cols, transpose| Matrix {
        rows,
        cols,
        transpose,
        batch: 1,
    };
    gemm.multiply(
        (&pooled, mat(n, 160, false)),
        (&w, mat(64, 160, true)),
        (&mut out, mat(n, 64, false)),
        1.,
        0.,
    )?;
    gemm.multiply(
        (&u, mat(n, 64, false)),
        (&w, mat(64, 160, false)),
        (&mut cot, mat(n, 160, false)),
        1.,
        0.,
    )?;
    gemm.multiply(
        (&u, mat(n, 64, true)),
        (&pooled, mat(n, 160, false)),
        (&mut dw, mat(64, 160, false)),
        1.,
        0.,
    )?;
    let dz = device.allocate::<f32>(n * 16)?;
    let dq = device.allocate::<f32>(n * 32)?;
    let dl = device.allocate::<f32>(n * 96)?;
    let dr = device.allocate::<f32>(n * 96)?;
    let (z, c, dquery, dleft, dright, rows) = (dz.ptr, cot.ptr, dq.ptr, dl.ptr, dr.ptr, n as i32);
    queue(
        &module,
        module.function(c"v02_query_vjp")?,
        &stream,
        n,
        &mut args![lp, rp, ids, cs, pp, c, z, dquery],
        "v02 query VJP",
    )?;
    queue(
        &module,
        module.function(c"v02_end_vjp")?,
        &stream,
        n,
        &mut args![q, lp, rp, ids, cs, pp, c, z, dleft, dright, rows],
        "v02 endpoint VJP",
    )?;
    stream.synchronize()?;
    for v in [&dq, &dl, &dr] {
        v.initialized.set(true);
    }
    Ok(Readback {
        pairs,
        probabilities: download(&prob)?,
        output: download(&out)?,
        d_query: download(&dq)?,
        d_left: download(&dl)?,
        d_right: download(&dr)?,
        d_weight: download(&dw)?,
    })
}
