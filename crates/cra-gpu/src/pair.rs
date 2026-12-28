use std::ffi::CStr;
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use crate::ffi::Handle;
use crate::{Error, Result, check};

use super::{Device, DeviceBuffer, Module, Stream};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairShape {
    pub batch: usize,
    pub context: usize,
    pub width: usize,
    pub shortlist: usize,
    pub pair_cap: usize,
}

impl PairShape {
    fn counts(self) -> Result<[usize; 4]> {
        if self.batch == 0
            || !(1..=1024).contains(&self.context)
            || !(1..=128).contains(&self.width)
            || !(1..=32).contains(&self.shortlist)
            || !(1..=128).contains(&self.pair_cap)
        {
            return Err(Error::Invalid("pair proposal shape"));
        }
        let rows = self
            .batch
            .checked_mul(self.context)
            .ok_or(Error::Overflow)?;
        i32::try_from(rows).map_err(|_| Error::Overflow)?;
        let count = |n: usize| rows.checked_mul(n).ok_or(Error::Overflow);
        Ok([
            rows,
            count(self.width)?,
            count(self.shortlist)?,
            count(2 * self.pair_cap)?,
        ])
    }
}

pub struct PairOutput {
    pub left_indices: DeviceBuffer<i32>,
    pub right_indices: DeviceBuffer<i32>,
    pub pairs: DeviceBuffer<i32>,
    pub pair_counts: DeviceBuffer<i32>,
    /// One status per query; callers must check it before using any pairs.
    pub status: DeviceBuffer<i32>,
}

impl PairOutput {
    pub fn allocate(device: &Device, shape: PairShape) -> Result<Self> {
        let [rows, _, shortlist, pairs] = shape.counts()?;
        Ok(Self {
            left_indices: device.allocate(shortlist)?,
            right_indices: device.allocate(shortlist)?,
            pairs: device.allocate(pairs)?,
            pair_counts: device.allocate(rows)?,
            status: device.allocate(rows)?,
        })
    }
}

pub struct PairKernel {
    module: Module,
    function: NonNull<std::ffi::c_void>,
}

impl PairKernel {
    /// # Safety
    /// The image must be trusted PTX with `cra_pair_proposal_fp32` from this
    /// crate's kernel source, preserving its signature and memory bounds.
    pub unsafe fn load(device: &Device, ptx: &CStr) -> Result<Self> {
        let module = unsafe { Module::load(device, ptx) }?;
        let function = module.function(c"cra_pair_proposal_fp32")?;
        Ok(Self { module, function })
    }

    // Each buffer represents a distinct kernel operand, including the two role tables.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        stream: &mut Stream,
        shape: PairShape,
        query: &DeviceBuffer<f32>,
        left: &DeviceBuffer<f32>,
        right: &DeviceBuffer<f32>,
        segments: &DeviceBuffer<i32>,
        out: &mut PairOutput,
    ) -> Result<()> {
        let [rows, features, shortlist, pairs] = shape.counts()?;
        let outputs = [
            (&out.left_indices, shortlist),
            (&out.right_indices, shortlist),
            (&out.pairs, pairs),
            (&out.pair_counts, rows),
            (&out.status, rows),
        ];
        if !Rc::ptr_eq(&self.module.ctx, &stream.0.ctx)
            || ![query, left, right]
                .iter()
                .all(|p| stream.owns(p) && p.len == features && p.initialized.get())
            || !stream.owns(segments)
            || segments.len != rows
            || !segments.initialized.get()
            || !outputs.iter().all(|(p, n)| stream.owns(p) && p.len == *n)
        {
            return Err(Error::Invalid(
                "pair proposal extent, context or unwritten operand",
            ));
        }
        for (p, _) in outputs {
            p.initialized.set(false);
        }
        let [query, left, right, segments] = [query.ptr, left.ptr, right.ptr, segments.ptr];
        let [batch, ctx, width, keep, cap] = [
            shape.batch,
            shape.context,
            shape.width,
            shape.shortlist,
            shape.pair_cap,
        ]
        .map(|n| n as i32);
        let [left_out, right_out, pair_out, count, status] = [
            out.left_indices.ptr,
            out.right_indices.ptr,
            out.pairs.ptr,
            out.pair_counts.ptr,
            out.status.ptr,
        ];
        macro_rules! params { ($($value:ident),* $(,)?) => { [$((&raw const $value).cast_mut().cast()),*] }; }
        let mut args: [Handle; 14] = params![
            query, left, right, segments, batch, ctx, width, keep, cap, left_out, right_out,
            pair_out, count, status
        ];
        self.module.ctx.with_pending(|api| {
            check("cuLaunchKernel cra_pair_proposal_fp32", unsafe {
                (api.launch)(
                    self.function.as_ptr(),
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
        })?;
        for (p, _) in outputs {
            p.initialized.set(true);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_bounded_proposal_extents_before_launch() {
        let shape = PairShape {
            batch: 2,
            context: 1024,
            width: 128,
            shortlist: 32,
            pair_cap: 128,
        };
        assert_eq!(shape.counts().unwrap(), [2048, 262144, 65536, 524288]);
        assert!(
            PairShape {
                pair_cap: 129,
                ..shape
            }
            .counts()
            .is_err()
        );
        assert!(
            PairShape {
                context: 0,
                ..shape
            }
            .counts()
            .is_err()
        );
        assert_eq!(
            PairShape {
                batch: i32::MAX as usize,
                ..shape
            }
            .counts(),
            Err(Error::Overflow)
        );
    }
}
