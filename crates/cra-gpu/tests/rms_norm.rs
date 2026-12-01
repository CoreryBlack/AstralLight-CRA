const EPS: f64 = 1.0e-5;

// Independent scalar oracle: differentiate the FP32 kernel's mathematical
// contract in f64, without reproducing its lane fold or reduction tree.
fn oracle(x: &[f64], w: &[f64], dy: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let width = w.len();
    let mut y = Vec::with_capacity(x.len());
    let mut dx = Vec::with_capacity(x.len());
    let mut dw = vec![0.0; width];
    for (x, dy) in x.chunks_exact(width).zip(dy.chunks_exact(width)) {
        let r = (x.iter().map(|v| v * v).sum::<f64>() / width as f64 + EPS)
            .sqrt()
            .recip();
        let dot = (0..width).map(|j| dy[j] * w[j] * x[j]).sum::<f64>();
        for j in 0..width {
            y.push(x[j] * r * w[j]);
            dx.push(dy[j] * w[j] * r - x[j] * dot * r.powi(3) / width as f64);
            dw[j] += dy[j] * x[j] * r;
        }
    }
    (y, dx, dw)
}

fn loss(x: &[f64], w: &[f64], dy: &[f64]) -> f64 {
    x.chunks_exact(w.len())
        .zip(dy.chunks_exact(w.len()))
        .map(|(x, dy)| {
            let norm = (x.iter().map(|x| x * x).sum::<f64>() / w.len() as f64 + EPS).sqrt();
            (0..w.len())
                .map(|j| x[j] / norm * w[j] * dy[j])
                .sum::<f64>()
        })
        .sum()
}

#[test]
fn analytic_oracle_matches_every_central_difference() {
    let mut x = vec![0.25, -2.0, 0.7, 0.0, 0.0, 0.0];
    let mut w = vec![1.1, -0.6, 0.0];
    let dy = [0.5, 1.9, -0.2, -0.7, 0.3, -1.2];
    let (_, dx, dw) = oracle(&x, &w, &dy);
    let h = 1.0e-6;
    for (j, want) in dx.into_iter().enumerate() {
        let original = x[j];
        x[j] = original + h;
        let hi = loss(&x, &w, &dy);
        x[j] = original - h;
        let lo = loss(&x, &w, &dy);
        x[j] = original;
        let got = (hi - lo) / (2.0 * h);
        assert!(
            (got - want).abs() <= 1.0e-7 * (1.0 + want.abs()),
            "dX[{j}] {got} vs {want}"
        );
    }
    for (j, want) in dw.into_iter().enumerate() {
        let original = w[j];
        w[j] = original + h;
        let hi = loss(&x, &w, &dy);
        w[j] = original - h;
        let lo = loss(&x, &w, &dy);
        w[j] = original;
        let got = (hi - lo) / (2.0 * h);
        assert!(
            (got - want).abs() <= 1.0e-7 * (1.0 + want.abs()),
            "dWeight[{j}] {got} vs {want}"
        );
    }
}

#[cfg(unix)]
mod device {
    use super::*;
    use cra_gpu::{Device, DeviceBuffer, Error, RmsNorm, RmsNormBackward, RmsNormShape};
    use std::ffi::CString;

    fn read<T: cra_gpu::Element + Default>(buffer: &DeviceBuffer<T>) -> Vec<T> {
        let mut values = vec![T::default(); buffer.len()];
        buffer.download(&mut values).unwrap();
        values
    }

    fn same_bits(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "nonrepeatable output at {i}");
        }
    }

    fn compare(label: &str, actual: &[f32], expected: &[f64], abs: f64, rel: f64) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.is_finite() && (f64::from(a) - b).abs() <= abs + rel * b.abs(),
                "{label}[{i}] {a} vs {b}"
            );
        }
    }

    fn verify(
        device: &Device,
        kernel: &RmsNorm,
        shape: RmsNormShape,
        x: &[f32],
        w: &[f32],
        dy: &[f32],
    ) {
        let promote = |values: &[f32]| values.iter().copied().map(f64::from).collect::<Vec<_>>();
        let (ref_y, ref_dx, ref_dw) = oracle(&promote(x), &promote(w), &promote(dy));
        let (x, w, dy) = (
            device.upload(x).unwrap(),
            device.upload(w).unwrap(),
            device.upload(dy).unwrap(),
        );
        let mut stream = device.stream().unwrap();
        let mut y = device.allocate(x.len()).unwrap();
        let mut status = device.allocate(shape.rows).unwrap();
        let mut gradients = RmsNormBackward::allocate(device, shape).unwrap();
        // Poison all public output slots; the first launch must overwrite them.
        y.copy_from(&vec![f32::NAN; x.len()]).unwrap();
        status.copy_from(&vec![-1; shape.rows]).unwrap();
        gradients.d_x.copy_from(&vec![f32::NAN; x.len()]).unwrap();
        gradients
            .d_weight
            .copy_from(&vec![f32::NAN; shape.width])
            .unwrap();
        gradients
            .row_status
            .copy_from(&vec![-1; shape.rows])
            .unwrap();
        gradients
            .weight_status
            .copy_from(&vec![-1; shape.width])
            .unwrap();
        let submit = |stream: &mut _, y: &mut _, status: &mut _, gradients: &mut _| {
            // Backward can run first: it consumes only the inputs of this call.
            kernel
                .backward(stream, shape, &x, &w, &dy, gradients)
                .unwrap();
            kernel.forward(stream, shape, &x, &w, y, status).unwrap();
            stream.synchronize().unwrap();
        };
        submit(&mut stream, &mut y, &mut status, &mut gradients);
        assert_eq!(read(&status), vec![0; shape.rows]);
        assert_eq!(read(&gradients.row_status), vec![0; shape.rows]);
        assert_eq!(read(&gradients.weight_status), vec![0; shape.width]);
        let first = (read(&y), read(&gradients.d_x), read(&gradients.d_weight));
        // Bounds are local to this scalar comparison; no change to existing gates.
        compare("y", &first.0, &ref_y, 2.0e-5, 1.0e-4);
        compare("dX", &first.1, &ref_dx, 3.0e-5, 2.0e-4);
        compare("dWeight", &first.2, &ref_dw, 3.0e-5, 2.0e-4);
        submit(&mut stream, &mut y, &mut status, &mut gradients);
        same_bits(&read(&y), &first.0);
        same_bits(&read(&gradients.d_x), &first.1);
        same_bits(&read(&gradients.d_weight), &first.2);
        assert_eq!(read(&status), vec![0; shape.rows]);
        assert_eq!(read(&gradients.row_status), vec![0; shape.rows]);
        assert_eq!(read(&gradients.weight_status), vec![0; shape.width]);
    }

    fn verify_validation(device: &Device, ordinal: i32, kernel: &RmsNorm) {
        let shape = RmsNormShape { rows: 1, width: 2 };
        let mut stream = device.stream().unwrap();
        let unwritten = device.allocate(2).unwrap();
        let x = device.upload(&[1.0, 2.0]).unwrap();
        let w = device.upload(&[1.0, 1.0]).unwrap();
        let other = Device::open(ordinal).unwrap();
        let foreign = other.upload(&[1.0, 1.0]).unwrap();
        let mut foreign_stream = other.stream().unwrap();
        let mut y = device.allocate(2).unwrap();
        let mut status = device.allocate(1).unwrap();
        let mut wrong_status = device.allocate(2).unwrap();
        let mut gradients = RmsNormBackward::allocate(device, shape).unwrap();
        assert!(matches!(
            kernel.forward(&mut stream, shape, &unwritten, &w, &mut y, &mut status),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            kernel.forward(&mut stream, shape, &x, &foreign, &mut y, &mut status),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            kernel.forward(&mut foreign_stream, shape, &x, &w, &mut y, &mut status),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            kernel.forward(&mut stream, shape, &x, &w, &mut y, &mut wrong_status),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(y.download(&mut [0.0; 2]), Err(Error::Invalid(_))));
        assert!(matches!(status.download(&mut [0]), Err(Error::Invalid(_))));
        assert!(matches!(
            kernel.backward(&mut stream, shape, &x, &w, &unwritten, &mut gradients),
            Err(Error::Invalid(_))
        ));
        gradients.d_weight = other.allocate(2).unwrap();
        assert!(matches!(
            kernel.backward(&mut stream, shape, &x, &w, &x, &mut gradients),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            gradients.d_x.download(&mut [0.0; 2]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            gradients.d_weight.download(&mut [0.0; 2]),
            Err(Error::Invalid(_))
        ));
    }

    fn verify_nonfinite(device: &Device, kernel: &RmsNorm) {
        let shape = RmsNormShape { rows: 4, width: 2 };
        let mut stream = device.stream().unwrap();
        let mut x = device
            .upload(&[1.0, -1.0, f32::NAN, 1.0, f32::INFINITY, 0.0, f32::MAX, 0.0])
            .unwrap();
        let mut w = device.upload(&[1.0, -2.0]).unwrap();
        let mut dy = device.upload(&[1.0; 8]).unwrap();
        let mut y = device.allocate(8).unwrap();
        let mut status = device.allocate(4).unwrap();
        let mut g = RmsNormBackward::allocate(device, shape).unwrap();
        kernel
            .forward(&mut stream, shape, &x, &w, &mut y, &mut status)
            .unwrap();
        kernel
            .backward(&mut stream, shape, &x, &w, &dy, &mut g)
            .unwrap();
        assert_eq!(read(&status), [0, 1, 1, 1]);
        assert_eq!(read(&g.row_status), [0, 1, 1, 1]);
        for out in [read(&y), read(&g.d_x)] {
            assert!(out[..2].iter().all(|v| v.is_finite()));
            assert!(out[2..].iter().all(|v| v.is_nan()));
        }
        assert_eq!(read(&g.weight_status), [1, 1]);
        assert!(read(&g.d_weight).iter().all(|v| v.is_nan()));

        x.copy_from(&[1.0, 0.0, 1.0, 1.0, 0.0, 0.0, -1.0, 1.0])
            .unwrap();
        w.copy_from(&[f32::INFINITY, 1.0]).unwrap();
        kernel
            .forward(&mut stream, shape, &x, &w, &mut y, &mut status)
            .unwrap();
        assert_eq!(read(&status), [1, 1, 1, 1]);
        assert!(read(&y).iter().all(|v| v.is_nan()));
        w.copy_from(&[f32::MAX, 1.0]).unwrap();
        kernel
            .forward(&mut stream, shape, &x, &w, &mut y, &mut status)
            .unwrap();
        assert_eq!(read(&status), [1, 0, 0, 0]); // finite weight, overflow only in row 0
        assert!(read(&y)[..2].iter().all(|v| v.is_nan()));

        w.copy_from(&[1.0, 1.0]).unwrap();
        dy.copy_from(&[1.0, 1.0, 1.0, f32::INFINITY, f32::MAX, 0.0, 0.0, 0.0])
            .unwrap();
        kernel
            .backward(&mut stream, shape, &x, &w, &dy, &mut g)
            .unwrap();
        assert_eq!(read(&g.row_status), [0, 1, 1, 0]); // nonfinite dY, then dX overflow
        assert!(read(&g.d_x)[2..6].iter().all(|v| v.is_nan()));
        assert_eq!(read(&g.weight_status), [1, 1]);

        x.copy_from(&[1.0; 8]).unwrap();
        w.copy_from(&[0.0; 2]).unwrap();
        dy.copy_from(&[f32::MAX / 2.0, 0.0].repeat(4)).unwrap();
        kernel
            .backward(&mut stream, shape, &x, &w, &dy, &mut g)
            .unwrap();
        assert_eq!(read(&g.row_status), [0; 4]);
        assert_eq!(read(&g.d_x), [0.0; 8]);
        assert_eq!(read(&g.weight_status), [1, 0]); // column-local dWeight overflow
        let dw = read(&g.d_weight);
        assert!(dw[0].is_nan());
        assert_eq!(dw[1], 0.0);
    }

    #[test]
    #[ignore = "requires Linux CUDA and audited CRA_GPU_RMS_NORM_PTX (no fast math, FMA or FTZ)"]
    fn cuda_rms_norm_forward_backward() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::var_os("CRA_GPU_RMS_NORM_PTX").ok_or("set CRA_GPU_RMS_NORM_PTX")?;
        let ptx = CString::new(std::fs::read(path)?)?;
        let ordinal = std::env::var("CRA_GPU_DEVICE").map_or(Ok(0), |v| v.parse())?;
        let device = Device::open(ordinal)?;
        // SAFETY: Run only with trusted PTX built from this crate's CUDA source
        // using the flags documented by RmsNorm::load.
        let kernel = unsafe { RmsNorm::load(&device, &ptx) }?;
        verify(
            &device,
            &kernel,
            RmsNormShape { rows: 3, width: 1 },
            &[2.0, -0.5, 0.0],
            &[1.2],
            &[1.1, -0.4, 0.3],
        );
        let shape = RmsNormShape {
            rows: 259,
            width: 263,
        };
        let values = |n: usize, seed: usize| {
            (0..n)
                .map(|i| (((i * seed + i / 31) % 127) as f32 - 63.0) / 64.0)
                .collect::<Vec<_>>()
        };
        let mut x = values(shape.rows * shape.width, 19);
        x[..shape.width].fill(0.0);
        verify(
            &device,
            &kernel,
            shape,
            &x,
            &values(shape.width, 13),
            &values(x.len(), 23),
        );
        verify_validation(&device, ordinal, &kernel);
        verify_nonfinite(&device, &kernel);

        let mut stream = device.stream()?;
        let mut y = device.allocate(1)?;
        let mut status = device.allocate(1)?;
        let x = device.upload(&[f32::from_bits(1)])?;
        let w = device.upload(&[1.0])?;
        kernel.forward(
            &mut stream,
            RmsNormShape { rows: 1, width: 1 },
            &x,
            &w,
            &mut y,
            &mut status,
        )?;
        assert_eq!(read(&status), [0]);
        assert_eq!(read(&y)[0].to_bits(), 316); // subnormal output must survive
        Ok(())
    }
}
