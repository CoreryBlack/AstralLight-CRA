//! Offline frozen component analysis. No optimizer steps and no exam data.
//! Each readout is calibrated under the encoder, graph weights, and interaction
//! to be observed. The two unmodified endpoints must reproduce the originals.
use cra_structure::{
    Any,
    discover::{
        Episode, Query,
        horizon::{Fused, Learner, Life, Study},
        network::{Graph, Residual},
    },
    hash, put,
    transformer::{prior, shared},
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{fs, path::Path};

fn wire(v: &impl Serialize) -> Vec<u8> {
    bincode::serialize(v).unwrap()
}
trait Access: Learner {
    const PREFIX: &'static [u8];
    fn read(a: &Self::Image) -> Graph;
    fn replace(a: &Self::Image, g: &Graph) -> Self::Image;
}
impl Access for Fused {
    const PREFIX: &'static [u8] = b"";
    fn read(a: &Self::Image) -> Graph {
        a.graph.clone()
    }
    fn replace(a: &Self::Image, g: &Graph) -> Self::Image {
        let mut x = a.clone();
        x.graph = g.clone();
        x
    }
}
macro_rules! access {
    ($name:ty, $prefix:expr) => {
        impl Access for $name {
            const PREFIX: &'static [u8] = $prefix;
            fn read(a: &Self::Image) -> Graph {
                serde_json::from_value(serde_json::to_value(a).unwrap()["graph"].take()).unwrap()
            }
            fn replace(a: &Self::Image, g: &Graph) -> Self::Image {
                let mut value = serde_json::to_value(a).unwrap();
                value["graph"] = serde_json::to_value(g).unwrap();
                serde_json::from_value(value).unwrap()
            }
        }
    };
}
access!(shared::Transformer, b"TFR1");
access!(prior::Transformer, b"TFP1");

fn recombine<M: Access>(
    root: &Path,
    archive: &Path,
    items: &[Episode],
    r: usize,
    seen: usize,
) -> Any<Vec<Value>> {
    let support = Study::seen(&items[..seen]);
    let tail = r == 4;
    let level = if tail { 2 } else { 3 };
    let code = if tail {
        "tail".to_owned()
    } else {
        format!("r{r}")
    };
    let dir = root.join(&code);
    let raw = [
        fs::read(dir.join("0.state"))?,
        fs::read(dir.join("1.state"))?,
    ];
    let a: M::Image = if tail {
        let l: Life<M::Image> = bincode::deserialize(&raw[0])?;
        assert_eq!(l.after, 4);
        l.image
    } else {
        bincode::deserialize(&raw[0])?
    };
    let b: M::Image = bincode::deserialize(&raw[1])?;
    let m = [a, b];
    let g = m.each_ref().map(M::read);
    for (x, h) in m.iter().zip(&g) {
        assert!(wire(x) == wire(&M::replace(x, h)))
    }
    let diff = g[0]
        .mixed()
        .iter()
        .zip(g[1].mixed())
        .filter(|(a, b)| **a != *b)
        .count();
    assert_eq!(diff, usize::from(!tail));
    let mut aligned = g[0].clone();
    aligned.params.clone_from(&g[1].params);
    aligned.residual = g[1].residual.clone();
    assert!(wire(&aligned) == wire(&g[1]), "unaligned graph");
    let mut records = vec![];
    let mut deploy = |v: usize, k: usize, h: &Graph, original: Option<usize>| -> Any<()> {
        let encoder = &m[k];
        let state = M::replace(encoder, h);
        let model = M::resume(&state)?;
        assert_eq!(model.mixed(), h.mixed());
        let readout = model.build(&support);
        let size = M::sizes(&readout);
        assert!(size[0] + size[1] <= 2407);
        let mut view = M::PREFIX.to_vec();
        view.extend(wire(&readout));
        if let Some(from) = original {
            assert!(
                view == fs::read(dir.join(format!("{from}.ckpt")))?,
                "original checkpoint changed"
            );
        }
        let path = format!("{code}-{v}");
        put(archive.join(format!("{path}.ckpt")), &view)?;
        records.push(json!({"id":path,"round":r,"mask":v,"E":k,"G":(v>>1)&1,"I":if v==7&&tail{json!("off")}else{json!(v>>2)},
            "interaction":h.mixed(),"support":seen,"samples":support.table.rows(Some(h.spec)).len(),"neural":size,"expected":original,"hash":hash(&view)}));
        Ok(())
    };
    let n = 1 << level;
    for i in 0..n {
        let mut h = g[(i >> 1) & 1].clone();
        h.residual = g[i >> 2].residual.clone();
        deploy(
            i,
            i & 1,
            &h,
            if i == 0 {
                Some(0)
            } else if i == n - 1 {
                Some(1)
            } else {
                None
            },
        )?;
    }
    if tail {
        let mut h = g[1].clone();
        h.residual = Residual::Off;
        deploy(7, 1, &h, None)?;
    }
    Ok(records)
}
fn main() -> Any<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3, "material output");
    let src = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    fs::create_dir(out)?;
    let cfg: Value = serde_json::from_slice(&fs::read(src.join("plan"))?)?;
    let pool = fs::read(src.join("pool"))?;
    let y = fs::read(src.join("feedback"))?;
    assert_eq!(cfg["data"], json!([hash(&pool), hash(&y)]));
    let items = Query::parse(&pool)
        .into_iter()
        .zip(y.chunks_exact(4))
        .map(|(query, b)| Episode {
            query,
            observed: b.to_vec(),
        })
        .collect::<Vec<_>>();
    let mut saved = vec![];
    assert_eq!(items.len(), 1024);
    for j in 0..=4 {
        let seen = if j == 4 {
            items.len()
        } else {
            cfg["timeline"][j + 1].as_u64().unwrap() as usize - 32
        };
        let result = match cfg["model"].as_str().unwrap() {
            "TfPrior" => recombine::<prior::Transformer>(src, out, &items, j, seen)?,
            "Tf" => recombine::<shared::Transformer>(src, out, &items, j, seen)?,
            "CRA" => recombine::<Fused>(src, out, &items, j, seen)?,
            _ => panic!("unknown family"),
        };
        saved.extend(result);
    }
    assert_eq!(saved.len(), 37);
    put(out.join("index.json"), &serde_json::to_vec(&saved)?)?;
    Ok(())
}
