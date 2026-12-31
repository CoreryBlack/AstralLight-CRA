use super::*;
use engine::{P, Row};
const STEPS: usize = 320;
struct Study {
    data: Vec<Sample>,
    conflict: Vec<usize>,
    controls: Vec<usize>,
    log: Vec<serde_json::Value>,
}
fn experience(m: &GeneralCraLm, g: &Graph) -> Fallible<Study> {
    let mut st = Study {
        data: vec![],
        conflict: vec![],
        controls: vec![],
        log: vec![],
    };
    for (j, x) in subset("train").iter().enumerate() {
        let q = Task::from(x);
        let pred = delta(m, q, 0)?;
        let first = revise(0, pred);
        let ev = first.map(|z| inspect(m, g, q, z)).transpose()?;
        let conflict = ev.as_ref().is_some_and(|e| e.conflict);
        let ok = first == Some(x.answer);
        if conflict && !ok {
            st.conflict.push(j);
        }
        if ok {
            st.controls.push(j);
        }
        st.log
            .push(json!({"item":x,"prediction":pred,"first":first,"correct":ok,"evidence":ev}));
        // No relation-generated values are used as labels. All arms see the
        // same starts, with one live attempt and two neighboring probes.
        for start in [
            0,
            x.answer,
            first.unwrap_or(0),
            near(x.answer, true),
            near(x.answer, false),
        ] {
            st.data.push(((q, start), x.answer));
        }
    }
    Ok(st)
}
// Compare the generation loss gradient on contradicted mistakes to
// sensitivity of already correct predictions. Each row of the write matrix
// controls one channel shared by all four slots.
fn localize(rows: &[Row], st: &Study) -> Fallible<(Vec<usize>, Vec<f64>)> {
    if st.conflict.is_empty() || st.controls.is_empty() {
        return Err("need mistakes and controls".into());
    }
    let energy = |ids: &[usize], unit: bool| {
        let mut s = [0.; 32];
        for &j in ids {
            let mut r = rows[5 * j];
            r[393] = 1.;
            if unit {
                let error = engine::cpu(&[r], &[0.; P]).loss;
                r[393] = 1. / (2. * error + 1e-15).sqrt();
            }
            let grad = engine::cpu(&[r], &[0.; P]).grad;
            for (v, g) in s.iter_mut().zip(grad.chunks_exact(32)) {
                *v += dot(g, g) / ids.len() as f64;
            }
        }
        s
    };
    let bad = energy(&st.conflict, false);
    let right = energy(&st.controls, true);
    let score: Vec<_> = bad
        .iter()
        .zip(right)
        .map(|(a, b)| a / (b + 1e-10))
        .collect();
    let mut index: Vec<_> = (0..32).collect();
    index.sort_by(|&i, &j| score[j].total_cmp(&score[i]));
    Ok((index, score))
}
fn optimize(
    rows: &[Row],
    active: &[usize],
    metal: bool,
) -> Fallible<(Vec<f64>, serde_json::Value)> {
    let start = Instant::now();
    let mut gpu = if metal {
        Some(engine::Metal::new(rows)?)
    } else {
        None
    };
    let init = start.elapsed().as_secs_f64();
    let mut mask = [false; 32];
    for &i in active {
        mask[i] = true;
    }
    let mut calls = 0;
    let mut eval = |x: &[f64]| -> Fallible<Objective> {
        let mut obj = match gpu.as_mut() {
            Some(g) => g.eval(x)?,
            None => engine::cpu(rows, x),
        };
        calls += 1;
        let l2 = 1e-5;
        obj.loss += 0.5 * l2 * dot(x, x);
        for (k, g) in obj.grad.iter_mut().enumerate() {
            *g = if mask[k / 32] { *g + l2 * x[k] } else { 0. };
        }
        Ok(obj)
    };
    let mut x = vec![0.; P];
    let mut history = VecDeque::new();
    let mut cur = eval(&x)?;
    let mut curve = vec![cur.loss];
    let mut steps = 0;
    for j in 1..=STEPS {
        let mut s = direction(&cur.grad, &history);
        if dot(&s, &cur.grad) >= 0. {
            return Err("not descending".into());
        }
        let mut accepted = None;
        for _ in 0..26 {
            let mut next = x.clone();
            add(&mut next, 1., &s);
            let cand = eval(&next)?;
            if cand.loss <= cur.loss * (1. + 1e-6) + 1e-4 * dot(&cur.grad, &s) {
                accepted = Some((next, cand));
                break;
            }
            for g in &mut s {
                *g *= 0.5;
            }
        }
        let Some((next, cand)) = accepted else {
            break;
        };
        let mut y = cand.grad.clone();
        add(&mut y, -1., &cur.grad);
        let sy = dot(&s, &y);
        if sy > 1e-14 {
            if history.len() == 20 {
                history.pop_front();
            }
            history.push_back(Pair { s, y, rho: 1. / sy });
        }
        x = next;
        cur = cand;
        steps = j;
        if j % 20 == 0 {
            curve.push(cur.loss);
        }
    }
    let wall = start.elapsed().as_secs_f64();
    let name = gpu.as_ref().map_or("cpu-f64", |g| g.device.as_str());
    let device_s = gpu.as_ref().map_or(0., |g| g.gpu_secs);
    if steps != STEPS {
        return Err(format!("only {steps} updates, loss {}", cur.loss).into());
    }
    for (i, &v) in x.iter().enumerate() {
        assert!(v.is_finite() && (mask[i / 32] || v == 0.));
    }
    let stats = json!({"backend":name,"steps":steps,"calls":calls,"elapsed_s":wall,"init_s":init,"device_s":device_s,"loss_curve":curve,"channels":active,"l2":dot(&x,&x).sqrt()});
    Ok((x, stats))
}
pub fn train(src: &str, out: &Path, seed: u64) -> Fallible<()> {
    let t = load(src)?;
    let m = t.model();
    let start = Instant::now();
    fs::create_dir(out)?;
    let (graph, discovery) = relations::learn(m, &subset("train"))?;
    write_file(out, "discovery.json", &discovery)?;
    let st = experience(m, &graph)?;
    write_file(out, "experience.json", &st.log)?;
    let learn_s = start.elapsed().as_secs_f64();
    let clk = Instant::now();
    let rows = engine::cache(m, &st.data)?;
    let cache_s = clk.elapsed().as_secs_f64();
    let (order, scores) = localize(&rows, &st)?;
    let mut random: Vec<_> = (0..32).collect();
    shuffle(&mut random, &mut SplitMix64::new(911 + seed));
    let mut focused = rows.clone();
    let n = st.data.len() + 2 * 5 * st.conflict.len();
    for (i, r) in focused.iter_mut().enumerate() {
        r[393] = if st.conflict.contains(&(i / 5)) {
            3.
        } else {
            1.
        } / n as f64;
    }
    let mut report = json!({"parent":fingerprint(&t),"seed":seed,"cache_s":cache_s,"discovery_and_inspection_s":learn_s,"conflict_mistakes":st.conflict,"sensitivity_rank":order,"scores":scores,"n":rows.len()});
    for arm in ["cpu", "uniform", "focus", "located", "random"] {
        let active = match arm {
            "located" => &order[..16],
            "random" => &random[..16],
            _ => &order[..],
        };
        let data = if arm == "uniform" || arm == "cpu" {
            &rows
        } else {
            &focused
        };
        let (x, stats) = optimize(data, active, arm != "cpu")?;
        let next = engine::adjusted(m, &x);
        // The cached objective must match full native inference at the saved step.
        let restored = engine::cpu(data, &x);
        let mut worst = 0.0_f64;
        for (chunk, cache) in st.data.chunks(64).zip(data.chunks(64)) {
            let qs: Vec<_> = chunk.iter().map(|s| s.0).collect();
            let f = trace(&next, &qs)?;
            for ((r, ((_, z), y)), v) in cache
                .iter()
                .zip(chunk)
                .zip(f.logits().data().chunks_exact(3 * V))
            {
                let e = score(v) - (*y - *z) as f64 / SCALE;
                worst =
                    worst.max((e.abs() - (2. * engine::cpu(&[*r], &x).loss / r[393]).sqrt()).abs());
            }
        }
        if worst > 1e-8 {
            return Err("checkpoint diverges from cached objective".into());
        }
        let trained = Trainer::new(next, *t.config())?;
        save(&trained, &out.join(format!("{arm}.ckpt")))?;
        report[arm] = json!({"fit":stats,"model":fingerprint(&trained),"full_max_error":worst,"reloaded_mse_half":restored.loss});
        println!(
            "{}",
            json!({"arm":arm,"steps":stats["steps"],"secs":stats["elapsed_s"],"calls":stats["calls"],"loss":restored.loss})
        );
    }
    report["total_s"] = json!(start.elapsed().as_secs_f64());
    write_file(out, "fit.json", &report)
}
