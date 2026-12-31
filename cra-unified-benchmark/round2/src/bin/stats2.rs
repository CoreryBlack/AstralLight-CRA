//! Offline scoring. Reads frozen labels and prediction records only.
use cra_general::rng::SplitMix64;
use cra_ucb::*;
use serde_json::Value;
use std::{env, fmt::Write, fs};
fn read(path: String) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn u(v: &Value) -> u64 {
    v.as_u64().unwrap()
}
fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}
const NAMES: [&str; 7] = [
    "A Standard",
    "B ICL",
    "C TTT",
    "D Agent",
    "E CRA-Core",
    "F CRA-N-Full",
    "G Polynomial-RLS",
];
struct Record {
    a: usize,
    s: usize,
    t: usize,
    curve: Vec<f64>,
    cut: usize,
    outer: f64,
    cost: f64,
    old: usize,
    lost: usize,
    gain: usize,
    bytes: u64,
    peak: u64,
    wall: f64,
}
fn aggregate(
    v: &[Record],
    a: usize,
    s: Option<usize>,
    t: Option<usize>,
    fun: impl Fn(&Record) -> f64,
) -> f64 {
    mean(
        &v.iter()
            .filter(|r| r.a == a && s.is_none_or(|x| x == r.s) && t.is_none_or(|x| x == r.t))
            .map(fun)
            .collect::<Vec<_>>(),
    )
}
fn lineplot(v: &[Record], compute: bool) -> String {
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1840" height="480" viewBox="0 0 1840 480"><rect width="100%" height="100%" fill="#f5f8fc"/><g font-family="sans-serif" font-size="14" fill="#17283c">"##,
    );
    let colors = [
        "#169f87", "#d64e4e", "#0088c8", "#d78216", "#7a57bd", "#d12380", "#152a46",
    ];
    for a in 0..7 {
        let x = 24 + a * 152;
        let color = colors[a];
        write!(
            svg,
            r#"<text x="{x}" y="32" fill="{color}" font-weight="bold">{}</text>"#,
            NAMES[a]
        )
        .unwrap();
    }
    for t in 1..=5 {
        let x = 62 + (t - 1) * 360;
        write!(svg, r#"<text x="{x}" y="75" font-size="19">T{t}</text>"#).unwrap();
        for k in 0..=4 {
            let y = 400 - k * 75;
            write!(
                svg,
                "<path d='M{x} {y}h300' stroke='#ccd6e4'/><text x='{}' y='{}'>{}%</text>",
                x - 43,
                y + 5,
                k * 25
            )
            .unwrap();
        }
        for k in [0, 3, 6, 9, 13] {
            write!(svg, "<text x='{}' y='423'>{k}</text>", x + 300 * k / 13 - 4).unwrap();
        }
        for a in (0..7).rev() {
            let mut points = String::new();
            for k in 0..=13 {
                let y = aggregate(v, a, None, Some(t), |r| {
                    r.curve[if compute { k.min(r.cut) } else { k }]
                });
                write!(points, "{},{} ", x + 300 * k / 13, 400. - 3. * y).unwrap();
            }
            write!(svg,"<polyline points='{points}' fill='none' stroke='{}' stroke-width='{}' stroke-dasharray='{}' opacity='0.86'/>",colors[a],if a==6{5}else{2},if a==4{"6 4"}else{"none"}).unwrap();
        }
    }
    write!(
        svg,
        "<text x='920' y='460' text-anchor='middle'>{}</text></g></svg>",
        if compute {
            "Feedback count · held at last affordable checkpoint"
        } else {
            "Feedback count · three-seed mean"
        }
    )
    .unwrap();
    svg
}
fn arr(v: &Value) -> &Vec<Value> {
    v.as_array().unwrap()
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let (root, path, out) = (&args[1], &args[2], &args[3]);
    fs::create_dir(out)?;
    let cfg = config();
    let mut md = String::from(
        "# CRA-UCB V1 · 第二轮开发结果\n\n每格为三种子平均准确率（%），T5 另列逐种子、样本标准差与未裁剪 t 区间。保留按 T1–T4 各自学完时答对的样本计，丢失和新增按阶段五结束时复测。成本为 T5 平均适应指令百万数。\n",
    );
    let mut comparisons = vec![];
    let mut curves = String::from(
        "run,stage,step,task,hit,total,outer,mae,graph,bypass_hit,graph_rescue,graph_harm,cost,sha\n",
    );
    let mut failures = String::from("run,stage,step,task,id,x,z,y,p,graph,bypass,inst\n");
    let mut table = String::from(
        "run,stage,updates,fresh,review,hit,outer,first90,old,lost,gain,prior_imports,search,accepted,revoked,exhausted,graph,bypass_hit,rescue,harm,cost,acc_pct_per_M\n",
    );
    let mut costs = String::from(
        "run,stage,bytes,external,units,edges,graph_nodes,graph_edges,active_nodes,gradient,rls,instructions,overshoot,cycles,ns,billed,peak_run,wall_run,peak_eval,max_query_inst\n",
    );
    let mut ab = String::from(
        "\n## F 盲测消融与复习\n\n每行是一个个体。引用仅计 T5 候选中实际连到根的本序列旧图端口。复习计全程。旧题变化相对初学时。\n\n|种子|条件|复习|T4 初测|T5 /24|首达90%|T5 旁路|引用|T5 百万指令|旧题丢失 / 原对|新增|\n|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    let mut num = 0;
    for split in ["test", "val"] {
        for comp in [false, true] {
            let budget = if comp { "compute" } else { "feedback" };
            let mut rec = vec![];
            for (si, &s) in cfg.seeds.iter().enumerate() {
                let ts = tasks(s, split);
                for (a, arm) in ARMS.chars().enumerate() {
                    for mode in [
                        "main",
                        "no_reuse",
                        "no_history",
                        "static",
                        "cold",
                        "fixed",
                        "random",
                        "replay",
                        "native",
                    ] {
                        if mode != "main" && (arm != 'F' || comp || split != "test") {
                            continue;
                        }
                        let name = format!("{split}-{s}-{arm}-{budget}-{mode}");
                        let run = read(format!("{root}/{name}/log.json"));
                        let scores = read(format!("{path}/{name}.json"));
                        let mut masks = [[false; 24]; 5];
                        let mut rev = 0;
                        let mut t4 = String::from("—");
                        let mut prev = None;
                        for stage in arr(&run["stages"]) {
                            let t = u(&stage["stage"]) as usize;
                            let rows = arr(&stage["rows"]);
                            let cut = rows.len() - 1;
                            let last = &rows[cut];
                            let cost = u(&last["spent"]);
                            assert!(cost <= if comp { cfg.compute } else { cfg.feedback });
                            if !comp {
                                assert_eq!(cut, 13)
                            }
                            if let Some(h) = prev {
                                assert_eq!(&rows[0]["sha"], h)
                            }
                            prev = Some(&last["sha"]);
                            let mut nrev = 0;
                            let mut imports = 0;
                            let (mut search, mut ok, mut revoke, mut exhaust) = (0, 0, 0, 0);
                            let mut sums = [0u64; 4];
                            for r in &rows[..cut] {
                                let n = &r["next"];
                                assert_eq!(n["accepted_step"], true);
                                for (i, k) in ["cost", "cycles", "ns", "energy"].iter().enumerate()
                                {
                                    sums[i] += u(&n[*k]);
                                }
                                nrev += usize::from(!n["review"].is_null());
                                let e = &n["event"];
                                search += usize::from(!e["search"].is_null());
                                ok += usize::from(e["accepted"] == true);
                                revoke += usize::from(e["revoked"] == true);
                                exhaust += usize::from(e["search"]["exhausted"] == true);
                                if n["task"] == t
                                    && let Some(v) = e["imports"].as_array()
                                {
                                    for id in v {
                                        if u(id) < arr(&e["prior_channels"]).len() as u64 {
                                            imports += 1;
                                        }
                                    }
                                }
                            }
                            assert_eq!(sums[0], cost);
                            rev += nrev;
                            let (mut old, mut lost, mut gain) = (0, 0, 0);
                            let mut curve = vec![];
                            let mut end = [0usize; 6];
                            let mut peak = 0;
                            let mut maxinst = 0;
                            for z in arr(&scores).iter().filter(|z| z["stage"] == t) {
                                let i = u(&z["step"]) as usize;
                                let j = u(&z["task"]) as usize;
                                assert_eq!(z["sha"], rows[i]["sha"]);
                                assert_eq!(arr(&z["preds"]).len(), 24);
                                let (
                                    mut hit,
                                    mut outer,
                                    mut graph,
                                    mut raw,
                                    mut rescue,
                                    mut harm,
                                    mut err,
                                ) = (0, 0, 0, 0, 0, 0, 0.);
                                for (l, p) in arr(&z["preds"]).iter().enumerate() {
                                    num += 1;
                                    let [x, w, y] = ts[j - 1].tests[l];
                                    let inst = u(&p[3]);
                                    maxinst = maxinst.max(inst);
                                    peak = peak.max(u(&p[7]));
                                    let h = f(&p[0]).round() == y && inst <= cfg.inference;
                                    let b = f(&p[2]).round() == y;
                                    hit += h as usize;
                                    outer += (l >= 6 && h) as usize;
                                    graph += usize::from(p[1] == true);
                                    raw += b as usize;
                                    rescue += (h && !b) as usize;
                                    harm += (!h && b) as usize;
                                    err += (f(&p[0]) - y).abs();
                                    if !h {
                                        writeln!(
                                            failures,
                                            "{name},{t},{i},{j},{l},{x},{w},{y},{},{},{},{inst}",
                                            p[0], p[1], p[2]
                                        )?;
                                    }
                                    if j < t {
                                        assert_eq!(i, cut);
                                        let prev = masks[j - 1][l];
                                        old += prev as usize;
                                        lost += (prev && !h) as usize;
                                        gain += (!prev && h) as usize;
                                    } else if i == cut {
                                        masks[t - 1][l] = h;
                                    }
                                }
                                if j == t {
                                    assert_eq!(curve.len(), i);
                                    curve.push(hit as f64 * 100. / 24.);
                                    end = [hit, outer, graph, raw, rescue, harm];
                                }
                                writeln!(
                                    curves,
                                    "{name},{t},{i},{j},{hit},24,{outer},{:.6},{graph},{raw},{rescue},{harm},{},{}",
                                    err / 24.,
                                    rows[i]["spent"],
                                    z["sha"].as_str().unwrap()
                                )?;
                            }
                            assert_eq!(curve.len(), cut + 1);
                            let [hit, outer, graph, raw, rescue, harm] = end;
                            let first = curve
                                .iter()
                                .position(|&x| x >= cfg.target * 100.)
                                .map_or("—".into(), |i| i.to_string());
                            let mcost = cost as f64 / 1e6;
                            writeln!(
                                table,
                                "{name},{t},{cut},{},{nrev},{hit},{outer},{first},{old},{lost},{gain},{imports},{search},{ok},{revoke},{exhaust},{graph},{raw},{rescue},{harm},{cost},{:.6}",
                                cut - nrev,
                                curve[cut] / mcost
                            )?;
                            let bytes = rows.iter().map(|r| u(&r["bytes"])).max().unwrap();
                            let info = &last["info"];
                            let v = &info[0];
                            let grad = cut
                                * match arm {
                                    'A' => 1,
                                    'C' => 3,
                                    _ => 0,
                                };
                            let rls = cut
                                * match arm {
                                    'E' | 'F' => 1,
                                    'G' => 3,
                                    _ => 0,
                                };
                            let wall = f(&run["wall"]);
                            let mem = u(&run["meter"][2]);
                            writeln!(
                                costs,
                                "{name},{t},{bytes},{},{},{},{},{},{},{grad},{rls},{cost},{},{},{},{},{mem},{wall},{peak},{maxinst}",
                                info[1],
                                v[0],
                                v[1],
                                v[2],
                                v[3],
                                v[4],
                                last["next"]["cost"].as_u64().unwrap_or(0),
                                sums[1],
                                sums[2],
                                sums[3]
                            )?;
                            if t == 4 {
                                t4 = hit.to_string()
                            }
                            if t == 5 && arm == 'F' && !comp && split == "test" {
                                writeln!(
                                    ab,
                                    "|{s}|{mode}|{rev}|{t4}|{hit}|{first}|{raw}|{imports}|{mcost:.3}|{lost} / {old}|{gain}|"
                                )?;
                            }
                            if mode == "main" {
                                rec.push(Record {
                                    a,
                                    s: si,
                                    t,
                                    curve,
                                    cut,
                                    outer: outer as f64 * 100. / 18.,
                                    cost: mcost,
                                    old,
                                    lost,
                                    gain,
                                    bytes,
                                    peak: mem,
                                    wall,
                                });
                            }
                        }
                    }
                }
            }
            writeln!(
                md,
                "\n## {split} · {budget}\n\n|组|T1|T2|T3|T4|T5（101 / 211 / 307）|T5 均值 ± SD|95% CI|T5 外推|T5 步数|成本 M|旧题丢失 / 原对|新增|\n|---|---|---|---|---|---|---|---|---|---|---|---|---|"
            )?;
            for a in 0..7 {
                let samples = |b| {
                    (0..3)
                        .map(|s| aggregate(&rec, b, Some(s), Some(5), |r| r.curve[r.cut]))
                        .collect::<Vec<_>>()
                };
                let v = samples(a);
                let mu = mean(&v);
                let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 2.).sqrt();
                let d = 4.30265273 * sd / 3f64.sqrt();
                let task = |t| aggregate(&rec, a, None, Some(t), |r| r.curve[r.cut]);
                let sum = |f: fn(&Record) -> usize| {
                    rec.iter()
                        .filter(|r| r.a == a && r.t == 5)
                        .map(f)
                        .sum::<usize>()
                };
                writeln!(
                    md,
                    "|{}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2} / {:.2} / {:.2}|{mu:.2} ± {sd:.2}|[{:.2}, {:.2}]|{:.2}|{:.1}|{:.3}|{} / {}|{}|",
                    NAMES[a],
                    task(1),
                    task(2),
                    task(3),
                    task(4),
                    v[0],
                    v[1],
                    v[2],
                    mu - d,
                    mu + d,
                    aggregate(&rec, a, None, Some(5), |r| r.outer),
                    sum(|r| r.cut) as f64 / 3.,
                    aggregate(&rec, a, None, Some(5), |r| r.cost),
                    sum(|r| r.lost),
                    sum(|r| r.old),
                    sum(|r| r.gain)
                )?;
                if split == "test" && a != 5 {
                    let diff: Vec<_> = samples(5).iter().zip(v).map(|(x, y)| x - y).collect();
                    let mut rng = SplitMix64::new(190701);
                    let mut boot: Vec<_> = (0..cfg.boot)
                        .map(|_| {
                            (0..3)
                                .map(|_| diff[(rng.next_u64() % 3) as usize])
                                .sum::<f64>()
                                / 3.
                        })
                        .collect();
                    boot.sort_by(f64::total_cmp);
                    let p = (0..8)
                        .filter(|mask| {
                            (0..3)
                                .map(|j| {
                                    if mask & (1 << j) == 0 {
                                        diff[j]
                                    } else {
                                        -diff[j]
                                    }
                                })
                                .sum::<f64>()
                                .abs()
                                + 1e-10
                                >= mean(&diff).abs() * 3.
                        })
                        .count() as f64
                        / 8.;
                    comparisons.push((
                        comp,
                        a,
                        mean(&diff),
                        boot[cfg.boot / 40],
                        boot[cfg.boot * 39 / 40 - 1],
                        p,
                    ));
                }
            }
            let name = format!("{split}-{budget}.svg");
            put(format!("{out}/{name}"), lineplot(&rec, comp).as_bytes());
            writeln!(
                md,
                "\n![曲线]({name})\n\n|组|最大状态 B|峰值 B|平均进程秒|\n|---|---|---|---|"
            )?;
            for a in 0..7 {
                let g = rec.iter().filter(|r| r.a == a);
                writeln!(
                    md,
                    "|{}|{}|{}|{:.4}|",
                    NAMES[a],
                    g.clone().map(|r| r.bytes).max().unwrap(),
                    g.map(|r| r.peak).max().unwrap(),
                    aggregate(&rec, a, None, None, |r| r.wall)
                )?;
            }
        }
    }
    writeln!(
        md,
        "\n## 配对比较\n\n|预算|F 减对照|差值|95% 配对 bootstrap|精确 p|Holm p|\n|---|---|---:|---|---:|---:|"
    )?;
    comparisons.sort_by(|a, b| a.5.total_cmp(&b.5));
    let mut adj: f64 = 0.;
    for (i, (comp, a, m, l, h, p)) in comparisons.iter().enumerate() {
        adj = adj.max(*p * (comparisons.len() - i) as f64).min(1.);
        writeln!(
            md,
            "|{}|{}|{m:.2}|[{l:.2}, {h:.2}]|{p:.3}|{adj:.3}|",
            if *comp { "计算" } else { "反馈" },
            NAMES[*a]
        )?;
    }
    md.push_str(&ab);
    writeln!(
        md,
        "\n共 {num} 条预测，含前缀、复测、验证、消融。— 表示未达到或未经历。三个种子精确双侧最小 p 为 0.25。曲线在预算耗尽后持平。零方差不代表确定性。"
    )?;
    for (k, v) in [
        ("REPORT.md", md),
        ("by_seed.csv", table),
        ("resources.csv", costs),
        ("curves.csv", curves),
        ("failures.csv", failures),
    ] {
        put(format!("{out}/{k}"), v.as_bytes());
    }
    Ok(())
}
