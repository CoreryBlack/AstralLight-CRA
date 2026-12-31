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
    inst: Vec<u64>,
    outer: Vec<f64>,
    mae: Vec<f64>,
    peak: u64,
    bytes: u64,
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
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="480" viewBox="0 0 1120 480"><rect width="100%" height="100%" fill="#f5f8fc"/><g font-family="sans-serif" font-size="14" fill="#17283c">"##,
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
    for t in 1..=3 {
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
        "<text x='560' y='460' text-anchor='middle'>{}</text></g></svg>",
        if compute {
            "Feedback count · held at last affordable checkpoint"
        } else {
            "Feedback count · three-seed mean"
        }
    )
    .unwrap();
    svg
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let base = &args[1];
    let out = &args[2];
    fs::create_dir(out)?;
    let cfg = config();
    assert_eq!(cfg.seeds.len(), 3);
    let mut md = String::from(
        "# CRA-UCB V1 · 第一轮开发报告\n\n仅 T1–T3。单位为独立个体，n = 3。每个个体每家族 24 题，6 题在观测范围内，18 题外推。准确率、标准差、置信区间以百分点表示。Oracle 用独立幂展开核对，单列为 100% 理论上限。\n\n",
    );
    let mut costs = String::from(
        "split,seed,family,arm,mode,feedback,params,pretrain_inst,adapt_inst,select_inst,predict_inst,update_inst,cycles,billed_energy_raw,adapt_ns,infer_inst24,infer_ns24,grad,rls,search,search_work,accepted,revoked,external_payload_B,persistent_B,units,contacts,nodes,edges,active_nodes,graph_calls,peak_worker_B,worker_sec,accuracy_percent_per_Minst\n",
    );
    let mut curves = String::from(
        "split,seed,task,arm,feedback,inst,correct,n,extrapolation_correct,mae,graph_calls,checkpoint\n",
    );
    let mut fail = String::from(
        "split,seed,task,arm,feedback,input,y,prediction,over_cap,route_graph,checkpoint\n",
    );
    let mut table =
        String::from("split,seed,task,arm,mode,steps,acc,extrapolation,mae,first90,mean_curve\n");
    let mut comparisons = vec![];
    for split in ["test", "val"] {
        let mut rec = vec![];
        let mut diagnostic = [0; 3];
        let mut graph = [0; 4];
        for (si, &s) in cfg.seeds.iter().enumerate() {
            for t in 1..=3 {
                let ep = &load(s, t, split)[0];
                for (a, id) in ARMS.chars().enumerate() {
                    let dir = format!("{base}/{s}-{t}-{id}");
                    let train = read(format!("{dir}/train.json"));
                    let logs = read(format!("{dir}/{split}.json"));
                    let meta = read(format!("{dir}/resource.json"));
                    let p = read(format!("{base}/predictions/{s}-{t}-{id}-{split}.json"));
                    let mut r = Record {
                        a,
                        s: si,
                        t,
                        curve: vec![],
                        cut: 0,
                        inst: vec![],
                        outer: vec![],
                        mae: vec![],
                        peak: u(&meta["meter"][2]),
                        bytes: 0,
                        wall: f(&meta["seconds"]),
                    };
                    for i in 0..=13 {
                        let step = if i == 0 {
                            0
                        } else {
                            u(&logs[i - 1]["cumulative"])
                        };
                        let cp = if i == 0 {
                            &train["prepared"]
                        } else {
                            &logs[i - 1]["snapshot"]
                        };
                        assert_eq!(cp["sha"], p[i]["sha"]);
                        r.bytes = r.bytes.max(u(&cp["bytes"]));
                        if step <= cfg.compute {
                            r.cut = i;
                        }
                        r.inst.push(step);
                        let mut ok = 0;
                        let mut ext = 0;
                        let mut err = 0.;
                        let mut calls = 0;
                        for (j, &[x, y]) in ep.tests.iter().enumerate() {
                            let z = &p[i]["rows"][j];
                            let v = f(&z["p"]);
                            assert_eq!((x, y), (f(&z["x"]), f(&z["y"])));
                            let graph_used = z["route"]["graph"] == true;
                            if graph_used {
                                calls += 1;
                            }
                            let over = u(&z["inst"]) > cfg.inference || step > cfg.feedback;
                            if !over && v.round() == y {
                                ok += 1;
                                if j >= 6 {
                                    ext += 1;
                                }
                            } else {
                                writeln!(
                                    fail,
                                    "{split},{s},{t},{id},{i},{x},{y},{v},{over},{graph_used},{}",
                                    cp["sha"]
                                )?;
                            }
                            err += (v - y).abs();
                            if i == 13 && id == 'G' {
                                for (k, pred) in
                                    [f(&z["route"][0]), f(&z["route"][1]), v].iter().enumerate()
                                {
                                    diagnostic[k] += usize::from(pred.round() == y);
                                }
                            }
                        }
                        r.curve.push(100. * ok as f64 / 24.);
                        r.outer.push(100. * ext as f64 / 18.);
                        r.mae.push(err / 24.);
                        writeln!(
                            curves,
                            "{split},{s},{t},{id},{i},{step},{ok},24,{ext},{},{calls},{}",
                            err / 24.,
                            cp["sha"]
                        )?;
                    }
                    for (mode, k) in [("feedback", 13), ("compute", r.cut)] {
                        let cp = if k == 0 {
                            &train["prepared"]
                        } else {
                            &logs[k - 1]["snapshot"]
                        };
                        let sum = |f: fn(&Value) -> u64| {
                            logs.as_array().unwrap()[..k].iter().map(f).sum::<u64>()
                        };
                        let infer = |key: &str| {
                            p[k]["rows"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|v| u(&v[key]))
                                .sum::<u64>()
                        };
                        let calls = p[k]["rows"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter(|v| v["route"]["graph"] == true)
                            .count();
                        let search = sum(|v| (!v["detail"]["search"].is_null()) as u64);
                        let accepted = sum(|v| (v["detail"]["accepted"] == true) as u64);
                        if id == 'F' && k == 13 && mode == "feedback" {
                            graph[0] += search;
                            graph[1] += accepted;
                            graph[2] += calls as u64;
                            graph[3] += sum(|v| (v["detail"]["rejected"] == true) as u64);
                        }
                        let params = match id {
                            'E' | 'F' => 8478,
                            'G' => 0,
                            _ => 8475,
                        };
                        let mut row = vec![
                            u(&train["total"]),
                            r.inst[k],
                            sum(|v| u(&v["select"][0])),
                            sum(|v| u(&v["predict"][0])),
                            sum(|v| u(&v["update"][0])),
                            sum(|v| u(&v["cost"][1])),
                            sum(|v| u(&v["cost"][2])),
                            sum(|v| u(&v["cost"][3])),
                            infer("inst"),
                            infer("ns"),
                            sum(|v| u(&v["grad"])),
                            sum(|v| u(&v["rls"])),
                            search,
                            sum(|v| v["detail"]["search"]["work"].as_u64().unwrap_or(0)),
                            accepted,
                            sum(|v| (v["detail"]["revoked"] == true) as u64),
                            u(&cp["external"]),
                            u(&cp["bytes"]),
                        ];
                        row.extend(cp["counts"].as_array().unwrap().iter().map(u));
                        writeln!(
                            costs,
                            "{split},{s},{t},{id},{mode},{k},{params},{},{calls},{},{},{}",
                            row.iter().map(u64::to_string).collect::<Vec<_>>().join(","),
                            r.peak,
                            r.wall,
                            r.curve[k] * 1e6 / r.inst[k].max(1) as f64
                        )?;
                        let hit = r.curve[..=k]
                            .iter()
                            .position(|&z| z >= cfg.target * 100.)
                            .map(|h| h.to_string())
                            .unwrap_or("NA".into());
                        writeln!(
                            table,
                            "{split},{s},{t},{id},{mode},{k},{},{},{},{hit},{}",
                            r.curve[k],
                            r.outer[k],
                            r.mae[k],
                            mean(&r.curve[..=k])
                        )?;
                    }
                    rec.push(r);
                }
            }
        }
        writeln!(
            md,
            "## {}\n\nG 的一、二、三阶诊断命中分别为 {}、{}、{}，分母 216。F 共启动 {} 次结构搜索，{} 次通过新观测验收，{} 次收到新反例后拒绝。终点实际图调用 {}/216。未生成和未通过筛选的搜索不计为反例拒绝。\n",
            if split == "test" { "盲测" } else { "验证" },
            diagnostic[0],
            diagnostic[1],
            diagnostic[2],
            graph[0],
            graph[1],
            graph[3],
            graph[2]
        )?;
        for comp in [false, true] {
            let k = |r: &Record| if comp { r.cut } else { 13 };
            let acc = |r: &Record| r.curve[k(r)];
            let samples = |a| {
                (0..3)
                    .map(|i| aggregate(&rec, a, Some(i), None, acc))
                    .collect::<Vec<_>>()
            };
            writeln!(
                md,
                "### {}\n\n|模型|101|211|307|均值 ± SD|95% t 区间|T1|T2|T3|外推|MAE|平均反馈|达到90%次数与平均步数|曲线均值|适应百万指令|\n|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                if comp { "等计算上限" } else { "等反馈" }
            )?;
            for a in 0..7 {
                let v = samples(a);
                let mu = mean(&v);
                let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 2.).sqrt();
                let d = 4.30265273 * sd / 3f64.sqrt();
                let avg = |fun: &dyn Fn(&Record) -> f64| aggregate(&rec, a, None, None, fun);
                let task = |t| aggregate(&rec, a, None, Some(t), acc);
                let hits: Vec<_> = rec
                    .iter()
                    .filter(|r| r.a == a)
                    .filter_map(|r| {
                        r.curve[..=k(r)]
                            .iter()
                            .position(|&x| x >= cfg.target * 100.)
                            .map(|x| x as f64)
                    })
                    .collect();
                let sample = if hits.is_empty() {
                    "0/9 · —".to_owned()
                } else {
                    format!("{}/9 · {:.1}", hits.len(), mean(&hits))
                };
                writeln!(
                    md,
                    "|{}|{:.2}|{:.2}|{:.2}|{mu:.2} ± {sd:.2}|[{:.2}, {:.2}]|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}|{:.1}|{sample}|{:.2}|{:.3}|",
                    NAMES[a],
                    v[0],
                    v[1],
                    v[2],
                    mu - d,
                    mu + d,
                    task(1),
                    task(2),
                    task(3),
                    avg(&|r| r.outer[k(r)]),
                    avg(&|r| r.mae[k(r)]),
                    avg(&|r| k(r) as f64),
                    avg(&|r| mean(&r.curve[..=k(r)])),
                    avg(&|r| r.inst[k(r)] as f64 / 1e6)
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
            let name = format!("{split}-{}.svg", if comp { "compute" } else { "feedback" });
            put(format!("{out}/{name}"), lineplot(&rec, comp).as_bytes());
            writeln!(md, "\n![学习曲线]({name})\n")?;
        }
        if split == "test" {
            writeln!(
                md,
                "### 资源审计\n\n|组|最大适应快照 B|进程峰值 B|平均进程秒数|\n|---|---:|---:|---:|"
            )?;
            for a in 0..7 {
                let mut group = rec.iter().filter(|r| r.a == a);
                writeln!(
                    md,
                    "|{}|{}|{}|{:.4}|",
                    NAMES[a],
                    group.clone().map(|r| r.bytes).max().unwrap(),
                    group.by_ref().map(|r| r.peak).max().unwrap(),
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
    md.push_str("\n精确检验以三个配对种子整体翻转符号，最小双侧 p 为 0.25。t 区间未裁剪，零方差与退化区间不代表确定性。计算曲线到达预算后保持最后可用检查点。曲线重合时见 curves.csv。资源表进程时间含两次分割、检查点与日志 I/O，B/C/D 共享的预训练成本单列在 resources.csv。billed_energy 为系统原始计数，未转换为焦耳。\n");
    for (name, data) in [
        ("REPORT.md", md),
        ("resources.csv", costs),
        ("curves.csv", curves),
        ("failures.csv", fail),
        ("by_seed.csv", table),
    ] {
        put(format!("{out}/{name}"), data.as_bytes());
    }
    Ok(())
}
