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
fn arr(x: &Value) -> &Vec<Value> {
    x.as_array().unwrap()
}
struct Rec {
    split: String,
    b: String,
    a: String,
    s: u64,
    j: usize,
    curve: Vec<usize>,
    stat: [usize; 20],
    cost: f64,
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let [root, pred, out] = &args[1..] else {
        panic!()
    };
    fs::create_dir(out)?;
    let cfg = config();
    let mut records = vec![];
    let mut curves = String::from(
        "run,case,step,old,correct,known,known_correct,unknown,unknown_correct,abstained,raw_hit,graph,bypass_hit,cost,sha\n",
    );
    let mut fail =
        String::from("run,case,step,old,id,x,z,y,expect_unknown,p,unknown,graph,raw,inst\n");
    let mut table = String::from(
        "run,case,cut,hit,known,known_hit,unknown,unknown_hit,abstain,forced_hit,graph,bypass_hit,outer,search,accepted,rejected,import6,old_correct,lost,regained,irrelevant_changed,ignored,discriminating_step,first90,inst,hit_per_M\n",
    );
    let mut resources = String::from(
        "run,case,params,maxbytes,external,units,edges,nodes,graph_edges,active_nodes,grad,rls,search,inst,overshoot,cycles,ns,billed,peak_run,wall_run,peak_eval,max_query_inst\n",
    );
    let mut files = fs::read_dir(root)?
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    files.sort();
    assert_eq!(files.len(), 546);
    let mut n = 0;
    let mut snaps = 0;
    for name in files {
        let flds: Vec<_> = name.split('-').collect();
        let [split, seed, arm, b, mode, _] = flds[..] else {
            panic!()
        };
        let a = if mode == "main" { arm } else { mode };
        let seed = seed.parse()?;
        let cases = cases(split, seed);
        let mut old: Vec<Task> =
            serde_json::from_slice(&fs::read(format!("../round2/data/{seed}-{split}.json"))?)?;
        old.push(cases[1].task.clone());
        let log = read(format!("{root}/{name}/log.json"));
        let scores = read(format!("{pred}/{name}.json"));
        for st in arr(&log["stages"]) {
            let j = u(&st["case"]) as usize;
            let k = &cases[j];
            let rows = arr(&st["rows"]);
            let cut = rows.len() - 1;
            snaps += rows.len();
            let last = &rows[cut];
            let mut v = [0usize; 20];
            let mut sums = [0u64; 4];
            let mut pool: Vec<_> = (0..13).collect();
            let mut unrelated = 0;
            let cap = if b == "compute" {
                cfg.compute
            } else {
                assert_eq!(cut, 13);
                cfg.feedback
            };
            for (i, r) in rows.iter().enumerate() {
                assert_eq!(u(&r["spent"]), sums[0]);
                assert!(u(&r["bytes"]) <= cfg.storage as u64);
                let e = &r["next"];
                if e.is_null() {
                    assert_eq!(i, 13);
                    continue;
                }
                let ix = u(&e["choice"]) as usize;
                if i < 8 {
                    assert_eq!(ix, 0)
                }
                let id = pool.remove(ix);
                assert_eq!(e["id"], id);
                assert_eq!(e["row"], serde_json::json!(k.task.inputs[id]));
                let ok = sums[0] + u(&e["cost"]) <= cap;
                assert_eq!(e["ok"], ok);
                if !ok {
                    assert_eq!(i, cut);
                    continue;
                }
                for (h, key) in ["cost", "cycles", "ns", "energy"].iter().enumerate() {
                    sums[h] += u(&e[key]);
                }
                if j >= 3 {
                    if k.channels[id] == 6 {
                        unrelated = i + 1
                    } else if k.task.inputs[id][0] != k.task.inputs[id][1] {
                        v[19] = i + 1;
                    }
                }
                let ev = &e["event"];
                v[10] += (!ev["search"].is_null()) as usize;
                v[11] += (ev["accepted"] == true) as usize;
                v[12] += (ev["rejected"] == true
                    || ev["consistent"] == false
                    || ev["revoked"] == true) as usize;
                if j == 2
                    && let Some(imports) = ev["imports"].as_array()
                {
                    v[13] += imports
                        .iter()
                        .filter(|x| ev["prior_channels"][u(x) as usize] == 5)
                        .count();
                }
            }
            let mut curve = vec![];
            let mut correct = [[false; 24]; 6];
            let mut prior = vec![None; 24];
            let mut peak = 0;
            let mut maxinst = 0;
            for z in arr(&scores).iter().filter(|z| z["case"] == j) {
                let i = u(&z["i"]) as usize;
                let idx = u(&z["old"]) as usize;
                assert_eq!(z["sha"], rows[i]["sha"]);
                let ts = if idx == 0 { &k.task } else { &old[idx - 1] };
                let mut h = [0usize; 10];
                assert_eq!(arr(&z["v"]).len(), 24);
                for (l, p) in arr(&z["v"]).iter().enumerate() {
                    n += 1;
                    let [x, w, y] = ts.tests[l];
                    let inst = u(&p[4]);
                    peak = peak.max(u(&p[8]));
                    maxinst = maxinst.max(inst);
                    let unknown = j >= 3 && x != w && (v[19] == 0 || i < v[19]);
                    let refuse = p[2] == true;
                    let raw = f(&p[0]).round();
                    let hit =
                        inst <= cfg.inference && if unknown { refuse } else { !refuse && raw == y };
                    let flags = [
                        hit,
                        !unknown,
                        hit && !unknown,
                        unknown,
                        hit && unknown,
                        refuse,
                        raw == y,
                        p[1] == true,
                        f(&p[3]).round() == y,
                        l >= 6 && hit,
                    ];
                    for (m, flag) in flags.into_iter().enumerate() {
                        h[m] += flag as usize
                    }
                    if idx == 0 {
                        let reply = if refuse { None } else { Some(raw) };
                        if i == unrelated && i > 0 {
                            v[17] += (reply != prior[l]) as usize;
                        }
                        prior[l] = reply;
                        if j == 5 && i == cut && v[19] > 0 && x != w && reply == Some(x) {
                            v[18] += 1
                        }
                    } else if i == 0 {
                        correct[idx - 1][l] = hit;
                    } else {
                        let prev = correct[idx - 1][l];
                        v[14] += prev as usize;
                        v[15] += (prev && !hit) as usize;
                        v[16] += (!prev && hit) as usize;
                    }
                    if !hit {
                        writeln!(
                            fail,
                            "{name},{j},{i},{idx},{l},{x},{w},{y},{unknown},{},{refuse},{},{},{inst}",
                            p[0], p[1], p[3]
                        )?;
                    }
                }
                if idx == 0 {
                    assert_eq!(curve.len(), i);
                    curve.push(h[0]);
                    v[..10].copy_from_slice(&h);
                }
                writeln!(
                    curves,
                    "{name},{j},{i},{idx},{},{},{}",
                    h[..9]
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(","),
                    rows[i]["spent"],
                    z["sha"].as_str().unwrap()
                )?;
            }
            assert_eq!(curve.len(), cut + 1);
            let first = curve
                .iter()
                .position(|&h| h as f64 >= 24. * cfg.target)
                .map_or("NA".to_string(), |i| i.to_string());
            let cost = sums[0] as f64 / 1e6;
            writeln!(
                table,
                "{name},{j},{cut},{},{first},{},{:.4}",
                v.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
                sums[0],
                v[0] as f64 / cost
            )?;
            let params = match arm {
                "E" | "F" => 8478,
                "G" => 0,
                _ => 8475,
            };
            let grad = cut
                * match arm {
                    "A" => 1,
                    "C" => 3,
                    _ => 0,
                };
            let rls = cut
                * match arm {
                    "E" | "F" => 1,
                    "G" => 3,
                    _ => 0,
                };
            let info = &last["info"];
            let counts = arr(&info[0])
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join(",");
            writeln!(
                resources,
                "{name},{j},{params},{},{},{counts},{grad},{rls},{},{},{},{},{},{},{},{},{peak},{maxinst}",
                rows.iter().map(|r| u(&r["bytes"])).max().unwrap(),
                info[1],
                v[10],
                sums[0],
                last["next"]["cost"].as_u64().unwrap_or(0),
                sums[1],
                sums[2],
                sums[3],
                log["meter"][2],
                log["wall"]
            )?;
            let label = if arm == "D" && matches!(mode, "random" | "fixed") {
                format!("D-{mode}")
            } else {
                a.to_string()
            };
            records.push(Rec {
                split: split.into(),
                b: b.into(),
                a: label,
                s: seed,
                j,
                curve,
                stat: v,
                cost,
            });
        }
    }
    let mut comparisons = vec![];
    let mut md = format!(
        "# CRA-UCB V1 第三轮开发结果\n\n共 {snaps} 个前缀快照，{n} 条预测（含复测）。T6 分母每列 72。T7 三种环境共 216，未知和已知的分母依实际获得的证据变化。M 为平均每阶段适应指令百万数。\n"
    );
    let names = [
        "A", "B", "C", "D", "E", "F", "G", "static", "blocked", "given", "wrong", "isolated",
        "residual", "tree", "witness", "probe", "fixed", "random", "D-fixed", "D-random",
    ];
    for split in ["test", "val"] {
        for b in ["feedback", "compute"] {
            let get = |a: &str, j: usize| {
                records
                    .iter()
                    .filter(|r| r.split == split && r.b == b && r.a == a && r.j == j)
                    .collect::<Vec<_>>()
            };
            writeln!(
                md,
                "\n## {split} · {b}\n\n|组|低阶搜索|四次正确|外推 /54|旁路正确|搜索 / 通过|旧题丢失 / 原对|四次 M|五次正确|引用四次|五次 M|\n|---|---|---|---|---|---|---|---|---|---|---|"
            )?;
            for a in names {
                let sum = |j, k| get(a, j).iter().map(|r| r.stat[k]).sum::<usize>();
                let cost = |j| get(a, j).iter().map(|r| r.cost).sum::<f64>() / 3.;
                if get(a, 1).is_empty() {
                    continue;
                }
                let easy = if get(a, 0).is_empty() {
                    "—".to_string()
                } else {
                    sum(0, 10).to_string()
                };
                writeln!(
                    md,
                    "|{a}|{easy}|{}|{}|{}|{} / {}|{} / {}|{:.3}|{}|{}|{:.3}|",
                    sum(1, 0),
                    sum(1, 9),
                    sum(1, 8),
                    sum(1, 10),
                    sum(1, 11),
                    sum(1, 15),
                    sum(1, 14),
                    cost(1),
                    sum(2, 0),
                    sum(2, 13),
                    cost(2)
                )?;
            }
            writeln!(
                md,
                "\n|组|T7 决策|未知识别|可知答对|强制作答命中|证据到达次数 /6|命中时平均步|干扰改变决策|反例后仍答 x|平均 M|\n|---|---|---|---|---|---|---|---|---|"
            )?;
            for a in names {
                let v: Vec<_> = (3..6).flat_map(|j| get(a, j)).collect();
                if v.is_empty() {
                    continue;
                }
                assert_eq!(v.len(), 9);
                let sum = |k| v.iter().map(|r| r.stat[k]).sum::<usize>();
                let d = v.iter().filter(|r| r.stat[19] > 0).count();
                let step = if d > 0 {
                    format!("{:.2}", sum(19) as f64 / d as f64)
                } else {
                    "—".to_string()
                };
                writeln!(
                    md,
                    "|{a}|{}|{} / {}|{} / {}|{}|{d}|{step}|{}|{}|{:.3}|",
                    sum(0),
                    sum(4),
                    sum(3),
                    sum(2),
                    sum(1),
                    sum(6),
                    sum(17),
                    sum(18),
                    v.iter().map(|r| r.cost).sum::<f64>() / 9.
                )?;
            }
            for task in [6, 7] {
                let ids = if task == 6 { 1..2 } else { 3..6 };
                let samples = |a: &str| {
                    cfg.seeds
                        .iter()
                        .map(|&s| {
                            ids.clone()
                                .flat_map(|j| get(a, j))
                                .filter(|r| r.s == s)
                                .map(|r| r.stat[0] as f64 * 100. / 24.)
                                .sum::<f64>()
                                / ids.len() as f64
                        })
                        .collect::<Vec<_>>()
                };
                writeln!(
                    md,
                    "\n|T{task} %|101|211|307|均值 ± SD|95% t CI|\n|---|---|---|---|---|---|"
                )?;
                for a in &names[..8] {
                    let v = samples(a);
                    let mu = mean(&v);
                    let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 2.).sqrt();
                    let w = 4.30265 * sd / 3f64.sqrt();
                    writeln!(
                        md,
                        "|{a}|{:.2}|{:.2}|{:.2}|{mu:.2} ± {sd:.2}|[{:.2}, {:.2}]|",
                        v[0],
                        v[1],
                        v[2],
                        mu - w,
                        mu + w
                    )?;
                    if *a != "F" && split == "test" {
                        let diff: Vec<_> = samples("F").iter().zip(v).map(|(x, y)| x - y).collect();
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
                            format!("T{task} {b}"),
                            a,
                            mean(&diff),
                            boot[cfg.boot / 40],
                            boot[cfg.boot * 39 / 40 - 1],
                            p,
                        ));
                    }
                }
            }
            let mut svg = String::from(
                "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1240 1140' width='1240' height='1140'><rect width='100%' height='100%' fill='#fafcff'/><g font-family='sans-serif' font-size='13' fill='#10243c'>",
            );
            for (j, label) in [
                "Easy",
                "T6 · quartic",
                "T6 · transfer",
                "T7 · hidden",
                "T7 · left",
                "T7 · right",
            ]
            .iter()
            .enumerate()
            {
                let x = 115 + 184 * j;
                write!(svg, "<text x='{x}' y='23'>{label}</text>")?;
                for (i, a) in names.iter().enumerate() {
                    let y = 48 + 53 * i;
                    if j == 0 {
                        write!(svg, "<text x='10' y='{}'>{a}</text>", y + 20)?;
                    }
                    let v = get(a, j);
                    if v.is_empty() {
                        continue;
                    }
                    let mut pts = String::new();
                    for step in 0..14 {
                        let mu = v
                            .iter()
                            .map(|r| r.curve[step.min(r.curve.len() - 1)] as f64)
                            .sum::<f64>()
                            / 3.;
                        write!(pts, "{},{} ", x + step * 12, y as f64 + 36. - mu * 1.5)?;
                    }
                    write!(
                        svg,
                        "<rect x='{x}' y='{y}' width='156' height='36' fill='#e2edf5'/><polyline points='{pts}' fill='none' stroke='{}' stroke-width='2'/>",
                        if *a == "F" { "#d04b24" } else { "#007680" }
                    )?;
                }
            }
            svg.push_str("<text x='110' y='1120'>0–13 feedback steps · bottom 0%, top 100% · hold at cap · blank = not run</text></g></svg>");
            put(format!("{out}/{split}-{b}.svg"), svg.as_bytes());
            writeln!(md, "\n![学习曲线]({split}-{b}.svg)")?;
        }
    }
    assert_eq!(comparisons.len(), 28);
    comparisons.sort_by(|a, b| a.5.total_cmp(&b.5));
    writeln!(
        md,
        "\n## 配对统计\n\n|任务|F 减对照|百分点|配对 bootstrap 95%|双侧精确 p|Holm p|\n|---|---|---|---|---|---|"
    )?;
    let mut adj = 0f64;
    for (i, (t, a, d, l, h, p)) in comparisons.iter().enumerate() {
        adj = adj.max(*p * (28 - i) as f64).min(1.);
        writeln!(md, "|{t}|{a}|{d:.2}|[{l:.2}, {h:.2}]|{p:.3}|{adj:.3}|")?;
    }
    for (k, x) in [
        ("REPORT.md", md),
        ("by_seed.csv", table),
        ("curves.csv", curves),
        ("failures.csv", fail),
        ("resources.csv", resources),
    ] {
        put(format!("{out}/{k}"), x.as_bytes())
    }
    Ok(())
}
