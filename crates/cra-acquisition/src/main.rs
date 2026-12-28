#![forbid(unsafe_code)]
//! Operational entry point. No command in this binary can update model weights.
use anyhow::{Context, Result, bail, ensure};
use cra_acquisition::control::paths::{self, inquiry};
use cra_acquisition::{
    Archive, Equation, Executor, SNAPSHOT, Strategy, World, control,
    discovery::{
        self, Library, Policy, operations, representation,
        strategy::{self as strategies, Book},
    },
    protocol::{self, Protocol},
};
use serde_json::{Value, json};
use std::{env, path::Path};

const HELP: &str = r#"cra-acquisition — Rust 有限数学体系，默认零参数更新
  inspect WORLD SEED BUDGET POLICY NEW_FILE [PRIOR_FILE] [MODE]
  reconstruct WORLD SEED BUDGET NEW_FILE [PRIOR_FILE] [MODE]
  infer FILE WORLD STATE WORD [CLAIM]
  laws FILE WORLD
  prove FILE WORLD LEFT RIGHT
  score FILE WORLD SEED [MODE]
  pair SEED_A SEED_B BUDGET POLICY
  frozen SEED_A SEED_B BUDGET POLICY CHECKPOINT
  fixture
  control-cycle NEW_MEMORY
  control-solve MEMORY KEY EXPRESSION
  control-revise MEMORY KEY WORLD NEW_MEMORY
  control-rollback MEMORY KEY NEW_MEMORY
  control-fixture
  revision-fixture V8_DIR
  revision-cycle V8_DIR NEW_BOOK
  revision-apply V8_DIR BOOK WORLD EXPR
  inquiry-fixture
  inquiry-study WORLD NEW_FILE [METHODS_FROM]
  inquiry-predict FILE EXPR
  path-fixture
  path-audit MEMORY KEY WORLD
  path-study WORLD NEW_FILE
  path-solve FILE EXPR
  transfer-fixture
  discover KIND SEED BUDGET POLICY NEW_FILE [PRIOR_FILE]
  recall FILE CHAPTER STATE OP,OP,...
  discovery-score FILE CHAPTER KIND SEED
  discovery-fixture
  strategy-cycle NEW_BOOK [PRIOR_BOOK]
  strategy-apply BOOK FAMILY SEED BUDGET NEW_CONCEPTS
  strategy-study BOOK KIND SEED BUDGET NEW_CONCEPTS [PRIOR_CONCEPTS]
  strategy-audit BOOK
  strategy-rollback BOOK NEW_BOOK
  strategy-fixture
  operation-cycle BOOK NEW_OPERATIONS [mixed|skew|joint|once]
  operation-audit BOOK OPERATIONS
  operation-apply BOOK OPERATIONS FAMILY SEED BUDGET NEW_CONCEPTS
  operation-revoke OPERATIONS NEW_OPERATIONS
  operation-fixture
  representation-cycle FAMILY NEW_MODEL [PREVIOUS_MODEL]
  representation-audit MODEL [PREVIOUS_MODEL]
  representation-apply MODEL FAMILY SEED BUDGET NEW_MEMORY [MEMORY]
  representation-recall MEMORY CHAPTER INPUT
  representation-revoke MODEL NEW_MODEL
  representation-fixture

表示实验使用 loom、turn、veil、drift、trap、plain 或 noise。每课一个符号，最多 48 问。

操作实验额外支持 weave、skew 和 trap。撤销生成新文件，保留原始证据。

策略实验的 FAMILY 为 mixed、shift、single 或 exception。策略库和概念库分别存放。

discover 使用独立的概念库文件。KIND 可选 source、transfer、nested、isolated、shift、hidden、triple。
该组夹具每次最多可问 144 题，POLICY 可选 active、roots、raw 或 random=整数种子。
CHAPTER 从 0 开始。OP 是逗号分隔的十进制符号编号。recall 只读概念库。

WORLD 取 0 或 1。STATE 取 0..63。WORD 用 0 到 4 的连续数字表示 1 到 8 个符号。
CHECKPOINT 使用相同配置的 Rust 检查点。init=整数种子仅用于未训练的联通性检查。
CLAIM 以逗号分隔每行的结论。证明时用 - 代表空词。
V1 的 BUDGET 为 0 到 16。POLICY 为 active 或 random=整数种子。
PRIOR_FILE 用 - 表示空记忆。MODE 可选 base、revised、outside 或 exception。
infer、laws 和 prove 仅加载规则文件，不接收教材、随机种子或判题器。"#;

fn instantiate(world: &str, seed: &str, mode: Option<&String>) -> Result<World> {
    let w = World::new(world.parse()?, seed.parse()?)?;
    match mode.map(String::as_str).unwrap_or("base") {
        "base" => Ok(w),
        "revised" => Ok(w.revised()),
        "outside" => Ok(w.nonlocal()),
        "exception" => Ok(w.hidden_exception()),
        _ => bail!("unknown intervention"),
    }
}
fn strategy(s: &str) -> Result<Strategy> {
    if s == "active" {
        return Ok(Strategy::Disagreement);
    }
    Ok(Strategy::Random(
        s.strip_prefix("random=")
            .context("expected active or random=N")?
            .parse()?,
    ))
}
fn word(s: &str) -> Result<Vec<u8>> {
    if s == "-" {
        return Ok(vec![]);
    }
    ensure!(
        (1..=8).contains(&s.len()) && s.bytes().all(|v| (b'0'..=b'4').contains(&v)),
        "bad word"
    );
    Ok(s.bytes().map(|c| c - b'0').collect())
}
fn command(args: &[String]) -> Result<Value> {
    let op = args[0].as_str();
    let a = &args[1..];
    match (op, a.len()) {
        ("revision-cycle", 2) => inquiry::revision::publish(Path::new(&a[0]), Path::new(&a[1])),
        ("revision-apply", 4) => inquiry::revision::apply(
            Path::new(&a[0]),
            Path::new(&a[1]),
            &mut inquiry::examiner(&a[2])?,
            &a[3],
        ),
        ("revision-fixture", 1) => inquiry::revision::fixture(Path::new(&a[0])),
        ("inquiry-fixture", 0) => inquiry::fixture(),
        ("inquiry-study", 2..=3) => {
            let prior = a
                .get(2)
                .map(|p| inquiry::Study::load(Path::new(p)))
                .transpose()?;
            let study = inquiry::study(&mut inquiry::examiner(&a[0])?, 256, prior.as_ref())?;
            study.save(Path::new(&a[1]))?;
            Ok(serde_json::to_value(study)?)
        }
        ("inquiry-predict", 2) => Ok(serde_json::to_value(
            inquiry::Study::load(Path::new(&a[0]))?.predict(&a[1])?,
        )?),
        ("path-audit", 3) => Ok(serde_json::to_value(paths::audit(
            &control::Memory::load(Path::new(&a[0]))?,
            &a[1],
            &mut paths::Lab::named(&a[2])?,
            128,
        )?)?),
        ("path-fixture", 0) => paths::fixture(),
        ("path-study", 2) => {
            let lesson = paths::discover(&mut paths::Lab::named(&a[0])?, paths::SEED, 128, true)?;
            lesson.save(paths::SEED, Path::new(&a[1]))?;
            Ok(serde_json::to_value(lesson)?)
        }
        ("path-solve", 2) => Ok(serde_json::to_value(
            paths::Lesson::load(Path::new(&a[0]))?
                .controller()?
                .solve(&a[1])?,
        )?),
        ("control-cycle", 1) => {
            let (m, v) = control::cycle()?;
            m.save(Path::new(&a[0]))?;
            Ok(v)
        }
        ("control-solve", 3) => Ok(serde_json::to_value(
            control::Memory::load(Path::new(&a[0]))?.solve(&a[1], &a[2])?,
        )?),
        ("control-revise", 4) => {
            let mut m = control::Memory::load(Path::new(&a[0]))?;
            let v = control::revise(&mut m, &a[1], &mut control::World::named(&a[2])?)?;
            m.save(Path::new(&a[3]))?;
            Ok(v)
        }
        ("control-rollback", 3) => {
            let mut m = control::Memory::load(Path::new(&a[0]))?;
            m.rollback(&a[1])?;
            m.save(Path::new(&a[2]))?;
            Ok(json!({"restored":true}))
        }
        ("control-fixture", 0) => control::fixture(),
        ("representation-cycle", 2..=3) => {
            let prior = a
                .get(2)
                .map(|p| representation::Archive::load(Path::new(p)))
                .transpose()?;
            let archive = representation::build(prior.as_ref(), &a[0])?;
            archive.save(Path::new(&a[1]))?;
            archive.summary()
        }
        ("representation-audit", 1..=2) => {
            let archive = representation::Archive::load(Path::new(&a[0]))?;
            let prior = a
                .get(1)
                .map(|p| representation::Archive::load(Path::new(p)))
                .transpose()?;
            archive.audit(prior.as_ref())?;
            Ok(json!({"reproduced":true,"review":archive.summary()?}))
        }
        ("representation-revoke", 2) => {
            let mut archive = representation::Archive::load(Path::new(&a[0]))?;
            archive.revoke()?;
            archive.save(Path::new(&a[1]))?;
            archive.summary()
        }
        ("representation-apply", 5..=6) => {
            let archive = representation::Archive::load(Path::new(&a[0]))?;
            let mut memory = a
                .get(5)
                .map(|p| representation::Memory::load(Path::new(p)))
                .transpose()?
                .unwrap_or_default();
            let result =
                representation::run(&archive, &a[1], a[2].parse()?, a[3].parse()?, &mut memory)?;
            memory.save(Path::new(&a[4]))?;
            Ok(result)
        }
        ("representation-recall", 3) => {
            let memory = representation::Memory::load(Path::new(&a[0]))?;
            let (chapter, x) = (a[1].parse()?, a[2].parse()?);
            Ok(
                json!({"symbolic":memory.infer(chapter,x,None)?,"factored":memory.infer(chapter,x,Some(&Executor::frozen()?))?,"reader_sha256":SNAPSHOT}),
            )
        }
        ("representation-fixture", 0) => representation::fixture(),
        ("operation-cycle", 2..=3) => {
            let book = Book::load(Path::new(&a[0]))?;
            let ops = match a.get(2).map(String::as_str).unwrap_or("mixed") {
                "mixed" => operations::cycle(&book)?,
                "skew" => operations::alternate(&book)?,
                "once" => operations::joint_once(&book)?,
                "joint" => operations::joint(&book)?,
                _ => bail!("unknown operation protocol"),
            };
            ops.save(Path::new(&a[1]))?;
            ops.summary()
        }
        ("operation-audit", 2) => {
            let ops = operations::Archive::load(Path::new(&a[1]))?;
            ops.audit(&Book::load(Path::new(&a[0]))?)?;
            Ok(json!({"reproduced":true,"review":ops.summary()?}))
        }
        ("operation-apply", 6) => {
            let book = Book::load(Path::new(&a[0]))?;
            let ops = operations::Archive::load(Path::new(&a[1]))?;
            let (lib, log) = operations::run(&book, &ops, &a[2], a[3].parse()?, a[4].parse()?)?;
            lib.save(Path::new(&a[5]))?;
            Ok(log)
        }
        ("operation-revoke", 2) => {
            let mut ops = operations::Archive::load(Path::new(&a[0]))?;
            ops.revoke()?;
            ops.save(Path::new(&a[1]))?;
            ops.summary()
        }
        ("strategy-cycle", 1..=2) => {
            let mut book = match a.get(1) {
                Some(p) => Book::load(Path::new(p))?,
                None => Book::default(),
            };
            let output = strategies::cycle(&mut book)?;
            book.save(Path::new(&a[0]))?;
            Ok(output)
        }
        ("strategy-apply", 5) => {
            let book = Book::load(Path::new(&a[0]))?;
            let (lib, log) = strategies::apply(&book, &a[1], a[2].parse()?, a[3].parse()?)?;
            lib.save(Path::new(&a[4]))?;
            Ok(log)
        }
        ("strategy-study", 5..=6) => {
            let book = Book::load(Path::new(&a[0]))?;
            let mut memory = match a.get(5) {
                Some(p) => Library::load(Path::new(p))?,
                None => Library::default(),
            };
            let result =
                strategies::study_prior(&book, &mut memory, &a[1], a[2].parse()?, a[3].parse()?)?;
            memory.save(Path::new(&a[4]))?;
            Ok(result)
        }
        ("strategy-audit", 1) => {
            let book = Book::load(Path::new(&a[0]))?;
            book.audit()?;
            Ok(
                json!({"reproduced":true,"cycles":book.cycles(),"reviews":book.reviews(),
                "method":book.current(),"method_sha256":book.current().fingerprint()?}),
            )
        }
        ("strategy-rollback", 2) => {
            let mut book = Book::load(Path::new(&a[0]))?;
            book.rollback()?;
            book.save(Path::new(&a[1]))?;
            Ok(json!({"method":book.current(),"method_sha256":book.current().fingerprint()?}))
        }
        ("operation-fixture", 0) => operations::fixture(),
        ("strategy-fixture", 0) => strategies::fixture(),
        ("discovery-fixture", 0) => discovery::fixture(),
        ("discover", 5..=6) => {
            let mut memory = match a.get(5) {
                Some(p) => Library::load(Path::new(p))?,
                None => Library::default(),
            };
            let policy = match a[3].as_str() {
                "active" => Policy::Active,
                "roots" => Policy::Roots,
                "raw" => Policy::Raw,
                s => Policy::Random(
                    s.strip_prefix("random=")
                        .context("expected active, roots, raw or random=N")?
                        .parse()?,
                ),
            };
            let log = discovery::run(&mut memory, &a[0], a[1].parse()?, a[2].parse()?, policy)?;
            let file = Path::new(&a[4]);
            memory.save(file)?;
            ensure!(Library::load(file)? == memory, "failed concept round trip");
            Ok(
                json!({"optimizer_steps":0,"concepts":memory.concept_count(),"symbols":memory.symbols(log.chapter)?,
                "memory_sha256":memory.fingerprint()?,"journal":log}),
            )
        }
        ("recall", 4) => {
            let memory = Library::load(Path::new(&a[0]))?;
            let chapter = a[1].parse()?;
            let input = a[2].parse()?;
            let path = a[3]
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<u8>, _>>()?;
            Ok(json!({"symbolic":memory.infer(chapter,input,&path,None)?,
                "factored":memory.infer(chapter,input,&path,Some(&Executor::frozen()?))?,
                "memory_sha256":memory.fingerprint()?,"reader_sha256":SNAPSHOT}))
        }
        ("discovery-score", 4) => discovery::score(
            &Library::load(Path::new(&a[0]))?,
            a[1].parse()?,
            &a[2],
            a[3].parse()?,
        ),
        ("fixture", 0) => protocol::fixture(),
        ("transfer-fixture", 0) => cra_acquisition::transfer_fixture(),
        ("reconstruct", 4..=6) | ("inspect", 5..=7) => {
            let position = if op == "inspect" { 4 } else { 3 };
            let scene = instantiate(&a[0], &a[1], a.get(position + 2))?;
            let mut m = match a.get(position + 1).map(String::as_str) {
                None | Some("-") => Archive::default(),
                Some(path) => Archive::load(Path::new(path))?,
            };
            let budget = a[2].parse()?;
            let log = if op == "inspect" {
                m.inspect(&scene, strategy(&a[3])?, budget)?
            } else {
                m.reconstruct(&scene, budget)?
            };
            let file = Path::new(&a[position]);
            m.save(file)?;
            ensure!(Archive::load(file)? == m, "failed memory round trip");
            Ok(
                json!({"memory_sha256":m.fingerprint()?,"archive_bytes":m.encode()?.len(),"optimizer_steps":0,"journal":protocol::summary(&log)?}),
            )
        }
        ("infer", 4..=5) => {
            let m = Archive::load(Path::new(&a[0]))?;
            let w = a[1].parse()?;
            let x = a[2].parse()?;
            let path = word(&a[3])?;
            let check = if let Some(s) = a.get(4) {
                let values = s
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<u8>, _>>()?;
                m.review(w, x, &path, &values)?
            } else {
                None
            };
            let output = Executor::frozen()?.infer(&m, w, x, &path)?;
            Ok(
                json!({"archive":m.fingerprint()?,"snapshot":SNAPSHOT,"world":w,"input":x,"path":path,
                "factored":output,"rules":m.reason(w,x,&path)?,"review":check,"optimizer_steps":0}),
            )
        }
        ("laws", 2) => Ok(serde_json::to_value(
            Archive::load(Path::new(&a[0]))?.discover(a[1].parse()?)?,
        )?),
        ("prove", 4) => {
            let eq = Equation {
                left: word(&a[2])?,
                right: word(&a[3])?,
            };
            Ok(serde_json::to_value(
                Archive::load(Path::new(&a[0]))?.prove(a[1].parse()?, &eq)?,
            )?)
        }
        ("score", 3..=4) => {
            let world = instantiate(&a[1], &a[2], a.get(3))?;
            let m = Archive::load(Path::new(&a[0]))?;
            Ok(serde_json::to_value(
                world.score(&m, &Executor::frozen()?)?,
            )?)
        }
        ("pair", 4) | ("frozen", 5) => {
            let plan = Protocol {
                seed_a: a[0].parse()?,
                seed_b: a[1].parse()?,
                questions: a[2].parse()?,
                strategy: strategy(&a[3])?,
            };
            if op == "pair" {
                plan.symbolic()
            } else {
                plan.neural(&protocol::neural_start(&a[4])?)
            }
        }
        _ => bail!("{HELP}"),
    }
}
fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        println!("{HELP}");
        return Ok(());
    }
    println!("{}", serde_json::to_string_pretty(&command(&args)?)?);
    Ok(())
}
