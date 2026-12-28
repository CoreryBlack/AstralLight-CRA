# Rust 数学知识获取原型

[研究协议](../../research/cra-math-acquisition-v1/README.md) · [旧训练的问题](../../experiments/verification/cra-math-acquisition-v1/prior-issues.md) · [固定样例结果](../../experiments/verification/cra-math-acquisition-v1/README.md)

`cra-acquisition` 在 Rust CPU 上运行。默认程序可以提问、验证、更新规则文件和推理。没有改写神经网络参数的命令。运行不需要 Python、PyTorch、GPU 或下载数据集。首次构建需要 Cargo 依赖，编译时嵌入[既有 Factored 推理快照](../../experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json)，使用前核对 SHA-256。

## V9 从失败中重构实验方法和评价标准

`revision-fixture` 重放 V8 的六份记忆，`revision-cycle` 生成并验证实验方法后保存，`revision-apply` 使用保存的方法向匿名环境提问并预测。[实验结果、适用范围与复现命令](../../experiments/verification/cra-math-revision-v9/README.md)

## V8 无中间干预的替代实验

`inquiry-study` 从完整算式的最终答案构造实验，可传入旧记录复用提问方法。`inquiry-predict` 分别报告无括号算式的数值和路径歧义。`inquiry-fixture` 比较等反馈次数下的新实验与数字替换。[机制、实测结果与边界](../../experiments/verification/cra-math-inquiry-v8/README.md)

## V7 同值异路和依赖验证

`path-audit` 只读复查 V6 候选，`path-study` 生成可重放证据，`path-solve` 独立加载并执行依赖图，`path-fixture` 生成六套环境的对照与留出结果。[实验协议、命令和限制](../../experiments/verification/cra-math-paths-v7/README.md)

## V6 从数值反馈学习运算控制

运行 `control-fixture` 查看三套体系的主动提问、候选歧义、槽位计划和修订结果。使用 `control-cycle` 保存记忆，`control-solve` 按键调用，`control-revise` 复查，`control-rollback` 回退。[实验边界与复现命令](../../experiments/verification/cra-math-control-v6/README.md)

## V5 从反例归纳观察方式、内部变量和写入操作

[机制和限制](../../research/cra-math-representation-v5/README.md) · [固定对照与完整成本](../../experiments/verification/cra-math-representation-v5/README.md) · [Rust 接口](src/discovery/representation/mod.rs)

以下命令在仓库根目录运行。操作库和数学概念分别保存，写入命令只创建新文件。V5 初始实验使用内嵌的 V3 策略和 V4 联合操作，从空概念库开始。两个版本的知识可以共存在同一个概念文件中。

```sh
work=$(mktemp -d)
evidence=experiments/verification/cra-math-representation-v5
cargo build --offline --locked -p cra-acquisition
bin=target/debug/cra-acquisition
"$bin" representation-cycle loom "$work/old"
cmp "$work/old" "$evidence/loom.json"
"$bin" representation-cycle drift "$work/new" "$work/old"
"$bin" representation-audit "$work/new" "$work/old"
"$bin" representation-apply "$work/old" loom 56 8 "$work/one" > "$work/first.json"
"$bin" representation-apply "$work/new" drift 136 8 "$work/both" "$work/one" > "$work/second.json"
"$bin" representation-recall "$work/both" 0 0
"$bin" representation-recall "$work/both" 1 0
"$bin" representation-revoke "$work/new" "$work/disabled"
"$bin" representation-apply "$evidence/veil.json" veil 56 12 "$work/partial" > "$work/probes.json"
"$bin" representation-fixture > "$work/fixture.json"
cmp "$work/fixture.json" "$evidence/fixture.json"
```

两章在不可提问的输入 0 上分别返回 39 和 58。撤销只关闭后续学习，不改写过去的章节。被拒或撤销的表示返回 `NoRepresentation`，不接触出题器。若一课没有通过，输出概念文件和输入概念内容一致，不分配新章。每章只有一个符号，`representation-recall` 只接收概念文件、从 0 开始的章号和输入。

`loom`、`turn` 改变位置依赖，`veil` 含不完整观测，`drift` 更换读写方式，`trap` 只改隐藏点，`plain` 与 `noise` 分别检查旧表示够用和无法归纳两种情况。任务名只用于构造环境和指定实验预算，执行器不接收任务名。

外部调用可用 `representation::History::new()?`，也可用 `History::after(&previous)?` 检查已有表示。将新鲜的单符号 `strategy::Environment` 逐个传给 `record`，每次最多允许 48 问。用 `propose` 检查是否已有足够证据，用 `review` 在另一组环境中验收。环境克隆应相互独立，`components` 需使用与符号名无关的完整函数指纹。只有通过审查的 `Archive` 可供 `Memory::acquire` 调用。外部用例见[独立六变量测试](tests/representation_external.rs)。

## V4 从学习经历发现新操作

[设计和边界](../../research/cra-math-operations-v4/README.md) · [独立复验与成本](../../experiments/verification/cra-math-operations-v4/README.md) · [操作执行器](src/discovery/operations/mod.rs)

在仓库根目录执行。下面重新发现两种操作，跨进程重放，学习一项新规则，清空上下文后通过冻结读取器查询，再撤销操作。操作库、概念库与 V3 策略库各自独立，写入时只创建新文件。

```sh
work=$(mktemp -d)
book=experiments/verification/cra-math-strategy-v3/methods.json
evidence=experiments/verification/cra-math-operations-v4
cargo build --offline --locked -p cra-acquisition
bin=target/debug/cra-acquisition
"$bin" operation-cycle "$book" "$work/ops" joint
cmp "$work/ops" "$evidence/joint.json"
"$bin" operation-audit "$book" "$work/ops"
"$bin" operation-apply "$book" "$work/ops" weave 120 28 "$work/memory" > "$work/journal.json"
"$bin" recall "$work/memory" 0 0 17
"$bin" operation-revoke "$work/ops" "$work/off"
"$bin" operation-apply "$book" "$work/off" mixed 60 68 "$work/baseline"
"$bin" operation-fixture > "$work/fixture.json"
cmp "$work/fixture.json" "$evidence/fixture.json"
```

该例中输入 0 不可提问。两条推理路径都应返回 18。撤销只影响后续提问，既有概念保留。被拒或已撤销的库自动使用原 V3 程序。使用不同的父策略会报错。

`operation-cycle` 末参数指定经历来源，默认 `mixed`，另有 `skew`、`joint` 和只修订一次的消融 `once`。应用时支持 V3 四组任务和 V4 的 `weave`、`skew`、`trap`。任务名和种子只提供给出题器。每个符号最多能问 48 个不同的公开输入。

Rust 中可用 [History](src/discovery/operations/experiment.rs) 的 `new` 和 `record` 逐次记录自己在独立新环境中的 V3 学习经历。每次立即返回概念库和报告，历史只保留预测状态变化与审计信息。`propose` 无需重新访问旧环境。`review` 消耗该历史，在独立的诊断、验收环境中实跑。`develop` 则一次接收三组环境。自定义 `Environment` 需保证克隆相互隔离，计数准确，组件指纹与符号命名无关。外部实验可用相同输入重跑并比较 `Archive`，命令行审计只重放内置协议。

## V3 从经历归纳学习策略

[策略设计](../../research/cra-math-strategy-v3/README.md) · [逐组证据和失败样例](../../experiments/verification/cra-math-strategy-v3/README.md) · [Rust 接口](src/discovery/strategy/mod.rs)

### 直接使用已验证的策略文件

在仓库根目录执行。策略文件记录调度与选题程序，概念文件记录数学知识。以下命令不会更新神经参数。`strategy-study` 接受原有 V2 的 `KIND` 和可选概念文件。`strategy-apply` 接受 V3 的 `mixed`、`shift`、`single`、`exception`。

```sh
work=$(mktemp -d)
book=experiments/verification/cra-math-strategy-v3/methods.json
cargo run -q --offline --locked -p cra-acquisition -- strategy-audit "$book"
cargo run -q --offline --locked -p cra-acquisition -- strategy-apply "$book" mixed 60 28 "$work/mixed.json" > "$work/mixed.log"
cargo run -q --offline --locked -p cra-acquisition -- strategy-study "$book" isolated 29 48 "$work/a.json" > "$work/a.log"
cargo run -q --offline --locked -p cra-acquisition -- strategy-study "$book" transfer 29 36 "$work/ab.json" "$work/a.json" > "$work/ab.log"
cargo run -q --offline --locked -p cra-acquisition -- recall "$work/ab.json" 1 39 207,12,138
cargo run -q --offline --locked -p cra-acquisition -- strategy-rollback "$book" "$work/previous.json"
```

最后一次 `recall` 的显式执行和冻结读取器都应返回 21。回滚把上一版优先级恢复到新文件。原文件、历史证据和已确认的数学概念保持不变。

### 从空策略库重建

前两轮从当前方法产生的经历归纳候选，自动验证、诊断失败和复验修订。第三轮根据预算变化检验适用范围。固定样例只分配了三轮互不重叠的任务。用新的外部环境时可以直接调用 `strategy::revise`，传入开发、首次验证、修订验证三组独立环境及各自预算。`Library::study` 只需要 `Oracle` 和冻结的方法。`Method::propose` 可单独从经历提出假设，提议不会自动写入生效版本。

```sh
work=$(mktemp -d)
cargo run -q --offline --locked -p cra-acquisition -- strategy-cycle "$work/v1" > "$work/first.json"
cargo run -q --offline --locked -p cra-acquisition -- strategy-cycle "$work/v2" "$work/v1" > "$work/second.json"
cargo run -q --offline --locked -p cra-acquisition -- strategy-cycle "$work/v3" "$work/v2" > "$work/third.json"
cmp "$work/v3" experiments/verification/cra-math-strategy-v3/methods.json
cargo run -q --offline --locked -p cra-acquisition -- strategy-fixture > "$work/fixture.json"
cmp "$work/fixture.json" experiments/verification/cra-math-strategy-v3/fixture.json
```

## V2 发现缺口和中间概念

[设计与边界](../../research/cra-math-discovery-v2/README.md) · [对照结果](../../experiments/verification/cra-math-discovery-v2/README.md) · [Rust 接口](src/discovery/mod.rs)

从仓库根目录执行。`isolated` 只给一个符号，学习器看不到子运算。`transfer` 换一组任务。下列两个分支从同一概念库分别开始。`roots` 屏蔽内部子表达式作为搜索特征，旧程序仍能执行。`recall` 只需要概念库、章节号、初始状态和符号串。

```sh
work=$(mktemp -d)
cargo run --offline --locked -q -p cra-acquisition -- discover isolated 29 48 active "$work/a.json" > "$work/a.log"
cargo run --offline --locked -q -p cra-acquisition -- discover transfer 29 36 active "$work/ab.json" "$work/a.json" > "$work/ab.log"
cargo run --offline --locked -q -p cra-acquisition -- discover transfer 29 36 roots "$work/control.json" "$work/a.json" > "$work/control.log"
cargo run --offline --locked -q -p cra-acquisition -- recall "$work/ab.json" 0 39 207,207,207
cargo run --offline --locked -q -p cra-acquisition -- recall "$work/ab.json" 1 39 207,12,138
cargo run --offline --locked -q -p cra-acquisition -- discovery-score "$work/ab.json" 1 transfer 29
cargo run --offline --locked -q -p cra-acquisition -- discovery-fixture > "$work/fixture.json"
cmp "$work/fixture.json" experiments/verification/cra-math-discovery-v2/fixture.json
cargo test --offline --locked -p cra-acquisition --test discovery_external -- --nocapture --test-threads=1
```

两次 `recall` 的符号执行与冻结读取器应分别返回 11 和 21。未知符号返回 `null`。章节从 0 开始，每次接触新体系追加一章，即使全部弃答也保留空章。程序拒绝覆盖原文件。V2 的 `cra-concepts-v2` 文件与 V1 规则文件各自独立，记忆摘要只帮助发现损坏。加载应使用可信的本地文件。

- `discover KIND SEED BUDGET POLICY NEW_FILE [PRIOR_FILE]` 支持 `source`、`transfer`、`nested`、`isolated`、`shift`、`hidden` 和 `triple`。每个符号最多 48 个不同公开问题，内置环境最多 144 个问题。`active` 启用全部搜索，`roots` 仅保留程序的直接输出特征，`raw` 禁用特征复用及潜变量搜索，`random=N` 在可选问题中随机提问。
- 输出日志的 `journal.probes` 包含提问、预测和反例，`journal.decisions` 区分 `Verified`、`Rejected`、`Budget`、`Indistinguishable`、`NoConsistentView` 和 `InsufficientChallenges`。`unresolved_private_inputs` 按输出坐标列出已枚举的最低成本候选尚未解决的留出输入编号。
- 可实现 `discovery::Oracle` 接入独立环境。参见[外部四进制算术与多对一映射测试](tests/discovery_external.rs)。`Library::intermediates` 可检查某项输出内部使用的概念编号和局部类别。`Library::infer` 接受可选的冻结读取器，传入 `None` 时使用显式程序。

## V1 分进程复现一个例子

从仓库根目录执行。每条命令启动新进程。`inspect` 在新文件中保存已确认定义，碰到同名文件会失败。命令行输出的日志保留在临时目录，`infer` 只接收规则文件和查询。

```sh
work=$(mktemp -d)
cargo run --locked -q -p cra-acquisition -- inspect 0 17 16 active "$work/a.json" > "$work/log-a.json"
cargo run --locked -q -p cra-acquisition -- infer "$work/a.json" 0 39 4312 27,54,45,29
cargo run --locked -q -p cra-acquisition -- inspect 1 29 16 active "$work/ab.json" "$work/a.json" > "$work/log-b.json"
cargo run --locked -q -p cra-acquisition -- infer "$work/ab.json" 0 39 4312
cargo run --locked -q -p cra-acquisition -- infer "$work/ab.json" 1 39 4312
cargo run --locked -q -p cra-acquisition -- prove "$work/ab.json" 0 1 0
cargo run --locked -q -p cra-acquisition -- laws "$work/ab.json" 0
```

`0` 和 `1` 分别指定 A 与 B。输入 39 是坐标 (2, 1, 3)。`4312` 表示依次执行 ⟐、⋈、⟡、⊛。A 的四个中间结果应为 27、54、45、30，B 的应为 50、30、44、35。`rules` 是显式程序的结果，`factored` 是冻结读取器的结果，缺少概念时返回 `null`。`review` 使用规则重算，首个错误行号从 1 开始。`prove` 允许用 `-` 表示恒等变换。

## 检查问题、边界和迁移

`inspect` 固定基础规则范围。`reconstruct` 遇到实例矛盾时先试对侧体系已确认的两指令程序，再只为有冲突的基本符号扩展到全部有序二元程序。可用 `reconstruct 1 29 16 "$work/reconstructed.json" "$work/a.json"` 代替第二次 `inspect` 的参数。普通体系可能不会触发扩展。下方的 `transfer-fixture` 专门检查需要迁移、有误导性旧概念和没有旧概念的三种情况。

```sh
cargo run --locked -q -p cra-acquisition -- --help
cargo run --locked -q -p cra-acquisition -- pair 17 29 4 active
cargo run --locked -q -p cra-acquisition -- pair 17 29 4 random=101
cargo run --locked -q -p cra-acquisition -- transfer-fixture
cargo run --locked -q -p cra-acquisition -- fixture > "$work/fixture.json"
cmp "$work/fixture.json" experiments/verification/cra-math-acquisition-v1/fixture.json
```

`inspect` 可在输入文件后追加 `revised`、`outside`、`exception`。分别改变一个父定义、加入超出当前语法的坐标复制、仅在不可问区域改变一个复合操作。无输入文件时用 `-` 占位。`score` 要求提供公开样例的正确体系编号、生成种子和干预类型。推理时不需要这些生成参数。指定错误的种子会测到旧记忆在另一套规则下的表现。比较结果应核对 `panel_sha256`。

| 模块 | 责任 |
|---|---|
| [language.rs](src/language.rs)、[inquiry.rs](src/inquiry.rs) | 假设、语义等价合并、不确定性、选题、撤销与验证后的写入 |
| [judge.rs](src/judge.rs) | 独立生成真值、约束询问、判定候选的全域行为 |
| [memory.rs](src/memory.rs)、[laws.rs](src/laws.rs) | 两个命名空间的规则存档、依赖检查、逐行纠错和等式反例 |
| [factored.rs](src/factored.rs) | 把已验证程序转成关系事实，调用 `cra_general::relation::CompiledReader` |
| [transfer.rs](src/transfer.rs) | 复用旧组合、逆序干预、穷举与同问答重放 |
| [exam.rs](src/exam.rs)、[protocol.rs](src/protocol.rs) | 盲测、配对比较、预算和留出计数。判题器和候选代码在同一 Rust 进程，隔离靠接口与测试 |
| [neural.rs](src/neural.rs)、[baselines.rs](src/baselines.rs) | 原生 CRA 模型、概率打分、生成、上下文和检索提示、持续微调接口 |

规则文件仅存放版本、摘要与两个命名空间的定义。加载会检查上限、摘要、坐标、指令编号、父项存在性与无环性。摘要用于发现本地文件损坏，不能代替可信来源或独立数学证明。

## Rust 神经训练和推理路径

既有 Factored 权重负责已知关系的读取。另一路 `CraBaseline` 复用 `cra-general` 的单层单轮 `GeneralCraLm` 和 `Trainer`，宽度 32、4 个槽、4 个候选对、CPU f64。支持全词表贪心推理、答案条件负对数似然、只监督答案的掩码交叉熵、AdamW、检查点与步数核对。**不能直接导入数学第三轮的 PyTorch C0 权重。**

`frozen` 读入相同配置的 Rust 检查点，提供无材料、上下文、检索和清空材料对照。`init=11` 表示未经训练的确定性初始化，只能用于程序联通检查。输入编码与检索顺序在 [baselines.rs](src/baselines.rs) 中固定。每题全词表取最高分，非法回答保留在分母。

持续微调由单独的 [cra-continual](src/continual.rs) 实现。需要编译 `continual-cli` 功能并显式开启权重更新。库中的 `TrainingPermit` 和 `Continual` 默认均无更新额度。每条接触记录至多一步、一个目标词元，总计不超过 42 次。先处理 A，保存并重载后测 A，再处理 B，重载后复测两套体系。输出使用新目录。中途失败不产生成功报告。本次只编译和检查拒绝路径，未运行任何更新。

## 只检查代码和证据

```sh
cargo fmt --check -p cra-acquisition
cargo check --locked --workspace
cargo clippy --locked -p cra-acquisition --all-targets --all-features --no-deps -- -D warnings
cargo test --locked -p cra-acquisition --all-features
cargo run --locked -q -p cra-acquisition --bin cra-prior-evidence -- --check
```

最后一行只读复核第三轮证据和本地保留的第四轮试验 JSON，不需要启动旧训练或加载旧模型。缺失本地试验文件时可阅读[归档摘要](../../experiments/verification/cra-math-acquisition-v1/prior-evidence.json)，无法重新完成原始摘要核对。
