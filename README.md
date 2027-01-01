# AstralLight-CRA

**简体中文** · [English](README.en.md)　|　[V2 实验报告](experiments/verification/cra-native-training-v2/README.md) · [Rust 核心](crates/cra-general/) · [Apache 2.0](LICENSE)

[CRA-UCB V1 · 三轮开发实验与复核](cra-unified-benchmark/README.md) · [T6–T7 结构扩展与证据边界](cra-unified-benchmark/round3/README.md)

AstralLight-CRA 是一个用 Rust 实现的通用认知架构研究项目。我们想知道，模型能否从经历中建立关联，在下一次推理中用到这些关联，并在新证据出现时调整自己的计算过程。数学和人工符号世界是目前的验证环境。

## CRA 008 · 长期结构选择

[复训与直接推理](cra-n-limits/phase03-horizon/README.md) · [研究结论](cra-n-limits/phase03-horizon/reports/FINDINGS.md) · [逐个体失败案例](cra-n-limits/phase03-horizon/reports/CASES.md)

这份独立 Rust 快照比较了短期试训、长期试训、基于个人历史的选择和同图 Transformer。两批各 20 个种子，等指令预算下 24 项泛化比较有 7 项共同通过非劣检验，其中 4 项严格优胜。整体追平仍缺少证据。

## CRA N 稳定研究版 · `cra-n-stable`

[实验报告与复现说明](experiments/verification/cra-novelty-v1/README.md) · [操作生成](crates/cra-general/src/reversible/fold/circuit/morph/novelty.rs) · [逐组记录](experiments/verification/cra-novelty-v1/results.jsonl)

这一版冻结 8,478 个神经参数，在运行时从失败经历中形成并保存操作图。三个个体在 31 类合成任务中各通过 522/558 组。含绝对值和三重条件的两类任务仍未整组通过。下文保留 V2 工作记忆基线。

```sh
cargo fetch --locked
bash experiments/verification/cra-novelty-v1/run.sh experiments/runs/cra-n-replay
```

## 先看一道题

模型先算出三个中间结果，直到几步之后才知道要用哪一个。下面这组题来自 V2 的[实际预测记录](experiments/verification/cra-native-training-v2/results.json)（种子 211，`first_case`）。运算在 0 到 7 之间循环，所以 0 减 1 等于 7。

```text
B = 1 → A = 0 → C = 4 → 4 次干扰 → 选择 A 或 B → 4 次干扰 → 加 1 或减 1
```

| 最后要做的事 | 正确结果 | 普通训练 | 成对训练 |
|---|---:|---:|---:|
| A 加 1 | 1 | 1 | 1 |
| A 减 1 | 7 | 7 | 7 |
| B 加 1 | 2 | 1 | 2 |
| B 减 1 | 0 | 7 | 0 |

普通组在这组题中始终按 A 作答。成对训练把两道只改变选择线索的题放在一起，让模型必须区分 A 和 B 才能同时答对。这个例子说明了为什么要成对检查，整体效果还要看三个种子的结果。

## V2 测到了什么

模型沿用 [V1](experiments/verification/cra-native-training-v1/README.md) 的 **8,478 个参数**。训练仅见过 0 至 3 个普通干扰事件。下表汇总三个种子（101、211、307）在 12 个新世界上的冻结评估。每个干扰长度有 2,304 道题，按最终符号计分。成对题要求两次都答对。强制覆盖组每一步都用候选状态替换旧状态，候选本身仍可携带历史信息。

| 测试 | 普通训练 | 成对训练 | 强制覆盖状态 |
|---|---:|---:|---:|
| 8 次干扰后作答 | 78.65% | 79.90% | 24.52% |
| 32 次干扰后作答 | 76.87% | 75.69% | 23.09% |
| 8 次干扰，只切换线索，两题都对 | 667/1,152 | 812/1,152 | 未测 |

成对训练提高了切换线索时的平均一致性，但在 32 次干扰后没有超过普通组。在 8 次干扰的测试中，在线索处阻断一次读取，成对组的正确率从 79.90% 降到 61.59%。在普通干扰处做相同操作，正确率为 80.12%。

**适用范围**　实验提供了事件边界、角色符号和复习时间表。换回未切分的连续 token 输入，延迟两个位置时，成对组只答对 348/8,064 题（4.32%）。模型如何自行识别事件并长期保留多个结果，仍是开放问题。

[实验设计与局限](experiments/verification/cra-native-training-v2/README.md) · [逐种子结果](experiments/verification/cra-native-training-v2/results.json) · [训练轨迹](experiments/verification/cra-native-training-v2/trace.json) · [评分实现](crates/cra-general/examples/working_memory/score.rs)

## 从哪里读代码

| 研究问题 | 实现 |
|---|---|
| 一个输入如何影响下一个位置的计算？ | [递推核心](crates/cra-general/src/core/stream.rs) 与 [语言模型](crates/cra-general/src/lm/mod.rs) |
| 哪些经历能改变后续推理？ | [持续认知单元](crates/cra-general/src/core/evolution/mod.rs)、[HNSW 寻址](crates/cra-general/src/core/evolution/hnsw.rs) 和 [关系扩散](crates/cra-general/src/core/evolution/diffusion.rs) |
| 中间结果何时参与预测？ | [工作记忆](crates/cra-general/src/lm/working.rs) 先读取旧状态并预测，再写入下一状态 |
| 怎样验证模型用到了线索？ | [任务生成](crates/cra-general/examples/working_memory/task.rs)、[训练器](crates/cra-general/src/train.rs) 和 [干预测试](crates/cra-general/tests/working.rs) |

`forward` 只读持久认知状态，`observe` 接收实际反馈并更新它。V2 的 `forward_events` 在一次调用内传递工作记忆，每条事件流都从零开始。这两种状态的生命周期不同。

## 在本地运行

使用支持 Rust 2024 的稳定版 Rust 和 Cargo。以下命令从仓库根目录执行，使用 CPU，无需 GPU、外部语料或预训练权重。

```sh
git clone https://github.com/CoreryBlack/AstralLight-CRA.git
cd AstralLight-CRA
cargo test --locked -p cra-general --test working --test episodic --example working_memory
```

完整复现需要 POSIX shell、`shasum` 和 `cmp`。先构建示例以缓存依赖，脚本随后离线运行。

```sh
cargo build --locked --release -p cra-general --example native_training --example working_memory
experiments/verification/cra-native-training-v2/replay.sh --train
```

首次运行会在临时目录生成 V1 父检查点，随后重跑 V2，校验训练轨迹、15 份检查点和完整评分。省略 `--train` 只适用于已有本地检查点的环境。原实验使用 Apple M5 上的 Rust CPU `f64`，跨平台或工具链的逐位一致性尚未验证。

## 相关资料与许可

[早期架构对照](docs/architecture.md) · [数学学习研究分支](https://github.com/CoreryBlack/AstralLight-CRA/tree/research/cra-math-learning) · [数据政策](docs/data-policy.md)

本项目代码采用 [Apache License 2.0](LICENSE)。第三方数据和材料各自适用其原有许可。

**关键词**　Rust · 通用认知架构 · 工作记忆 · 持续学习 · 组合泛化 · 神经网络 · HNSW · 关系推理 · 可复现实验
