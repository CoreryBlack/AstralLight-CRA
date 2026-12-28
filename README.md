# AstralLight-CRA

**模型从四则运算示范中学到了什么？** 我们用 Rust 实验分别检验未见数对上的独立作答、跨数值范围迁移，以及模型复查后能否减少错误。

## 先看四则运算实验

[训练方案](research/cra-primary-four-v3/README.md) · [逐组结果和失败分析](experiments/verification/cra-primary-four-v3/README.md) · [统计文件](experiments/verification/cra-primary-four-v3/summary.json) · [Rust 实现](crates/cra-general/examples/primary_four/)

V3 最终模型使用三个随机种子。每题每个种子作答一次，首答和复查期间均不提供真值。分母是作答次数，同一题的三次作答共享题面。

| 题组 | 不同题数 | 首答正确 | 错改对 | 对改错 | 复查后正确 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧留出集 | 47 | 119/141 | 6 | 2 | 123/141 |
| 按数对和逆式整族隔离的封存集 | 80 | 18/240 | 10 | 10 | 18/240 |

旧留出结果曾用于后续方案设计。封存集在模型确定后才评测，复查没有带来净提升。封存集同时改变了数值范围和操作数分布，现有结果无法单独识别哪种变化导致失败，也不足以证明模型掌握了通用四则算法。

## 相关研究

- [符号学习实验](crates/cra-acquisition/README.md)研究有限人工体系中的规则获取。该系列与原生四则训练分别编号。
- [V5.3 故障定位盲测](experiments/verification/cra-v5.3-doubt/README.md)研究人工扰动下的诊断。弱扰动组中，新观察配合旧提问将真实通道排在第一位的次数为 339/384，配合学得的切换策略为 335/384。尚未证明切换策略带来增益。该指标不衡量算术正确率或修复能力。

## 本地检查

在仓库根目录使用 Rust 和 Cargo 运行以下命令。测试无需下载训练语料。

```sh
cargo check --locked --workspace --all-targets
cargo test --locked --release -p cra-acquisition -p cra-general --lib --example primary_four
```

这些命令检查编译和实现。复现实验还需要按各报告的方案准备数据与权重。依据[数据政策](docs/data-policy.md)，本分支仅选录实验材料，未发布完整训练语料、训练检查点和全部运行记录。部分日志已省略本机目录，历史校验清单对应原始归档。

## 原始研究协议与项目导航

CRA-EXP-001 的独立研究 workspace：固定 CRA 算子与三臂架构对照（T0 / L0 / C0）的 Rust 参考实现、严格 FP32 CUDA 原语、语料与评测工具，以及实验证据归档。本仓库不依赖 AstralLight.Next 的检出位置，也不包含其代码。

> **状态：研究候选，未获正式训练授权。** 实验协议均为 `draft_not_frozen`；正式语料准入为 0 条、tokenizer 未冻结；[readiness 审计](experiments/reports/readiness-audit.md) 仍处于前 Gate 0。任何“已通过”结论只对应[证据](experiments/verification/)记录的具体夹具与宿主，不扩展到全尺寸训练、CUDA 性能或论文主张。

## CRA 的数学知识获取实验

[V9 从观察失败重构实验方法与保留标准](experiments/verification/cra-math-revision-v9/README.md) · [Rust 实验代码](crates/cra-acquisition/src/control/paths/inquiry/revision/)

[V8 只凭完整算式的最终值合成替代实验](experiments/verification/cra-math-inquiry-v8/README.md) · [Rust 观察方法与复核题搜索](crates/cra-acquisition/src/control/paths/inquiry/)

[V7 同值异路、主动干预和依赖图验证](experiments/verification/cra-math-paths-v7/README.md) · [Rust 发现器](crates/cra-acquisition/src/control/paths/)

[V6 从数值反馈学习运算优先级、结合方向与括号作用](experiments/verification/cra-math-control-v6/README.md) · [Rust 控制器](crates/cra-acquisition/src/control/)

[V5 发现表示缺陷和新的观测方式](research/cra-math-representation-v5/README.md) · [对照结果与代价](experiments/verification/cra-math-representation-v5/README.md) · [Rust 运行入口](crates/cra-acquisition/README.md)

V5 用公开反例检查当前表示能否解释观测，从多次经历的共同变化归纳内部变量、观测映射和写入操作。在部分观测任务中，它能先保留多个可能值，再主动提问消除歧义。当前证据限于有限四进制体系中的 Rust 符号学习，CRA 神经读取器保持冻结。

### V4 发现学习操作

[V4 从提问后果发现新操作](research/cra-math-operations-v4/README.md) · [逐项对照与被拒版本](experiments/verification/cra-math-operations-v4/README.md) · [Rust 运行入口](crates/cra-acquisition/README.md)

V4 记录一次提问还能消除哪些未知项，从重复经历中归纳可以合并的操作，逐问核对预测并修订启动条件。连用两种新操作时，单次修订曾把错误转移给另一种操作。保留了被拒记录和再次验证的操作库。全程没有更新神经参数。

### V3 学习策略

[V3 从学习经历中归纳和修订方法](research/cra-math-strategy-v3/README.md) · [实际结果与预算反例](experiments/verification/cra-math-strategy-v3/README.md) · [可直接加载的策略文件](experiments/verification/cra-math-strategy-v3/methods.json)

V3 记录学习过程中可见的选择，归纳提问优先级，在新任务中验证，拒绝有害程序并尝试修订。策略库和数学概念库分别保存。仍使用 Rust 符号归纳和冻结的 CRA 读取器，未启动训练。

### V2 中间概念发现

[V2 从观测中构造中间概念](research/cra-math-discovery-v2/README.md) · [四进制进位、借位与乘法缺口](experiments/verification/cra-math-discovery-v2/README.md) · [Rust 复现入口](crates/cra-acquisition/README.md)

V2 使用反例淘汰错误的输入分组，尝试从最终结果归纳中间类别，再检查这些类别能否用在其他任务中。提问和概念搜索由 Rust 控制，CRA 读取器使用冻结权重。当前证据限于有限数学体系。

### V1 有限规则与知识获取

[研究问题与协议](research/cra-math-acquisition-v1/README.md) · [Rust 代码与使用](crates/cra-acquisition/README.md) · [历史问题](experiments/verification/cra-math-acquisition-v1/prior-issues.md) · [零参数更新的固定样例](experiments/verification/cra-math-acquisition-v1/README.md)

新入口研究系统如何选择问题、否决有反例的推断、撤销依赖结论并在重启后复用规则。当前使用有限规则语言、独立判题器与既有 Factored 权重。第四轮数学预训练未启动正式运行。

## 目录结构

```text
AstralLight-CRA/
├── Cargo.toml / Cargo.lock        workspace（edition 2024，resolver 3）
├── crates/
│   ├── cra-reference/             f64 固定 CRA 算子、解析 VJP 与固定流缓存
│   ├── cra-gpu/                   严格 FP32 CUDA 原语（dlopen libcuda / libcublas）
│   ├── cra-models/                T0/L0/C0 解码器、AdamW、packing、交叉熵与 oracle 测试
│   └── cra-data/                  语料构建/审计/冻结、tokenizer 比较、评测候选与 scaling 数据流
├── research/python-training/     独立 PyTorch 训练后端（研究候选，Gate 0-PY 未通过）
├── reference/
│   ├── cuda/                      SM80 标量算子与解码器夹具、编译与运行配方
│   └── pytorch/                   独立 CPU PyTorch oracle
├── data/
│   ├── al-mathcorpus/             英文开放来源清单、定理准入与获取记录
│   ├── quarantine/                永久退役的中文定理种子（只读归档）
│   ├── corpus-store/              本地语料存储（未入库）
│   └── al-mathcorpus-10gb.sparsebundle/  本地语料镜像（未入库）
├── experiments/
│   ├── protocol/                  5 份实验协议（draft_not_frozen）
│   ├── configs/                   三臂候选配置（draft_not_instantiated）
│   ├── manifests/                 语料、tokenizer、定理、测试数据与环境清单
│   ├── corpora/                   生成的程序化语料（数据未入库；manifest.json 入库）
│   ├── evaluations/               smoke 与公开诊断集
│   ├── runs/                      运行目录（运行时创建，当前为空）
│   ├── verification/              证据归档，按任务/夹具分目录
│   └── reports/                   建设计划与审计报告
├── docs/                          导航与语义说明（见下）
└── target/                        构建产物（未入库）
```

## 快速开始

Rust 1.85+（edition 2024）。macOS 与 Linux 均可编译；设备检查需要已批准、空闲的 Linux SM80。

```sh
cargo check --workspace --locked
cargo test --workspace --locked
```

- 默认测试只跑 CPU 参考与单元测试（2026-12-01：117 passed / 0 failed / 17 ignored；ignored 均注明所需设备或 PyTorch 运行时）。
- CUDA 夹具、PyTorch oracle 与混合精度检查是显式 `--ignored` 命令，配方见 [`reference/cuda/README.md`](reference/cuda/README.md) 与 [`reference/pytorch/README.md`](reference/pytorch/README.md)。
- `cra-gpu` 在运行时通过 `dlopen` 解析 `libcuda.so.1` 与 `libcublas.so.{13,12}`；没有编译期 CUDA 依赖，也没有 host 回退或自动 TF32/BF16。
- 测试数据与语料清单索引：`cargo run -p cra-data --bin test-data-index`。

## CRA-R/0.1 原型

原 `AstralLight-CRA-Next` 已并入 [`research/cra-r-0.1/`](research/cra-r-0.1/README.md)。从本仓库根目录运行 `cd research/cra-r-0.1`，再按原型 README 复现。原始校验清单和日志保留当时的路径；`rust-reference` 仍按自己的 `Cargo.lock` 独立构建，不是主 workspace 的成员。

## Python 科研训练后端

`research/python-training/` 是与 Rust/CUDA 并行的独立 PyTorch 训练后端：向量化 T0/L0/C0、精确稳定选对、AdamW、packed 数据流、完整 checkpoint 与 Gate 0-PY。它不导入或修改 `reference/pytorch/` oracle，也不释放 Rust Gate 0。当前状态为研究候选；A100 GPU 验收（三臂前后向、原生 BF16、S0–S4、吞吐/显存、checkpoint）已完成，正式语料、tokenizer 与评测协议仍未完成。参见 [Python 训练后端](research/python-training/README.md)。

## 三个实验臂

| 臂 | 结构 | 参数（候选 45M 配置） |
|---|---|---|
| T0 | dense decoder-only Transformer | 45,101,568 |
| L0 | 层 4/8/12 各执行两次（12 个唯一 block，15 次执行） | 45,101,568 |
| C0 | 层 4/8/12 以固定 CRA 替换 dense attention | 48,758,808（+8.11%） |

容量控制实验把 C0 的 FFN 从 1,536 缩到 1,344，得到 45,219,864（+0.2623%）。两个 width profile 不能合并汇总。主端点候选是同等训练 FLOPs 下 C0 vs L0 的结构化留出数学题精确准确率；外部知识对所有臂关闭。数字与状态来自 [`readiness-audit.md`](experiments/reports/readiness-audit.md) 与 [`evaluation_protocol.yaml`](experiments/protocol/evaluation_protocol.yaml)。

## 证据与数据约定（摘要）

- 正式训练语料尚未准入；`experiments/corpora/` 的生成数据（约 1.6G）不入库，每个候选的 `manifest.json`（含文件 SHA-256）与顶层清单入库。
- 已退役的中文定理卡永久隔离，禁止翻译、转述或改写回流；见 [`quarantine`](data/quarantine/retired-theorem-seed-v0.1/README.md)。
- 不跨宿主或 profile 汇总数字：`host-*` 证据不等于设备证据，fixture 计时不等于吞吐。
- 证据、准入与复现规则见 [`docs/experiments.md`](docs/experiments.md)，语料规则见 [`docs/data-policy.md`](docs/data-policy.md)。

## 文档

- [`docs/README.md`](docs/README.md)：文档索引与维护约定
- [`docs/architecture.md`](docs/architecture.md)：workspace 分层、C0 算子语义、三臂与验证拓扑
- [`docs/experiments.md`](docs/experiments.md)：协议、Gate 0–4、证据目录与新增实验流程
- [`docs/data-policy.md`](docs/data-policy.md)：语料来源、准入状态、分割与仓库存储策略
