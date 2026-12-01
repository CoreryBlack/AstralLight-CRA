# AstralLight-CRA

CRA-EXP-001 的独立研究 workspace：固定 CRA 算子与三臂架构对照（T0 / L0 / C0）的 Rust 参考实现、严格 FP32 CUDA 原语、语料与评测工具，以及实验证据归档。本仓库不依赖 AstralLight.Next 的检出位置，也不包含其代码。

> **状态：研究候选，未获正式训练授权。** 实验协议均为 `draft_not_frozen`；正式语料准入为 0 条、tokenizer 未冻结；[readiness 审计](experiments/reports/readiness-audit.md) 仍处于前 Gate 0。任何“已通过”结论只对应[证据](experiments/verification/)记录的具体夹具与宿主，不扩展到全尺寸训练、CUDA 性能或论文主张。

## 目录结构

```text
AstralLight-CRA/
├── Cargo.toml / Cargo.lock        workspace（edition 2024，resolver 3）
├── crates/
│   ├── cra-reference/             f64 固定 CRA 算子、解析 VJP 与固定流缓存
│   ├── cra-gpu/                   严格 FP32 CUDA 原语（dlopen libcuda / libcublas）
│   ├── cra-models/                T0/L0/C0 解码器、AdamW、packing、交叉熵与 oracle 测试
│   └── cra-data/                  语料构建/审计/冻结、tokenizer 比较、评测候选与 scaling 数据流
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
