# 实验与证据

`experiments/` 保存协议草案、候选配置、清单、评测夹具与全部证据。实验状态不是由目录存在或文档描述决定，而是由协议、manifest 哈希与证据日志共同决定。

## 1. 目录职责

| 目录 | 职责 | 入库 |
|---|---|---|
| [`protocol/`](../experiments/protocol/) | 5 份协议：实验规范、验收 Gate、评测协议、语料学习评价、scaling 数据流。全部 `draft_not_frozen`。 | 是 |
| [`configs/`](../experiments/configs/) | T0 / L0 / C0 三臂候选配置（`draft_not_instantiated`），是候选规格，不可直接执行。 | 是 |
| [`manifests/`](../experiments/manifests/) | 语料、环境、测试数据、定理、tokenizer 五份清单；记录哈希、路径与准入权威。 | 是 |
| [`corpora/`](../experiments/corpora/) | 生成的程序化语料（v1/v2 与 reserve v1/v2，约 1.6G）。 | **数据否；`manifest.json` 是**（含文件 SHA-256） |
| [`evaluations/`](../experiments/evaluations/) | synthetic-smoke、relation-revision-smoke 与 corpus-eval-candidates 公开诊断集。 | 是 |
| [`runs/`](../experiments/runs/) | 按臂建立的运行目录（`cra/`、`loop_transformer/`、`transformer/`，运行时创建，当前为空）。 | 否 |
| [`verification/`](../experiments/verification/) | 证据归档：按任务/夹具一目录，含日志、摘要、源码快照与 SHA256SUMS。 | 是 |
| [`reports/`](../experiments/reports/) | 语料建设计划、学习价值审计、readiness 审计。 | 是 |

## 2. 实验生命周期

```text
protocol ──> configs ──> manifests ──> runs ──> verification ──> reports
（协议草案） （候选规格） （哈希/准入） （执行） （证据） （审计/计划）
```

Gate 定义见 [`acceptance_criteria.yaml`](../experiments/protocol/acceptance_criteria.yaml)，`advance_only_if_all_required_evidence_present: true`：

| Gate | 前提与内容 |
|---|---|
| 0 | `real_training: false`。需要 FP64 参考、独立自动微分参考、CUDA 前向/反向、因果前缀与 batch 隔离、KV cache 等价、固定 slot/pair trace、BF16 数值。 |
| 1 | Gate 0 + 同一 tiny 夹具与目标、各臂 loss 下降、有限梯度、checkpoint 重放。 |
| 2 | 每臂 1M / 4M tokens + Gate 1 + 相同有序输入 + SM80 实测吞吐、峰值显存、平均功耗、无内存增长、时间与成本投影。 |
| 3 | 每臂 16M / 64M tokens + Gate 2 + 冻结评测/ tokenizer/切分、参数与算力匹配协议、效果可行性决定。 |
| 4 | 每臂每 seed 268,435,456 tokens + Gate 3 + 冻结配置、完整 seed 计划、获批硬件与预算、不可变 run manifest、完整日志与工件校验和。 |

当前 readiness 状态（[`readiness-audit.md`](../experiments/reports/readiness-audit.md)）：22 项预训练检查中仅 D2 为 `VERIFIED`（退役中文种子的隔离事实），其余为 `PARTIAL` / `MISSING` / `BLOCKED`；`PARTIAL` 不解除任何 Gate，A7（tiny-data overfit）为 `MISSING`，A8（A100 短训练与性能）为 `BLOCKED`。

## 3. 状态词汇

- `draft_not_frozen`：协议未冻结，不能作为正式执行依据。
- `draft_not_instantiated`：配置是候选规格，未实例化或执行。
- `formal_admission_blocked`：清单层面的正式准入被阻塞（语料、tokenizer 等）。
- `PARTIAL`：只覆盖声明范围内的一部分；不得外推为 Gate 通过。
- `smoke` / `diagnostic`：仓库内夹具，**不是盲测**，不得进入正式训练、tokenizer 拟合或检索。

## 4. 证据记录规则

- 每个任务/夹具一个目录，命名 `*-vN`；分组证据放在 `forward/`、`backward/`、`causality/` 下。
- 记录宿主、架构、工具链、Cargo lock、工作目录、精确命令、退出码与日志；失败与重试保留（例如 `attempt-1.log`、`attempt-2.log`）。
- 源快照与工件用 `SHA256SUMS` / `source.SHA256SUMS` 固定；不得只凭提交摘要或历史叙述宣称结果。
- 设备证据必须带匹配的 `cuda-sm80-*` 标签；`host-*` 只证明宿主行为。
- 不跨 profile、宿主或精度汇总数字；fixture 计时不是吞吐，静态 FLOPs 估算不是实测。
- smoke 集与正式集分开计分；公开诊断集不能反复调参后冒充盲测。

## 5. 新增实验的最小流程

1. 先改或新增 `protocol/*.yaml`，写清假设、端点、排除项与验收条件；未冻结前只作草案。
2. 在 `configs/` 增加候选规格，标注 `draft_not_instantiated`；不把候选当已执行。
3. 在 `manifests/` 固定输入的唯一来源、哈希与准入权威；正式训练输入必须 fail-closed。
4. 在 `runs/` 下建立运行目录；所有臂共享同一 seed 的语料、tokenizer、顺序、packing、掩码与 cursor。
5. 在 `verification/` 新增任务目录，保存日志、命令、宿主信息与校验和；失败也保留。
6. 只有证据齐备后才更新 `reports/` 或 Gate 状态；文档不替代证据。

## 6. 关键文件索引

| 文件 | 用途 |
|---|---|
| [`experiment_spec.yaml`](../experiments/protocol/experiment_spec.yaml) | CRA-EXP-001 主规范草案（含 manuscript v0.5.1 摘要与三臂定义） |
| [`acceptance_criteria.yaml`](../experiments/protocol/acceptance_criteria.yaml) | Gate 0–4 与 readiness 检查项 |
| [`evaluation_protocol.yaml`](../experiments/protocol/evaluation_protocol.yaml) | 主/次端点、统计单位与 smoke 排除规则 |
| [`corpus_learning_evaluation_v1.yaml`](../experiments/protocol/corpus_learning_evaluation_v1.yaml) | 分层评测、盲测保管与评分契约 |
| [`scaling_data_stream_v1.yaml`](../experiments/protocol/scaling_data_stream_v1.yaml) | 有序数据流、checkpoint 与恢复合同 |
| [`corpus_manifest.json`](../experiments/manifests/corpus_manifest.json) | 语料准入权威（当前 `formal_admission_blocked`） |
| [`tokenizer_manifest.json`](../experiments/manifests/tokenizer_manifest.json) | tokenizer 选择与比较入口（当前无 frozen release） |
| [`test_data_manifest.json`](../experiments/manifests/test_data_manifest.json) | smoke 与正式数据的排除登记 |
