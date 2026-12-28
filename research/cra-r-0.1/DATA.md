# 组合语料语义契约 `cra-composition/0.1`

这是独立研究适配契约，不改变初代语料、不重算答案，不称为数据团队联合冻结。模型输入永远只有正常 token 与打包时的文档界限；下表中结构信息是训练监督或离线诊断，不进入推理前向。未知量缺失或 `null`，不能将未知当零。

| 字段 | 语义和映射 |
|---|---|
| `schema_version`, `sample_id` | 分别为版本常量与样本稳定标识；候选库用 `MetadataRow.instance_id`，不拿 prompt hash 当样本 ID。 |
| `task_family` | 数学任务族，可选；候选库从 `expression_schema` 映射，不把宽泛的 `gap_id` 当专属 schema。 |
| `text`, `prompt` | `text` 为确切的训练文本，必需；`prompt` 为可选、不含答案的评估输入，候选库对应 `question`。未来生成内容已出现在训练文本时只可在其因果位置被看到。 |
| `entities`, `entity_spans` | 稳定实体 ID；每次出现具备 occurrence ID、可选 binding ID、半开 Unicode code point 或 UTF-8 byte 区间。两个均填必须一致。token 位置**重算**自独立 tokenizer 原文 byte offset，禁止把图节点 ID 当索引。 |
| `relations`, `relation_types` | 合法关系及类型，每边具 ID、实体端点、可选 binding/明确 occurrence IDs。可选类型保存在数据，不被 v0.1 无向端点目标监督。 |
| `dependency_graph`, `constraints`, `state_transitions`, `solution_paths` | 可选；`proof_graph` 原样保留 typed 节点、依赖、结果、answer_node。不是实体标注或全部合法求解路径；不得凭图推断文本位置。|
| `target`, `answer` | 可选，目标与已验证答案分列；保留 typed exact value，不把答案解析自最终字符串猜测成标签。 |
| `complexity` | 可选多维诊断：实体、关系、依赖深度、分支宽度、复用、距离、干扰、约束、状态更新、关系类型多样性、组合新颖性。为空不填 0。 |
| `counterfactual_group`, `structure_signature` | 可选反事实配对与版本化归一图签名；不得复用为 `source_group`、`family` 或评估 `crossed_block_id`。冻结前按组与结构家族分割、再验去重/来源独立。 |
| `causal_visibility` | 每条包括文档内 `query_token`、可选最早 `available_from`、`relation_alternatives`（多路径可接受的**当前步**关系 ID 列表）。Token 下标从 0 开始，包含 special，与实际 tokenizer 契约一致。 |
| `source` | 可选来源审计：candidate partition、原始摘要、原始族；生产 split index 应按 `sample_id` 关联并验证来源不交叉。 |

## 适配与因果

- `data_adapter/formal_v1.py` 只接收 `local_candidate_not_admitted` 且明确是 `candidate` 的单条外部结构。候选 `TextRow` 实际只有 `text`，以发布的 1-based `row_index` 和 `text_sha256` 双查验后配对，再用 `instance_id` 输出。没有读取真实候选包；输入契约与 fixture 已测，发布 manifest 校验和批量导入仍需一次独立的非盲数据验证。
- 同期出现的 `cra-hv-ir-v1` 接口：`data_adapter/hv_v1.py` 按 `id` 关联 `text`、`ir`、`aux`、`exclusion`，校验 `research` split、schema、cluster、原始 `problem_bytes` 与摘要；`recipe→task_family`、`ir.nodes/edges→dependency_graph`、`ir.paths→solution_paths`、`ir.answer/target→answer/target`、`dimensions→complexity`、`exclusion.structure_signature→structure_signature`。带 `pair` 的 `cluster_id` 映射反事实组。上游 `output_visible_after` 是 clause 的**字节**偏移而非 token 下标，且仅说明输出位置；原样留作 `producer_annotations`，没有完整 occurrence、端点绑定和逐步 visibility 见证时不转成 `entity_spans`/`causal_visibility`。桥接只在合成记录上验证，不读取真实生成文件。来源：[HV 序列化与 split](../AstralLight-CRA/crates/cra-data/src/bin/hv-generate.rs#L526-L562)、[HV IR/aux](../AstralLight-CRA/crates/cra-data/src/bin/hv-generate/ir.rs#L144-L177)。
- `Alignment` 每个样本以 UTF-8 字节坐标检查原文字串，不预做 Unicode normalization；若 tokenizer 规范化，必须提供原文回映射。byte-BPE 可以跨字符或切开 UTF-8；span 以重叠聚合并检查连续覆盖。多个实体同一 Token 可对各自外部端点形成多解；若两个端点只能落在同一个 Token，则该组合不可表示、不能允许 self-pair。
- 一个 occurrence 的所有关联 Token 都已到达才能用于标签；存在多次可见 occurrence 时允许组合。故未来答案、尚未写出的变量与后续文档不可能成为当前端点；若仅端点可见仍不足以得知关系，用 `available_from` 限制。未标完整发生点时模型不能从标签自行补全因果证明。变量绑定同名异义时拒绝模糊端点，有绑定或指定 occurrence 才能解开歧义。
- 每个 batch row 单独适配，document id 在行内连续；生成的绝对 token 坐标按 `(batch, query)` 交给 `model_loss`。模型不会用它们生成候选，只在 forward 得到自然候选后求交。Mode A 不调用该链；标注缺失等价于没有辅助信号。已有训练 tokenizer 仅作为隔离后未来的 compatibility 目标，不修改、不读正式语料。

## 分段落地

A：本地版本化字段、夹具与对齐。B：读取已独立公开/批准的少量非盲候选，校验版本和来源。C：有真实 span 与见证后检查覆盖、等价路径和难度分层。D/E：仅有各自发布清单和独立拆分证据后接入 HV-COMPACT / HV-MATCHED。当前只验证 A；三类生成器的可见映射依据为 [专项目录](../AstralLight-CRA/experiments/data-specialist/cra-math-v1/relation-complexity-spec.md) 与 [候选序列化源码](../AstralLight-CRA/crates/cra-data/src/bin/formal-math-v1-generate/bank.rs#L37-L61)。
