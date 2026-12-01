# 数据与语料政策

语料是当前实验的主要阻塞面：正式训练语料准入为 0，tokenizer 未冻结，盲测与考试排除索引缺失。本文说明来源、准入状态与仓库存储策略；权威事实在 manifest、审计与证据日志中。

## 1. 来源

| 来源 | 位置 | 规则 |
|---|---|---|
| 开放英文教科书 | [`data/al-mathcorpus/acquisition/textbook-sources.tsv`](../data/al-mathcorpus/acquisition/textbook-sources.tsv) | 记录书目、版本、许可与获取方式；仅开放英文原文可进入候选。 |
| 逐字定理卡（Basic Analysis） | [`basic-analysis-verbatim-v0.1.tsv`](../data/al-mathcorpus/acquisition/basic-analysis-verbatim-v0.1.tsv)、[`basic-analysis-dependency-spans-v0.1.tsv`](../data/al-mathcorpus/acquisition/basic-analysis-dependency-spans-v0.1.tsv) | 逐字绑定版本、页码/源跨度与许可；依赖跨度单独记录。 |
| Open Logic 逐字复核（本地语料存储） | `data/corpus-store/processed/theorem-cards/`（未入库，当前本地为空） | 见 readiness 审计 D3；同版本 CC BY 4.0 证据，元数据与原始 TeX 分离。 |
| 定理准入清单 | [`theorem-admission.json`](../data/al-mathcorpus/theorem-admission.json) | 只有显式准入的条目可进入训练或检索；默认不扫描目录。 |
| 已退役中文种子 | [`data/quarantine/retired-theorem-seed-v0.1/`](../data/quarantine/retired-theorem-seed-v0.1/README.md) | 2026-12-01 起 25 张自编中文定理卡永久排除；禁止翻译、转述或改写回流；仅保留只读 `cra-data check-archive`。 |

## 2. 正式准入状态

- [`corpus_manifest.json`](../experiments/manifests/corpus_manifest.json)：`formal_admission_blocked`，`formal_training_ready = false`，`formal_training_shards = []`，`formal_tokenizer_release = null`。
- 程序化候选（**均未准入**）：v2 主候选 285,000 条训练 + 10,500 条 family-disjoint 验证（约 27.9M tokens）；reserve v2 追加 1,096,000 条训练（约 109.4M tokens）。v1 因 39,125 条跨包重复与全负纠错标签被排除。
- 学习价值审计覆盖 v2 主候选与冗余候选共 1,381,000 条训练样本；参数覆盖不等于推理覆盖（13 个模板、48 个任务签名），详见 [`corpus-learning-audit-v1.md`](../experiments/reports/corpus-learning-audit-v1.md)。
- tokenizer：[`tokenizer_manifest.json`](../experiments/manifests/tokenizer_manifest.json) 无 frozen release；比较工具在 manifest 上 fail-closed，当前不可给出词表决定。
- 测试数据：[`test_data_manifest.json`](../experiments/manifests/test_data_manifest.json) 登记 smoke 与诊断集，明确排除于正式训练、tokenizer 拟合与检索；由 `cargo run -p cra-data --bin test-data-index` 强制。

## 3. 分割、盲测与泄漏

- [`formal_fit.rs`](../crates/cra-data/src/formal_fit.rs) 校验 released index 与载荷摘要，并要求 source 与 family 不相交；缺项直接拒绝（fail-closed）。
- 盲测与考试排除索引尚不存在，因此正式盲测状态为 `blocked_no_independently_custodied_bank`；公开诊断集只作开发与评分接线验证，不是盲测。
- 学习评测按分层报告（iid、unseen parameters/template/structure、length-depth、relation composition、keep-revise），并给出泄漏基线；不把汇总排行榜当作调参目标（[`corpus_learning_evaluation_v1.yaml`](../experiments/protocol/corpus_learning_evaluation_v1.yaml)）。
- keep/revise 必须成对报告保持准确率、修订准确率、双对准确率与修正值准确率；答案键、生成器元数据、切分标签与证明见证不进入模型输入。

## 4. 仓库存储策略

入库：manifest、审计/报告、小型评测夹具、证据日志与校验和、来源清单。

不入库（见 [`.gitignore`](../.gitignore)）：

| 路径 | 原因 |
|---|---|
| `experiments/corpora/*/*`（数据文件） | 生成语料约 1.6G，单文件 87–403MB，超出 GitHub 单文件限制；同目录 `manifest.json` 入库，记录生成参数与 SHA-256。 |
| `data/corpus-store/` | 本地语料与处理后工件；体积与许可状态不适合直接入库。 |
| `data/al-mathcorpus-10gb.sparsebundle/` | 本地语料镜像（10GB 稀疏包）。 |
| `experiments/checkpoints/`、`experiments/runs/`、`experiments/profiling/` | 运行产物与检查点，按需生成。 |
| `target/` | 构建产物。 |

重建与校验以顶层 [`corpus_manifest.json`](../experiments/manifests/corpus_manifest.json) 和每个候选目录的 `manifest.json` 为准：先用对应 `cra-data` 工具重建候选，再按 manifest 校验路径、字节数与 SHA-256；不得用未登记的近似数据替代。

## 5. 禁止事项

- 不得把 smoke、公开诊断集或历史失败批次当作正式训练语料或盲测证据。
- 不得翻译、转述或改写已退役中文定理卡后回流；任何新语料必须逐字溯源并保留许可与上下文。
- 不得在无显式准入清单时扫描 `quarantine/` 或 `corpus-store/` 作为训练输入。
- 不得把候选语料的估算 token 数当作冻结 release 的正式规模。
- 不得在仓库中提交生成语料、检查点、密钥或含个人/来源敏感信息的工件。
