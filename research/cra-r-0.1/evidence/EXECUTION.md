# 执行与隔离证据 · cra-next-20261202-local-cpu

**责任与范围。** 主 Agent 建立、实现、复核独立同级目录 `AstralLight-CRA-Next`。三项 Exec-L0 只读委派并行：初代 PyTorch 数学与持续训练语义、Rust/Flash 与验收元数据、语料生产契约；主 Agent 核查关键源码与哈希、在发现新 HV 文件后补核其 IR/serializer，未接收子 Agent 写入。原型、文档与证据是用户请求的新独立本地研发产出；可丢弃 CPU 编译/测试属于隔离试验，不涉及发布、线上治理、迁移、消息、权限或租户。适用审查集中在输入调用边界、因果/数据隔离和本地恢复；外部事务/MQ/认证/生产审计链 N/A。Checkpoint 只在测试私有临时目录创建，结束清理。不得把它接到初代路径。

**物理 + 逻辑。** 原 CRA 工作树含并行研发变动，初始 `git status` 与 `worktree list` 只读；没有添加 Git worktree 或 branch、未改初代脚本、配置、环境和资产。新目录独立 venv、Cargo home/target、fixtures/configs、checkpoints、evidence、logs、tmp；无初代源码拷贝、训练数据、tokenizer、checkpoint 或共享 GPU。只读看到本机 Python 进程的 cwd 指向旧树，没有给该进程发信号。没有 SSH、GPU/MPS 训练或访问正式远程作业，不声称其健康状态。

**源身份。** [第一快照](isolation.json) 和 [复查快照](isolation-after.json) 记录 22 项 Python 源文件、归档仓库 HEAD、环境/发布元数据摘要。正式归档双记录 `9ed763995df7226af07a2f6fcdfc7e52369af0f8bf763aceec246b133ba9abec`，本地算法重算 `f6ae59f7e441fc9769c93348f5672577ac3e1a154c9568225a2b2fabdffd599a`；不能把它们等同。首次最终复查 `cmp` 退出 1，只发现 `git status` 摘要变化，新增 `hv-generate` 未跟踪源路径，受审计源文件与发布元数据摘要均未变；未重置任何内容。以新快照作参照再跑 v2 后 `diff -u` 退出 0；旧源码和 `.Next` 状态证据范围见快照。完整冻结源码包没有经本会话重新下载或核验。

**正式本地验证。** 2026-12-02 UTC 07:14:51–07:14:59，固定 cwd 本目录，`bash reproduce.sh > logs/final-local-cpu-v2.log 2>&1` 返回 0；脚本逐条记录命令、cwd、起止、elapsed、退出码。依赖 CPython 3.12.15、CPU PyTorch 2.8.0、Cargo 1.99.0，`uv pip check --offline` 10 个包通过；NumPy 非必需，PyTorch 发出缺失提醒。Rust fmt 首次失败是格式，完成格式化后最终 check 通过。最终 **15 个 Python + 3 个 Rust** 测试通过，无 ignored 或断流；Rust 无 doctest。测试范围和知识边界以 [gate 状态](gates.json) 和 [原始日志](../logs/final-local-cpu-v2.log) 为准。v1 CPU 命令也实际通过，之后仅隔离摘要 `cmp` 失败，上述复查解释其原因并保存原日志。脚本没有条件吞掉失败。

**可观测结果。** 合成 fixture 的 Token CE 7 次更新内 Seed 71 `5.247904→0.777290`、Seed 72 `9.573003→0.205053`；新模型实例恢复后 optimizer 下一步、参数、数据游标及 RNG 一致；另验证 fresh process 恢复参数、游标、随机流。没有正式数据效果、质量阈值或泛化证据。Checkpoint 清理后目录为空；格式拒绝已有目标覆盖和配置/流不匹配，无 crash durability 承诺。原型 README 的诊断命令实际运行成功；随机模型 Round 2 边际约 `−0.001389`，仅为诊断通路示例，不外推到初代。

**明确未执行。** 初代正式/100 步 Checkpoint 读取与机制干预、真实 HV 数据/BPE、共同监督 Mode B、全 Rust head/VJP/cache、下一代 CUDA/Flash/精度实验、约 12M/45M 训练、多 Seed 真实泛化、预算冻结和所有盲测。先获取可信冻结源码发布包和真实非盲研究样本，独立复验，才考虑另获 CPU/GPU/正式预算授权。文件清单用 `shasum -a 256 -c evidence/SHA256SUMS` 验证，不包含虚拟环境、构建缓存和临时目录。
