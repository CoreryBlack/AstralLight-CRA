# CRA V5 · Autonomous Cognitive Diagnosis & Reconstruction

**自主认知诊断与重构**　立项日期 2026-12-28

> 记住自己如何思考，才能修正自己如何思考。

研究目标是让同一个认知个体在无人指出故障位置的条件下，从行为和计算历史中辨别异常、查找成因、选择行动，并在独立任务上验证修复和知识保持。历史是一类带来源的证据。应当允许恢复、否定、限定适用范围以及保留未知。

[第一阶段方案](protocol-5.1.md) · [V5.1 实测](../../experiments/verification/cra-v5/README.md) · [Rust 实现](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/history.rs)

[第二阶段盲测方案](protocol-5.2.md) · [V5.2 实测与复现](../../experiments/verification/cra-v5.2/README.md) · [故障注入与匿名读出](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/history/blind.rs)

[第三阶段主动诊断方案](protocol-5.3.md) · [V5.3 实测与复现](../../experiments/verification/cra-v5.3/README.md) · [Rust 实验设计与定位](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/history/inquiry.rs)

[第三阶段续验方案](learning-5.3.md) · [从实验前后变化学习提问与证据判断](../../experiments/verification/cra-v5.3-learning/README.md) · [Rust 学习与重放](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/experience.rs)

[连续误判与反例实验](doubt-5.3.md) · [提问策略切换复核](reconsider-5.3.md) · [两批结果和可复现记录](../../experiments/verification/cra-v5.3-doubt/README.md) · [Rust 反例实验入口](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/experience/doubt.rs)

## 分期计划

| 阶段 | 优先级 | 交付和验收 | 进度 |
|---|---|---|---|
| V5.1 轨迹与快照 | P0 | 比较记录开关、冻结输出、压缩、检索和回退区分能力 | 已实现，证据范围见报告 |
| V5.2 四类故障盲测 | P0 | 状态改变只由环境侧记录，不把故障编号、注入参数、未来答案或试验分支泄露给个体 | 已完成盲测，成长误报仍高 |
| V5.3 主动实验与盲定位 | P0 | 检验自选实验、通道排名、报警和成长误报 | 反例复核弱损坏 335/384 排第一，279/384 指对。改进主要来自观察方法。提问切换尚未超过相同观察下的旧提问 |
| V5.4 修复路径对照 | P0 | 按相同经历和预算比较不同动作的修复、回归和成本 | 待实施 |
| V5.5 自主修复与保持 | P1 | 撤去外部诊断提示，观察选择策略能否随经验提升，验证旧能力保持与陌生题迁移 | 待实施 |
| V5.6 连续成长 | P1 | 在同一个体上连续经历学习、损坏、环境变化和新旧知识冲突，撤掉教师及校正网络 | 待实施 |

四类待检验解释分别为 A 结构受损、B 历史知识错误、C 环境规则变化、D 关系缺失。关键反例是在相同错误表象下，恢复历史有时正确，有时会恢复旧错误。若所有可用观察完全相同，应当允许个体保留多种解释。诊断基准需要同时测量信息可得性和判断质量。

恢复旧状态、降低关联影响、重建连接、换路径、求取外部证据、暂不修改均可纳入未来动作对照。独立评测可以报告 ΔQ − λ₁C修复 − λ₂C回归 − λ₃C记忆 及其各分项，不能按故障类别硬编码动作，也不能用这套外部评分代替个体学习选择。长期保留更深的问题，当记忆与局部修补都不足以支持新任务时，个体怎样识别自身架构的限制，并验证重新组织计算结构的价值。

## V5.1 轨迹契约

1. 每份快照属于一个种子和一个模型版本。manifest.json 含父版本、模型与策略文件摘要、关系来源表、门槛、时间、事件及索引摘要。V4 的五个后继是平行分支。
2. events.jsonl 每行一条经历。X 为 input，顺序为左值、运算符编号、右值，编号 0 至 3 依次对应加减乘除。H 为 action.steps 中实际前向的 frame.state。pre_rms、read_rms、post_rms 记录四槽各自的写前、读出和写后 RMS，pair_gate、pool 以 0 至 255 量化。channels 为四槽写入差的逐维均值，slot_write 是可选的 4×32 逐槽写入。解码方式为 codes 乘 scale。
3. A 为 action，包括实际首答、拟改值、控制组判断、是否采用及最终输出。每个步骤的 source 指向本事件更早的步骤，Relation.link 索引本版本 policy.links，expected 是路径假设值。LegacyJudge 只记录 V4 同步计算的对照判断。记录器校验每一帧与真实执行输入和输出一致。
4. 预期量值为 forecast。环境结果 Y 在提交后才附入 feedback.observed。Δ 同时保留实际值减连续预期、实际值减提交整数两种口径。无效输出的整数差留空。交互查询反馈为空，题库确认带来源和对错。没有将历史答案或复查提议视为未经验证的事实。
5. index.json 按题面保存每行字节偏移与长度。当前每个版本每个输入只出现一次，重复输入拒绝覆盖。跨版本按版本与题面检索。当前覆盖单步题的一次完整求解及其内部复查，未建设长期流式事件库。详细写入按整份快照选取，在线策略尚待验证。

## 复现

在工作区根目录操作。打包版本也从根目录执行。Rust 依赖由 Cargo.lock 固定。复现脚本解包 V4 至独立目录，避免覆盖当前源码。使用新输出目录。

```bash
export CARGO_TARGET_DIR="$PWD/target/primary-four-v5"
bash research/cra-v5/replay.sh archive target/trace-replay
exe="$CARGO_TARGET_DIR/release/examples/primary_four"
"$exe" internal shared residual paths trace get target/trace-replay/snapshots/23/parent 1 + 4
"$exe" internal shared residual paths trace get target/trace-replay/snapshots/23/located 1 + 4
"$exe" internal shared residual paths trace measure target/trace-replay/snapshots
model=target/trace-replay/v4/experiments/runs/cra-primary-four-v4/23
"$exe" internal shared residual paths trace ask "$model/located.ckpt" "$model/located.policy.json" 1 + 4
cargo test --release --locked -p cra-general --example primary_four
cargo test --release --locked -p cra-general --lib
```

原始 V4 完整归档位于 experiments/runs/cra-v5/baseline/v4.tar.gz。工作机上已设置只读及 macOS 用户不可变标记，跨平台复制后应再次核对 freeze.sha256。基线实测材料和模型未改写，当前工作树在算术示例中增加了记录钩子。Metal 后端保留。此阶段未训练、扩模或运行修复。
