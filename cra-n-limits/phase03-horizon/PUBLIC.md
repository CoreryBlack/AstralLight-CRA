# 公开快照的范围与使用方法

[中文入口](README.md) · [English](README.en.md) · [研究结论](reports/FINDINGS.md) · [预登记](cfg/PREREGISTRATION.md)

## 本目录可以独立完成什么

- `bash verify.sh` 仅使用已发布文件。从逐个体数据独立计算均值、置信区间、精确符号交换检验和 Holm 校正，核对登记结论与失败案例。这个步骤不运行训练，也不读取本地原始封包。
- 按入口安装锁定依赖后，`bash setup.sh` 使用 Rust 生成器和原实验的课程编排重建 20 个主检验种子和 20 个复核种子，逐文件校验 [680 项 SHA-256](provenance/instances.sha256)。训练和评分使用不同进程。
- `python3 rerun.py math work/compare --methods CRA Post Quick Tf TfPrior` 从同一个初始种子开始重新训练，写入新的目录。可选任务为 `math`、`switch`、`late`。`--batch replica` 使用独立复核，`--seed` 指定该批种子，`--all-seeds` 遍历该批 20 人。完整方法名和每个条件的时钟见 [示例清单](provenance/expected/main/2666886717/run.json)。直接指定方法时去掉预算前缀，如 `LongContrastScopeDelayed`。
- `--budget K` 的原实验上限为 480 亿条进程退休指令，含影子训练和选择成本。默认 `--mode repeat` 用已登记的学习步数核对六份部署、训练轨迹与末次预测，适合验证确定性。`--mode meter` 重新按本机指令消耗决定训练长度，结果可能不同。`--budget F` 固定两个任务各 2,048 次活动更新，仍单列额外计算。详见[预算复测](reports/METER.md)。
- `python3 scripts/export_demo.py 运行目录 新目录` 只导出与已发布摘要相符的本地复训模型和显示编码。`tmp/engine/cra-horizon-demo 新目录` 从标准输入逐行读取 JSON。加减输入为 1 到 64 位等宽非负数字串，运算结果需能在原宽度内表示。换课后使用匿名符号，禁止把它解释为普通加减。推理时不读取训练包或评分数据。
- `work/`、`instances/` 和 `tmp/` 保存本地运行产物，均不纳入 Git。

| 方法 | 对照条件 |
|---|---|
| CRA | 用个人历史修正长试训选择 |
| Quick / Post | 按第 8 步 / 第 232 步的表现选择 |
| Free / Hold | 固定图并将余下预算用于训练 / 支付比较成本但固定图 |
| Control | 关闭类间分离项 |
| Tf / TfPrior | 同图 Transformer / 键对齐写入前状态的同图 Transformer |
| TfFree / TfPriorFree | 固定图版本 |
| TfPost / TfPriorPost | 长试训选择版本 |
| Direct | 直接 Transformer |

测试训练入口、核心和部署程序时，在本目录执行以下命令。

~~~sh
source env.sh
cargo test --release --offline --locked --lib --tests
cargo test --release --offline --locked --manifest-path vendor/cra-general/Cargo.toml --lib
cargo build --release --offline --locked --manifest-path demo/Cargo.toml
~~~

## 公开证据与本地档案

- CRA 活动神经参数上限 2,407，含 2,175 个核心参数和最多 232 个图权重。影子分支、历史、读出中心及优化器成本详见[资源报告](reports/RESOURCES.md)。
- 每个正式种子共 219 个拟合条件，40 个种子共 8,760 个。公开入口可重建每个种子的 197 个当前条件，其中 K 为 116 个、F 为 81 个。另 22 个条件来自 006 和 007，保留其数据及比较结果，复训还需对应历史程序。
- [逐种子证据](evidence/)含成绩、选择、资源、错误与曲线。[主检验](reports/analysis/main/)和[独立复核](reports/analysis/replica/)含配对数据和分层结果。开发组单列。[补充分析](review/)选取分析代码、预先方案与审计表。
- [本次发布清单](SHA256SUMS)覆盖本目录受版本管理的文件，清单自身除外。`provenance/` 下的[原始目录](provenance/local.sha256)、[预登记冻结](provenance/freeze.sha256)、[正式封包](provenance/archives.sha256)与[交付包](provenance/delivery.sha256)清单记录原始对象的摘要。`review/` 中的历史清单也采用原目录布局。
- 完整原始封包、训练材料、历史权重、预编译程序和部分大体积中间表留在本地。报告中的完整归档流程与部分审计脚本依赖这些材料。请用本页命令复训本次公开快照。`integration/` 保留当时的移植补丁，独立构建已直接使用对应核心，无需对仓库根目录打补丁。
