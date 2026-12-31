# CRA-UCB V1 · 三轮开发实验

[第一轮 · 数值关系](round1/README.md) · [第二轮 · 组合迁移](round2/README.md) · [第三轮 · 自主结构与证据边界](round3/README.md)

这里保存三个开发种子下的 Rust 工程、各轮预登记、生成数据、原始清单和统计报告。CRA-N-Full 采用集成版本，稳定版仍见仓库根目录。第三轮在一类四次关系上发现了可迁移计算图，继续动态演化没有显示独立准确率收益。原始 Full 没有显式未知输出。第四轮正式检验尚未开展。

|阶段|统计、曲线、消融|预登记|
|---|---|---|
|T1–T3|[第一轮结果](round1/reports/REPORT.md)|[协议](round1/PROTOCOL.md)|
|T4–T5|[第二轮结果](round2/reports/REPORT.md)|[协议](round2/PROTOCOL.md)|
|T6–T7|[第三轮结果](round3/reports/REPORT.md)|[协议](round3/PROTOCOL.md)|

## 复核

仅查看代码和报告时建议使用单分支克隆。默认克隆也可能下载独立数据分支。检查点与轨迹位于 [data/cra-ucb-v1-dev](https://github.com/CoreryBlack/AstralLight-CRA/tree/data/cra-ucb-v1-dev)，合计约 698 MiB 压缩数据。各轮文档中的原始运行目录链接需在本地还原后使用。请在新克隆中预留至少 5 GiB，使用支持进程指令计数器的 macOS 环境。发布副本通过各轮 .cargo/config.toml 单独设置 build-dir，避免 Cargo 误用同名库的旧缓存。复核使用 Rust 1.101.0。

```sh
git clone --single-branch --branch main https://github.com/CoreryBlack/AstralLight-CRA.git
cd AstralLight-CRA/cra-unified-benchmark
bash restore.sh
for d in round1 round2 round3; do
  (cd "$d" && cargo fetch --locked && bash rescore.sh independent-check)
done
```

恢复脚本固定数据提交，按归档 SHA-256 验证后解包，拒绝覆盖已有文件。随后按原始三轮清单逐项核对。运行脚本所需的父检查点已保留。freeze.sha256 记录最初采集的完整本机工作区快照，仓库仅发布复核需要的文件，未包含该清单里所有本地历史文件和系统元数据。原始审计日志保留当时的构建路径。

## English

This development snapshot covers three paired seeds across T1–T7. The integrated CRA-N-Full reused a generated graph in one fourth-to-fifth-degree transfer case. Continued dynamic updates showed no independent accuracy gain. The original model could not explicitly abstain. Formal replication is pending.

Use the single-branch clone above for code and reports. Run the remaining commands in a fresh clone to restore the pinned data branch, verify the manifests and rescore all three rounds. The experiment counters require macOS. The original acquisition manifest also lists historical files outside this reproducibility bundle.
