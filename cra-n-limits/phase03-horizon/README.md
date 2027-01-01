# CRA 008 · 长期结构选择

**简体中文** · [English](README.en.md)　|　[研究结论](reports/FINDINGS.md) · [全报告](reports/REPORT.md) · [失败案例](reports/CASES.md) · [预登记](cfg/PREREGISTRATION.md)

同一个体能否从选错结构的后果中学会区分短期学习速度和长期泛化潜力？这份独立 Rust 工程保留了训练、推理、反馈生成与独立评分代码。核心在 [vendor/cra-general](vendor/cra-general/src/)，没有覆盖仓库根目录的稳定模型。

每个体有 4 次结构竞争。每次从相同状态分出两路，各训练 376 步。第 232 步承诺选哪一路，随后两路继续学习 144 步。后续成绩用于修订下一轮的判断，不能回头改这一轮的选择。候选编辑空间由人设计，详见[架构与限制](reports/ARCHITECTURE.md)。

## 两批各 20 个种子的结果

在相同指令预算下，CRA 与使用相同计算图的 Transformer 有 24 项预登记泛化比较。两批共同通过 7 项非劣检验，其中 4 项达到严格优胜，均发生在换课后与固定图 Transformer 的比较中。已有能力保护通过 17/27。整体追平仍缺少证据。

个人历史改变了 480 次决定中的 43 次。只反转当次决定并继续训练，历史改判带来 5 次提高、34 次同分、4 次下降。两批尚未共同证实个人历史有稳定的独立收益。[贡献分解](reports/CONTRIBUTIONS.md) · [逐步选择](reports/SELECTION.md) · [保持](reports/RETENTION.md) · [重新计量](reports/METER.md)

## 只核验报告

在仓库根目录进入本目录。以下命令使用 Python 3 标准库和 shasum，无需训练或下载数据。

~~~sh
cd cra-n-limits/phase03-horizon
bash verify.sh
~~~

它校验本目录公开文件，检查报告数值，并从两张逐种子表独立复算每批 316 项检验，与归档统计表逐字节比较。下载仓库后可在本机打开 [explorer.html](reports/explorer.html)、[sets.html](reports/sets.html) 和 [stability.html](reports/stability.html) 查看交互图。

## 从种子复训并直接推理

以下命令均在本目录内运行。原机为 Apple Silicon Mac，训练使用 macOS 进程指令计数。需要 rustup、支持 Rust 2024 的工具链及 Python 3。若要复现精确轨迹，请先对照[原机与编译器版本](cfg/hardware.txt)。首次用 Cargo 获取锁定依赖。后续构建均使用离线模式。

~~~sh
cargo fetch --locked
cargo fetch --locked --manifest-path demo/Cargo.toml
cargo fetch --locked --manifest-path vendor/cra-general/Cargo.toml
bash setup.sh
python3 rerun.py math work/compare --methods CRA Post Quick Tf TfPrior
python3 scripts/export_demo.py work/compare/2666886717/K-LongContrastScopeDelayed work/demo
echo '{"kind":"calculate","left":"1000","op":"-","right":"0001"}' | tmp/engine/cra-horizon-demo work/demo
echo '{"kind":"remember","a":8,"b":3,"delay":32}' | tmp/engine/cra-horizon-demo work/demo
~~~

`setup.sh` 从种子重建 40 份实例并核对 680 个文件。`rerun.py` 每次要指定新的输出目录，从初始化开始训练。训练进程不接收考题、评分密钥或预期模型摘要。Rust 推理完成后，由独立评分程序检查逐题输出。`same` 表示训练文件和预测均与归档哈希一致，答错的模型也能精确复现。示例个体应显示 `0999`，再读回 `[8,3]`。显示程序只加载本地复训的权重和编码表。

下面这次换课包含失败案例。原始 CRA 的 `new_Mixed` 是 0/48，Post 和单点反转对照均为 48/48。

~~~sh
python3 rerun.py late work/reversal --batch replica --seed 1669289988 \
  --methods CRA Post LongContrastJointLateScopeFlip1Delayed
~~~

[命令与数据范围](PUBLIC.md) · [训练入口](src/bin/horizon.rs) · [推理入口](src/bin/assess.rs) · [评分器](audit/exact.rs) · [许可证](LICENSE)
