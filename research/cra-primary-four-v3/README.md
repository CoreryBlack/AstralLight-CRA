# CRA 小学四则 V3 · 共享表示与真实错答反馈

[运行前约定和两次追加说明](protocol.md) · [实测结果](../../experiments/verification/cra-primary-four-v3/README.md) · [逐题计数](../../experiments/verification/cra-primary-four-v3/summary.json)

所有训练、推理、检查与汇总都使用 Rust。模型沿用三个 V2 joint 检查点，单层、单轮、宽度 32、四槽、原词表 14 项、23,023 参数。训练仅取 236 道合成演示题，包括非负加减和乘除逆式，除法限整除。模型接收结构化数字，未测试自然语言、运算优先级、余数或多步表达式。真值由题库给出，训练允许根据真值计算误差，并非只得到对错的一位信号。

## 三阶段

1. [逐位首答与槽位监督](../../crates/cra-general/examples/primary_four/internal/shared.rs) 复用原生 embedding，运算符所在位置加上两个单独的量值输入。首答先生成十位，再用自己的十位生成个位。训练示范使用真前缀，额外抑制只施加在首个实际错位，此处实际与示范前缀相同。在四个槽汇合的 core.pooled 第 0 维施加 Huber 损失，生成时目标为答案除以 10，验算时为答案与猜测之差除以 10。原生 YES/NO 的得分差决定是否采用修正。监督经过 [Trainer](../../crates/cra-general/src/train.rs) 同一次反向传播、裁剪和 AdamW 更新。第 1 至 20 轮使用 V2 提示作为额外数值目标，第 21 至 40 轮按 (41−轮次)/21 衰减，第 41 至 60 轮释放教师，始终保留真实数字和判断标签。无有效提示时回退到示范目标。indirect 对照与 guided 用相同经历，撤掉生成端额外两项损失。solo 从同一个 V2 joint 开始，自行作答，全程不用教师。
2. [连续量值首答与复查](../../crates/cra-general/examples/primary_four/internal/shared/residual.rs) 从 guided 继续，改变输入方式和输出任务。三个连续位置分别为 a/20、b/10、运算符与 z/20，分量通过同一原生词嵌入投影。用原生第 10、11 号 logit 之差乘 10 得到 d(a,op,b,z)。监督 d 接近真实答案减 z。首答取整 d(a,op,b,0)，复查再输入自己的首答 z，拟改为 z 加上取整 d(a,op,b,z)。这个统一约定给定了误差的含义。网络需要学习具体运算。每段开始更新训练错例，段内全批量 L-BFGS 优化 150 步。live 优先用自身有效错答，near 只用相差一的错答，每组共 600 步。每题还从零与真值各训练一次。B、C 保存的是原生参数和重置的 AdamW 状态，不含 L-BFGS 历史。
3. [学习是否改答](../../crates/cra-general/examples/primary_four/internal/shared/residual/gate.rs) 从 live 再做 600 步，得到 continued。把预测的带符号误差单独送回同一冻结 CRA，读取 core.output。用训练集真值、邻错、有效首答的正误标签，通过带正则的最小二乘拟合原 LM 输出的 YES/NO 两行及偏置。gate 用真实标签，shuffled 用打乱后的同一批标签。两者的生成、拟改值和原生主干完全相同。没有单独的校正网络。判断只看误差，无法独立核对原题。研究者仍然规定了复查时机、起点、四舍五入和最多一次改答。数值范围为 00 至 99，越界计错。A 轮非法首答允许从 0 复查一次，B、C 轮非法首答直接失败。

[梯度与交换顺序诊断](../../crates/cra-general/examples/primary_four/internal/shared/residual/audit.rs) 在看到最后结果后追加，仅读取冻结参数。各阶段均不向网络提供两数乘积，不搜索候选整数。A 的全词表贪心解码与 B、C 的连续量值取整单独计分。

## 复现

在仓库根目录运行。训练和评测脚本要求提供新的输出目录，避免覆盖已保存的结果。本次在 Apple Silicon CPU 上用 release、f64 和 Cargo.lock 执行。

```bash
export CARGO_TARGET_DIR="$PWD/target/primary-four-v1"
cargo build --release --locked -p cra-general --example primary_four
cargo test --release --locked -p cra-general --example primary_four
cargo test --release --locked -p cra-general --lib

base=experiments/runs/cra-primary-four-v3
exe="$CARGO_TARGET_DIR/release/examples/primary_four"
"$exe" internal shared ask "$base/37/guided.ckpt" 3 × 6
"$exe" internal shared residual ask-gate "$base/37/judges/gate.ckpt" 3 × 6
"$exe" internal shared residual ask-gate "$base/37/judges/gate.ckpt" 6 × 3
bash research/cra-primary-four-v3/eval.sh "$base" target/v3-independent-eval
cmp experiments/verification/cra-primary-four-v3/summary.json target/v3-independent-eval/summary.json

# 可选，从 V2 重新训练
bash research/cra-primary-four-v3/train.sh experiments/runs/cra-primary-four-v2/confirmed target/v3-retrained
bash research/cra-primary-four-v3/eval.sh target/v3-retrained target/v3-retrained-eval
```

原生检查点共用相同形状，需按对应阶段选择命令。gate 和 shuffled 用 residual ask-gate，live、near 和 continued 用 residual ask，逐位模型用 shared ask。验证目录中每个种子的 checkpoints.sha256 在对应运行目录校验。复现时跨平台浮点差异可能影响输出，尤其是 L-BFGS 的步长搜索。
