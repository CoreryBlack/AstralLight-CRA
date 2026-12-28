# CRA 小学数学 V2 · 让模型判断自己写出的答案

2026 年 12 月 28 日。 [主要结果](../../experiments/verification/cra-primary-four-v2/README.md) · [实验协议与追加项](protocol.md) · [V1 对照](../cra-primary-four-v1/README.md) · [对话和研究史](../cra-primary-four-v1/history.md)

目标是同时撤掉两项帮助。第一项是人工构造的数值乘积。第二项是把许多答案送去检验再挑选。为分辨原生能力和新增读出的效果，分别保存神经网络的首答、对首答的判断、根据判断决定是否修改的答案，以及总是校正一次的答案。每题只生成一个首答。

## 代码和信号

1. [Rust 入口](../../crates/cra-general/examples/primary_four.rs) 复用 V1 的题目划分和两位自由生成。以 11、23、37 号种子的监督终点恢复模型和 AdamW 状态。每次只看题面，无真值前缀。加减只到 10，乘法为 0 至 9，除法限精确整除。
2. [同权重判断](../../crates/cra-general/examples/primary_four/internal.rs) 让模型先回答。用训练题反馈形成一对判断样本。答对时配一个近错答案，答错时配上真实示范。两个分支都看同一条示范和一对作答，第二个分支对每一对以 1/2 概率同时翻转标签。由真实组生成共享记录，打乱组没有自行采样另一套经历。依次用每批 16 题、30 轮、450 次更新、学习率 0.0003 继续训练。训练时目标是答案两位和两个判断的交叉熵，属于反馈监督，不是再做一次策略梯度。
3. [新增数值读出](../../crates/cra-general/examples/primary_four/internal/field.rs) 不读取 V1 的关系记忆。冻结主干以后，取它在 236 道训练题上的贪心首答及实际正误，和原始示范一起学习。每个运算符寻址一个同构单元，34 个参数，四个共 136 个。单元间未预设逆运算对应。原生 23,023 个参数保持冻结。读出直接看到原始量值，因此含有数位转整数的先验，看不到网络隐藏态。
4. [统计核对](../../crates/cra-general/examples/primary_four/internal/summary.rs) 在全部作答已确定之后才合并分支、比较真值并评估局部斜率。评测中的真答案和邻近错答分别用于独立诊断，不返回给答题过程。

### 原生判断与校正的区别

原生输出先编码左右操作数的十位、个位和最后的运算符，再独立生成两位答案。为了在原网络的 7 个位置内同时容纳提议和判断，判断序列将运算符放在首位，左操作数保留两位，右操作数压缩为一个 0 至 13 的标记，随后给两位首答。仅在判断位置比较两个固定标签。判断分支与生成分支共享全部权重。门控模式在模型拒绝首答时才采用校正值。报告工具也单独输出无条件校正的对照，不能把它计为门控成功。

### 数值读出学什么

记 $u=(a,b,z)/10$，其中 $z$ 是当前提议。每个单元使用相同的标量网络

$$
F(u)=c+w^T u+\sum_{i=1}^{6}v_i\tanh(c_i+W_i^T u),\qquad
g=\partial F/\partial u_3 .
$$

输入没有两两乘积、对数、倒数、乘法表或针对四种运算的专用求解公式。权重和神经元之间仍有普通的浮点乘法。示范和正确作答最小化 $F^2$，错答最小化 $\max(0,0.05-|F|)^2$。正示范上约束平均 $g$ 接近 1，抑制恒零解。另有 $10^{-10}$ 的二次参数惩罚。每次拟合最多进行 400 次阻尼 Gauss–Newton 尝试，训练起点与接受更新数记录在各目录的 fit.json。

推理在首答处用一次局部线性化得到 $\operatorname{round}(z-10F/g)$。斜率绝对值小于 $10^{-8}$、无法得到数字首答或结果越出 0 至 99 时，弃答并按错误计。不做迭代搜索、候选排序或反复验证。此近似在远离真值或局部导数过小时可能失效。数值单元“接受”某个答案的定义是校正后舍入回原值，与原生二分类器独立。

| 档名 | 使用的训练信息 |
|---|---|
| affine | 同一读出只保留线性项，使用示范 |
| demos | tanh 读出，仅示范 |
| feedback | 示范和原生首答的实际对错，主要结果 |
| shuffled | 同样的示范与首答，在同运算内打乱反馈 |
| receipts | 仅用原生首答与实际正误，先前主干仍接受过示范 |
| guided | 追加实验，用训练示范给出偏差的方向和大小，最小化 $[F-(z-t)g/10]^2$，其中 $t$ 是训练标签 |

single 固定一个初始点。robust 对每个运算用六个固定初始化，仅按训练目标取最小者。后者在开发集观察到不稳定之后加入。两者推理开销相同。每组都报告所有主干种子。没有在测试题上选择网络。实验并未去掉数值尺度、运算符寻址、整数舍入、平均导数约束或局部校正先验。

## 从存档加载

在仓库根目录执行。实测工具链为 Rust 1.99.0。V1 的所有原始检查点均保留在各自目录。

```sh
export CARGO_TARGET_DIR="$PWD/target/primary-four-v1"
cargo +1.99.0 build --release --offline --locked -p cra-general --example primary_four
cargo +1.99.0 test --release --offline --locked -p cra-general --example primary_four
exe="$CARGO_TARGET_DIR/release/examples/primary_four"
run=experiments/runs/cra-primary-four-v2/confirmed
report=experiments/verification/cra-primary-four-v2
"$exe" internal ask "$run/11/joint.ckpt" "$report/11/robust/feedback.json" 66 ÷ 6
"$exe" internal report "$report" | cmp - "$report/summary.json"
```

输出 first 为原生两位首答，native_accept 为同一模型的判断，gated 表示按判断是否校正，one_correction 表示固定一次校正。只支持符号 +、-、×、÷。参数须为非负整数，左边最多 99，右边最多 13，除数不能为零。接口不保证负数、非整除或越界问题的数学有效性。

## 完整复跑

需要上轮三个 sft.ckpt。以下命令实际更新参数，新运行和评测目录都应使用未占用的名字。训练脚本同时跑三个种子，所有脚本都使用上面的可执行文件。

```sh
work=experiments/runs/cra-primary-four-v2/new-run
scripts=research/cra-primary-four-v2
bash "$scripts/train.sh" "$work"
bash "$scripts/fit.sh" "$work"
bash "$scripts/eval.sh" "$work" "$work-report"
cmp "$work-report/summary.json" "$report/summary.json"
```

每个种子目录里 receipts.jsonl.gz 的每行依次记录更新前步数、运算编号、左右数值、生成的两个标记、真实对错、另一项判断输入、是否翻转该对标签。运算编号 0、1、2、3 依次指加、减、乘、除。

