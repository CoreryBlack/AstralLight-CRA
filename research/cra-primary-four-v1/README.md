# CRA 小学数学与研究记录

2026 年 12 月 28 日。研究方向从扩大预训练转到对照示范和强化学习。第一轮只测单步非负整数加减乘除，尚未涉及余数、负数、应用题或多步推理。

## 从何处阅读

- [研究纪要与主要结论](history.md) 依照 58 条用户消息分段，保留研究方向的变化、反例和未解决问题。
- [本地原文目录](archive/README.md) · [完整对话](archive/conversation.md) · [结构化时间线](archive/conversation.jsonl) · [模拟数据说明](archive/evidence/README.md)。本地材料含个人内容，不随 Git 提交。原文截止本次归档请求，当前实验另见报告。
- [训练和留出题报告](../../experiments/verification/cra-primary-four-v1/README.md) · [评测协议](protocol.md) · [训练和推理入口](../../crates/cra-general/examples/primary_four.rs) · [结构化对照](../../crates/cra-general/examples/primary_four/relations.rs)。

## 结果摘要

三个种子在相同的 47 道留出题上，强化后分别独立答对 14、18、8 道。追加示范分别答对 15、17、9 道。只给整题对错反馈暂未带来稳定提升。结构化关系记忆使用预先提供的数值和乘积特征，枚举全部两位候选时答对 47 道。应保持两种成绩分列。

## 复查与继续使用

仓库根目录下运行。实际执行用 Rust 1.99.0，CPU，离线依赖。标准库 Python 只核对文件，不参与模型训练和推理。

```sh
export CARGO_TARGET_DIR="$PWD/target/primary-four-v1"
cargo +1.99.0 build --locked --offline --release -p cra-general --example primary_four
cargo +1.99.0 test --locked --offline --release -p cra-general --example primary_four
exe="$CARGO_TARGET_DIR/release/examples/primary_four"
run=experiments/runs/cra-primary-four-v1
report=experiments/verification/cra-primary-four-v1
"$exe" ask "$run/rl/end.ckpt" 7 × 9
"$exe" solve "$run/rl/end.ckpt" "$report/relations.json" 7 × 9
"$exe" eval "$run/rl/end.ckpt" test
python3 research/cra-primary-four-v1/verify.py
```

`ask` 显示神经模型独立生成。使用符号 +、-、×、÷，两个参数为 0 到 99 的整数。输入接口不保证超出训练范围的题有效。`solve` 另外显示五个候选、经关系记忆校验的结果以及独立枚举结果，空值为弃答。

复跑新种子时使用未占用的编号。以下命令会训练并创建新目录。已有运行会因目录冲突退出。

```sh
bash research/cra-primary-four-v1/replicate.sh 101
```

监督、追加示范、追加强化分别保留末步检查点和 AdamW 状态。关系记忆可通过 `"$exe" fit-relations NEW_FILE` 单独重建。基础神经模型使用新的 14 项词表，以免旧语料和词表改变这个受控实验。旧 C0 权重和认知模拟快照保持独立。
