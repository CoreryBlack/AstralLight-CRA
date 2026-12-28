# CRA 四则 V4 · 操作间的关系、写入通道和 M5 训练

[实测报告](../../experiments/verification/cra-primary-four-v4/README.md) · [方案及追加实验](protocol.md) · [Rust 入口](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths.rs)

本实验从三份 V3 gate 继续。每份原生 CRA 有 23,023 个参数。初答仍用两个原生 logit 的差表示连续数值，四舍五入为 00 至 99 的整数。只接收结构化单步任务，二步题由外部给出顺序。上次独立校正器不参与本次训练或推理。

## 运行

在仓库根目录执行。训练需要 Apple Silicon、含 Metal 框架的 macOS SDK、clang、Rust 和 Cargo。实测使用 rustc 1.99.0 和 Apple M5，10 个 GPU 核心。Metal 通过系统运行时编译，不要求单独安装 metal 命令。源码包使用 Cargo.lock，依赖缓存不随包分发。只有 CPU 的设备可单独编译 Rust 示例并用已保存模型推理和复核。

```bash
export CARGO_TARGET_DIR="$PWD/target/primary-four-v1"
repo=research/cra-primary-four-v4
base=experiments/runs/cra-primary-four-v3
run=experiments/runs/cra-primary-four-v4
exe="$CARGO_TARGET_DIR/release/examples/primary_four"
bash "$repo/build.sh"
cargo test --release --locked -p cra-general --example primary_four
cargo test --release --locked -p cra-general --lib

# 对比同一次作答的原始值、复查提议、路径证据及保守版本
"$exe" internal shared residual paths safe "$run/11/located.ckpt" "$run/11/located.policy.json" 6 + 6
"$exe" internal shared residual paths ask "$run/37/located.ckpt" "$run/37/located.policy.json" 3 × 6

# 复核保存的所有组，输出目录必须是新目录
bash "$repo/eval.sh" "$base" "$run" target/v4-eval
cmp experiments/verification/cra-primary-four-v4/summary.json target/v4-eval/summary.json

# 重新训练和评估，计时每次都会变化
bash "$repo/train.sh" "$base" target/v4-retrain
bash "$repo/eval.sh" "$base" target/v4-retrain target/v4-retrained-eval
```

## 代码与边界

- [关系发现](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/relations.rs) 将得到正反馈的事件写为算子编号和三个数值角色。只有共同出现过的、数值互异的三元组能提出角色映射。代码从相同数值的位置读取映射，不查算子配对表。发现与确认按三元组隔离。少于两组独立支持或遇到已知反例就放弃。未观察的结果不当反例。通用的三角色表示、精确匹配和保留条件是实验者设定的。测试环境负责生成标签、跳过不合法的输入和确保跨集合隔离。
- [写入重训](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/fit.rs) 四槽共用 32×32 的写入矩阵。把有分歧且有真实错答反馈的训练题加权。比较错误损失和已正确题输出对不同矩阵行的敏感度，按比值选前 16 行。单独的随机 16 行及全通道用于对照。此处定位的是通道，不等同于定位某一个槽或证明该通道是病因。
- [GPU 路径](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/engine.rs) 缓存单轮模型冻结的读出、写门及固定投影。每次迭代重新计算四个槽的写入影响、汇合权重、数值损失和矩阵梯度，更新写回原生权重。Rust 负责 L-BFGS、线搜索、检查点和验证。[Metal 内核](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/fit.metal) 由轻量 [Objective-C 桥接进程](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/host.m) 调用。GPU 不可用时训练报错，不会静默切回 CPU。优化时每批 1180 条记录，完整模型参数与重置的 AdamW 状态一起保存，不含 L-BFGS 历史。
- [复查](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/policy.rs) 只使用一次原生残差提议，不枚举答案。将首答和拟改值分别代入发现的关系，用同一模型独立重算。按训练例的有害改动校准门槛。policy.json 保存关系和门槛，绑定模型指纹，单独的权重不包含这份外部记忆。[保守检查](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/guard.rs) 额外去掉同题重放和重复查询。
- [定位盲测](../../crates/cra-general/examples/primary_four/internal/shared/residual/paths/diagnosis.rs) 对每个可能的通道试做局部一阶修正，通过另一批记忆样本的实际前向结果决定是否保留。测试只统计效果，不参与拟合。盲测使用独立一次性副本，不改动已保存模型。
