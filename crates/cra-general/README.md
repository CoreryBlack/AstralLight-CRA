# 通用 CRA Rust 原生实现

`cra-general` 是单轮、任务无关的 CRA core 及其因果 LM 集成的 Rust 实现：`f64`、CPU、行主序，运行时零外部依赖，crate 内 `#![forbid(unsafe_code)]`（`src/lib.rs:1`）。crate 版本 `0.1.0`，作为 workspace 成员登记在仓库根 `Cargo.toml:2`。

前向、反向、离散 top-k 选择、next-token 交叉熵、AdamW 与训练循环全部在 `src/` 内用 Rust 实现；没有任何 Python 调用、FFI、`build.rs` 或 `extern "C"` 面（`src/lib.rs:13-14`）。本 README 只描述已实现的行为和实际执行过的门禁结果，不包含性能基准，也不对训练效果作超出所测合成任务的结论。

## 1. 定位（Rust 是主实现；Python 仅一次性夹具/前期验证）

- **Rust 是主实现。** 模型前向、tensor 级反向 tape、27/31 参数命名空间、判定错误消息、优化器与训练器都以 Rust 代码为准。
- **Python 只用于两件事：**
  1. 离线、一次性生成 committed 数值夹具 `tests/fixtures/*.json`（`tools/generate_fixtures.py`）。该脚本不是 Cargo target，CI/测试不调用它。
  2. 设计阶段的前期校准与探针（`research/general-cra` + torch 2.8.0），其数值被固化进 `tests/fixtures/training_calibration.json`。
- **测试不执行 Python。** `tests/support/mod.rs:1-13` 明确说明：夹具按数据读取，Rust 实现与之比对，模块中没有任何 Python 执行路径。
- **夹具可复现。** `tools/generate_fixtures.py --check` 会在临时目录重生成两次、要求两次逐字节一致，再与 committed 文件及 manifest 的 SHA-256 比对（`tools/generate_fixtures.py:24-30`）。
- **不依赖同仓其他 crate。** `Cargo.toml` 只有 `[package]` 与 `[dev-dependencies]`（`serde`、`serde_json`）；后者仅供 `tests/support` 读取夹具，运行时无第三方依赖，也不依赖 `cra-reference`/`cra-models`/`cra-gpu`/`cra-data`。

## 2. 架构与模块（引用实际文件）

### 2.1 Core 数据流

```text
Batch.x [B,T,D]
  -> 校验 (x 形状 / 参数有限性 / mask / valid x 有限)   src/core/mod.rs:261-339
  -> padding 置精确 0 的 cleaned input leaf              src/core/mod.rs:328-347
  -> address / content 投影（仅 source 边）
  -> 每个 active target 的 slot 初始化
  -> position 分数 / 权重 / position read
  -> pair 端点分数 -> pair_scores [B,T,S,T,T]
  -> stable top-k -> selected_scores / selected_weights [B,T,S,K]
  -> 仅选中 pair 的 MLP -> pair_read
  -> read gate / pair gate
  -> write gate + pool -> pooled
  -> residual -> output [B,T,D]
```

### 2.2 LM 数据流

```text
token_ids [B,T]
  -> 仅 valid 行 gather token/position embedding
  -> clean_inputs [B,T,W]（padding 行精确 0）
  -> 单轮 causal core
  -> 仅 valid 行 lm_head
  -> logits [B,T,V]（padding 行精确 0）
```

节点名固定为 `token_embedding_rows`、`position_embedding_rows`、`embedding_sum`、`clean_inputs`、`logits` 与 `core.*`（`src/lm/mod.rs:273-288`、`:356`）。`core.*` 由共享 builder 以 `prefix = "core."` 注册。

### 2.3 模块表

| 路径 | 职责 |
|------|------|
| `src/lib.rs` | crate 根：范围/语义/复杂度/检查策略文档、模块声明与 re-export（`src/lib.rs:77-98`） |
| `src/error.rs` | `Error`/`Result`：`Config`/`Shape`/`Value`/`NonFinite`/`NonFiniteParam`/`Index`/`Overflow`（`src/error.rs:28-45`） |
| `src/config.rs` | `CoreConfig`/`LmConfig` 正整数字段校验；`LmConfig::core()` 取 `input_width = width`（`src/config.rs:124`） |
| `src/tensor.rs` | 行主序 `Tensor` 与 bool `Mask`；`numel` 用 `checked_mul`（`src/tensor.rs:17-27`） |
| `src/rng.rs` | FNV-1a-64 名称种子、SplitMix64 流、`uniform(bound)`（`src/rng.rs:25-67`） |
| `src/math/mod.rs` | `softmax_forward`、`masked_softmax_forward`（valid-only 检查与 shift 检查）、`sigmoid`、`inv_sqrt` |
| `src/math/erf.rs` | fdlibm `s_erf.c` 五分支 `f64` 移植；精确 erf 式 GELU 与解析导数 |
| `src/tape/mod.rs` | `Tape`/`NodeId`/`Vjp`/`Check`：建图、命名表、逆序反向、adjoint 惰性分配与零剪枝 |
| `src/tape/ops_elementwise.rs` | Add/Scale/Affine/Mul/BroadcastAdd/BroadcastMul/BroadcastTo/Tanh/Sigmoid/Gelu/ConcatLast/Softmax/MaskedSoftmax |
| `src/tape/ops_index.rs` | Reshape/Permute/GatherRows/ScatterAddRows/GatherLast/SumAxis |
| `src/tape/ops_linear.rs` | 带 bias 的复合 `Linear` 算子 |
| `src/tape/ops_pair.rs` | `MatMul` 与 `OuterAddMasked` |
| `src/masks.rs` | `source_mask`/`pair_mask` 及 source/active/pair-target/端点行列表（`src/masks.rs:1-12`） |
| `src/select.rs` | stable top-k 与 masked-softmax 权重；离散，不在 tape 上（`src/select.rs:1-15`） |
| `src/weights.rs` | `CORE_PARAM_ORDER`（27 键）、LM 31 键、形状校验、`init_core`/`init_lm` |
| `src/core/mod.rs` | `GeneralCra`/`Batch`/`Forward`/`Gradients`/`SelectionTrace` 公开门面与校验顺序 |
| `src/core/build.rs` | 单轮前向建图：edge-only 投影、pair 网格、选择接线、命名节点 |
| `src/core/backward.rs` | cotangent 校验、valid 行 seed、梯度收集、参数/输入梯度有限性检查 |
| `src/lm/mod.rs` | `GeneralCraLm`/`TokenBatch`/`LmForward`；valid 行 embedding 与 head |
| `src/lm/loss.rs` | 相邻 valid pair、数值稳定 CE 与 logits cotangent |
| `src/optim/adamw.rs` | 全局裁剪、解耦衰减、`expm1` 偏差校正、两阶段原子提交 |
| `src/train.rs` | `Trainer`：31 张量构造 AdamW、单步训练、写回权重 |
| `src/checkpoint.rs` | `Trainer` 的自包含二进制 checkpoint：模型、AdamW moments、step、config、FNV-1a-64 校验 |
| `src/main.rs` | `--steps/--seed` 训练 CLI |
| `examples/train_bigram.rs` | 200 步训练示例（独立于 CLI 的小任务） |
| `tests/` | 11 个集成测试文件 + `tests/support` 夹具加载器 + `tests/fixtures/*.json` |
| `tools/generate_fixtures.py` | 离线夹具生成与 `--check` 复现校验 |

### 2.4 关键机制

**tensor 级反向 tape。** `Vjp` 枚举共 24 个变体：22 个可计算算子（elementwise 13、index 6、pair 2、`Linear` 1）加 `Leaf`/`Const`（`src/tape/mod.rs:73` 起）。每个节点保存 label、值（`Tensor` 自带 shape）与 `Vjp`（`src/tape/mod.rs:230-234`）；`Tape::backward` 按创建顺序逆序扫描，零 adjoint 剪枝，父 adjoint 在首次非零贡献时惰性分配（`src/tape/mod.rs:1-27`、`:350-389`）。前向只实现一次，反向不重放前向。建图入口 `Tape::push` 与 `Vjp`/`Check`/算子构造函数是 `pub(crate)`（`src/tape/mod.rs:61-66`、`:264`），公开面是模型级 API，不是通用图 API。

**finite 检查策略。** `Check::Full` 在节点创建时拒绝非有限值并报 `non-finite values in {label}`；`Check::None` 只用于已单独校验的值：core 参数叶子（先逐参数报 `non-finite values in parameter {name}`，`src/core/mod.rs:288-297`）与 LM 的 embedding/head 相关节点（`src/lm/mod.rs:60-69`）。backward 不检查节点值，只检查最终参数梯度与 valid 输入梯度（`src/core/backward.rs:30-35`）。

**edge-only 构造。** position 分数与 pair 端点分数只对合法边做乘法：`GatherRows`(target query) + `GatherRows`(source address) + `BroadcastMul` + `SumAxis` + `Scale(1/sqrt(W))`，再 `ScatterAddRows` 回网格（`src/core/build.rs:477-525`）；pair 网格是掩码外和 `OuterAddMasked`（`src/core/build.rs:739`）。causal future、self、padding 组合从不参与乘法。`forward.json` 的 `v12_core_edge_only_no_overflow` 用 1e308 输入锁死该性质（`tests/fixtures/forward.json`）。

**`Linear` 复合算子。** `y[r,o] = sum_i x[r,i] * W[o,i] + b[o]`；输出检查标签直接沿用 Python `_check_finite` 的名字（如 `slot initialization projection`、`read gate projection`、`pair value pre-activation`、`residual output projection`），避免 `MatMul`+`Permute`+`BroadcastAdd` 在更早的中间节点报错而丢失 Python 的消息（`src/tape/ops_linear.rs:1-14`）。

**stable top-k。** 选择不在 tape 上：`select.rs` 在 `pair_scores` 值上做纯 Rust 选择（ranked key 为 `mask ? score : -inf`、stable 降序、平局按 flat index 升序；比较器先判 `a == b` 再 `total_cmp`，`src/select.rs:7-15`），再用 `GatherLast` 取 `selected_scores`（`src/core/build.rs:777`）。`K = min(pair_cap, T*T)`，invalid 槽权重精确 `0.0`，梯度只经 gather 散射回被选位置。

**掩码。** causal 模式 `visible(t,s) = s < t`，非 causal 模式 `s != t`；`source_mask[b,t,s] = valid[t] & valid[s] & visible`；`pair_mask[b,t,l,r] = source_mask[l] & source_mask[r] & (l != r)`（`src/masks.rs:1-12`）。padding 永不参与边。

**确定性初始化。** 每张量种子为 `FNV-1a-64(relative_name) XOR seed`，独立 SplitMix64 流、行主序、`U(-bound, bound)`；LM 的 `core.*` 张量去前缀取种子，因此与 core 同名张量共享同一流（`src/weights.rs:14-20`、`:254-270`）。全部是整数与四则运算，跨语言可逐位复现。

## 3. 公开 API 与最小用法

### 3.1 公开面

crate 根 re-export（`src/lib.rs:91-98`）：`CoreConfig`、`LmConfig`、`Error`/`Result`、`Masks`、`Parameter`、`Selection`/`select`、`NodeId`/`Tape`、`Mask`/`Tensor`、`CORE_PARAM_ORDER`/`Weights`/`init_core`/`init_lm`。

各模块的主要入口：

- `core`：`GeneralCra::{new, forward}`、`Batch::new`、`Forward::{output, output_node, node, node_value, value, names, selection, backward}`、`Gradients::{input, param, params, node}`、`SelectionTrace`。
- `lm`：`GeneralCraLm::{new, forward, next_token_loss, weights, weights_mut}`、`TokenBatch::from_i64`、`LmForward::{logits, logits_node, value, next_token_loss, backward, loss_and_backward}`、`LmLoss`（字段 `mean`/`supervised`/`cotangent`）、`lm::loss::{targets, loss_and_cotangent}`。
- `optim`：`AdamW::{new, step, values, moments, step_count, restore_state}`、`AdamWConfig`、`Parameter`（`new` 加公开字段 `shape`/`values`/`decay`）、`Moments`（字段 `m`/`v`）、`StepStats`（字段 `step`/`grad_norm`/`clipping_scale`）。
- `train`：`Trainer::{new, train_step, model, config, save_checkpoint, load_checkpoint}`、`TrainConfig`（公开字段）、`StepReport`（字段 `loss`/`supervised`/`grad_norm`/`clipping_scale`/`step`）。
- `select`：`select(grid, mask, rows, n, cap) -> Result<Selection>`；`Selection`（字段 `k`/`n`/`indices`/`valid`/`scores`/`weights`）。
- `masks`：`Masks::build(valid, causal)` 与 `source_mask`/`pair_mask`/`source_rows`/`active_rows`/`pair_target_rows`/`left_endpoint_rows`/`right_endpoint_rows`。
- `tensor`：`Tensor::{zeros, from_vec, shape, data, data_mut, numel, get, is_finite}`、`Mask::{new, shape, data, count, get}`。
- `weights`：`Weights::{from_tensors, tensor, tensor_mut, iter, names, len, validate_core, validate_lm}`。
- `math`：`all_finite`、`sigmoid`、`inv_sqrt`、`softmax_forward`、`masked_softmax_forward`、`math::erf::{erf, gelu, gelu_deriv}`。

关键契约：

- `GeneralCra::new` 只校验 27 键与形状，**不**校验有限性（`src/core/mod.rs:230-245`）；有限性由 `forward` 报 `NonFiniteParam`。
- `Forward` 拥有自己的 tape，因此不存在“脱离 tape 读值”的接口（`src/core/mod.rs:150-155`）。
- `Gradients::node(name)` 对已注册节点物化稠密数组（未触达为精确零），未注册名返回 `None`（`src/core/backward.rs:43-84`）。
- LM 的 `Gradients::input()` 为空 `Vec`（token id 是离散量），`params()` 恰为 31 个 `state_dict` 键（`src/lm/mod.rs:473-484`）。
- `SelectionTrace::shape` 为 `[B,T,S,K]`，`K = min(pair_cap, T*T)`（`src/core/mod.rs:108-120`）。

### 3.2 Core 前向 + 反向

```rust
use cra_general::core::{Batch, GeneralCra};
use cra_general::{CoreConfig, Tensor, init_core};

fn main() -> Result<(), cra_general::Error> {
    let config = CoreConfig::new(2, 3, 1, 2, 4)?;
    let model = GeneralCra::new(config, init_core(&config, 0))?;

    let x = Tensor::from_vec(vec![1, 2, 2], vec![0.1, 0.2, 0.3, 0.4])?;
    let batch = Batch::new(x, None);
    let forward = model.forward(&batch, true)?; // causal
    let output = forward.output().clone();
    let selection = forward.selection().clone();

    let cotangent = Tensor::zeros(vec![1, 2, 2])?;
    let gradients = forward.backward(&cotangent)?;

    assert_eq!(output.shape(), &[1, 2, 2]);
    assert_eq!(selection.k, 2);
    assert!(gradients.param("init_target.weight").is_some());
    Ok(())
}
```

### 3.3 LM forward + 单步训练

```rust
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{TrainConfig, Trainer};
use cra_general::{LmConfig, init_lm};

fn main() -> Result<(), cra_general::Error> {
    let config = LmConfig::new(16, 8, 1, 2, 16)?; // V, W, S, pair_cap, max_tokens
    let model = GeneralCraLm::new(config, init_lm(&config, 0))?;

    let ids: Vec<i64> = (0..64).map(|index| (index % 16) as i64).collect();
    let batch = TokenBatch::from_i64(vec![4, 16], ids, None)?; // None = 全部 valid

    let (loss, supervised) = model.next_token_loss(&batch)?;
    assert!(loss.is_finite() && supervised == 4 * 15);

    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )?;
    let report = trainer.train_step(&batch, 0.05)?;
    assert_eq!(report.step, 1);
    Ok(())
}
```

### 3.4 校验顺序与错误消息

core（`src/core/mod.rs:15-34`，对应 Python `_validate_inputs`）：

1. `x` 为 rank-3 `[B,T,D]`，`B>0`、`T>0`、`D == input_width`、`T <= max_tokens`；
2. 按 `CORE_PARAM_ORDER` 逐参数检查有限性，报 `NonFiniteParam(相对名)`；
3. 可选 `valid_mask` 形状为 `[B,T]`；
4. 仅 valid token 必须有限：`Error::Value("valid tokens must contain only finite values")`；
5. padding 用字面 `0.0` 覆盖成为 cleaned input leaf（不是 `mask * value`），因此 padding 的 `NaN` 不会污染边。

LM（`src/lm/mod.rs:24-52`）：

1. `token_ids` 为 `[B,T]` 且长度匹配；
2. `B>0`、`T>0`、`T<=max_tokens`，消息 `token_ids batch and sequence must be nonempty and within max_tokens`；
3. `valid_mask` 形状/类型匹配，消息 `valid_mask must be bool, colocated, and match token_ids`；
4. 仅 valid token id 在 `[0, vocab)`，消息 `valid token IDs must be within the vocabulary`；
5. 27 个 core 参数有限（相对名）；
6. valid 行 embedding 有限，消息同 core 的 `valid tokens must contain only finite values`；
7. valid 行 logits 有限，消息 `non-finite values in valid language-model logits`。

`Error` 的 `Display`：`Value` 原样输出消息；`NonFinite(name)` 输出 `non-finite values in {name}`；`NonFiniteParam(name)` 输出 `non-finite values in parameter {name}`，其中 `name` 不带 `core.` 前缀（`src/error.rs:57-73`）。

## 4. 训练示例命令

### 4.1 训练 CLI

```bash
cargo run --release -p cra-general --bin cra-general --locked --offline -- --steps 50 --seed 0
```

该命令实际执行结果（exit 0）：

```text
seed 0 steps 50 initial 2.805877421935 supervised 180
step 1 loss 2.717615404675
...
step 50 loss 0.002848257635
final 0.002848257635
```

CLI 的固定任务（`src/main.rs:22-52`）：`V=16, W=8, S=1, pair_cap=2, max_tokens=16`；12 条训练序列，`ids[t] = (offset + 5*t) % 16`；`lr=0.05`、`betas=(0.9,0.95)`、`eps=1e-8`、`wd=0`、`max_grad_norm=1.0`。每一步更新后重新计算并打印训练 loss；最终 loss 必须有限且严格小于 initial，否则进程以非零码退出（`src/main.rs:132-141`）。

### 4.2 训练示例

```bash
cargo run -p cra-general --example train_bigram --locked --offline
```

实际执行结果（exit 0）：`initial loss 2.11025339 (120 supervised pairs)`，`step 200 ... train 0.00004292`，`final loss 0.00004292`。示例使用 `V=8, W=8, S=1, pair_cap=2, max_tokens=16`、8 条序列、200 步（`examples/train_bigram.rs:18-25`），与 CLI/训练 smoke 的任务不同，数值不可直接横向比较。

### 4.3 训练 smoke 的固定配置

`tests/training_smoke.rs` 使用与设计校准一致的配置：`V=16, W=8, S=1, pair_cap=2, T=16, seed=0`；12 条训练序列（offset 0..11）、4 条 held-out（offset 12..15）；`ids[t] = (offset + 5*t) % 16`；`lr=0.05` 常数、`betas=(0.9,0.95)`、`eps=1e-8`、`wd=0`、`clip=1.0`，共 100 步（`tests/training_smoke.rs:24-62`）。训练不是严格逐步单调：测试拒绝超过前一步 50% 的瞬时尖峰，并用 step-50/step-100 校准值和最终阈值锁定收敛。

### 4.4 Checkpoint / resume

```rust
let mut trainer = Trainer::new(model, config)?;
trainer.train_step(&batch, 0.05)?;
trainer.save_checkpoint("run.bin")?;

let mut resumed = Trainer::load_checkpoint("run.bin")?;
resumed.train_step(&batch, 0.05)?;
```

checkpoint 自包含 `LmConfig`、`TrainConfig`、step、31 个模型张量和 AdamW 的 `m`/`v`；文件为 little-endian 二进制，尾部 FNV-1a-64 校验。加载会重新经过 `GeneralCraLm::new`、`Trainer::new` 和 `AdamW::restore_state`，不绕过键/形状/有限性校验。`tests/checkpoint.rs` 验证保存-加载后的权重逐位一致，以及继续训练 4 步的 loss/grad_norm/clipping_scale 逐位一致。

## 5. 数值验收（前向/梯度 parity、训练 smoke 的实际结果）

以下结果来自本 workspace 的门禁运行；命令见 §6。

### 5.1 夹具与容差

| 夹具 | 内容 | 测试 |
|------|------|------|
| `forward.json` | 16 例：9 个值案例 + 7 个错误案例 | `tests/forward_parity.rs`，`abs=1e-12`、`rel=1e-11`（`tests/forward_parity.rs:25-26`） |
| `gradients.json` | 4 例：`g01`/`g02` + `v07`(cap=1)/`v08`(cap=2) | `tests/gradient_parity.rs`，同容差 |
| `lm.json` | 4 例：`lm01`/`lm02`/`lm03`/`lm05`，31 个 `state_dict` 键 | `tests/lm_parity.rs`，logits/loss `abs=1e-12` |
| `adamw.json` | 4 步 torch oracle | `tests/adamw_parity.rs`，状态 `2e-15`、`grad_norm` 相对 `1e-15` |
| `erf_table.json` | 201 点 `torch.erf` 表（域 `[-6,6]`） | `tests/fixtures_math.rs`，`<= 2 ulp` |
| `lm_init.json` | 31 张量逐位初始化 | `tests/lm_parity.rs::init_lm_matches_...` |
| `training_calibration.json` | Python 训练的 `initial`/`step50`/`step100` | `tests/training_smoke.rs`，`1e-9` |
| `manifest.json` | 24 个 case 的 id/file/model/causal 映射与各文件 SHA-256 | `tests/fixture_manifest.rs` 逐文件 SHA-256/case 双向核对；生成器 `--check` 复核 |

`f64-sentinel-v1`：夹具中 `NaN`/`Infinity`/`-Infinity` 以 JSON 字符串表示（`json.dump(..., allow_nan=False)`），仅存在于测试加载层，运行时不接受字符串数值（`tests/support/mod.rs:1-13`）。

### 5.2 已核对的具体不变量

- **前向**：`output` 与全部暴露节点在容差内匹配；padding 输出与 padding 输入梯度精确 `0`；`v12_core_edge_only_no_overflow` 的输出逐位等于 `x`（含 1e308，仅计算合法边）；`v13`/`v13b` 覆盖无 pair 时 pair MLP 不进入输出的情形（`[2,4]` / `[2,4,0]`）。
- **错误消息**：`e01`..`e07` 逐字匹配 Python：`non-finite values in parameter init_target.weight`、`valid tokens must contain only finite values`、`non-finite values in slot initialization sum`、`non-finite values in read gate projection`、`non-finite values in valid softmax shifts`、`non-finite values in pair value pre-activation`、`non-finite values in residual output projection`。
- **梯度**：输入、27 个参数、以及 `position_scores`/`position_weights`/`pair_scores`/`selected_scores`/`selected_weights`/`pool_weights` 节点梯度均在容差内；`v07`（cap=1，`causal=false`）恰有 4 个零参数梯度（`pair_query_x.weight`、`pair_query_state.weight`、`pair_left_address.weight`、`pair_right_address.weight`），`v08`（cap=2）为 0 个；未选中的 `pair_scores` 位置精确 `0`。
- **选择平局**：`[0.0, -0.0, 0.0, 0.0]` + 去掉对角线的 mask 得到 `indices=[1,2,0,3]`、`weights=[0.5,0.5,0,0]`；负 valid 分数排在 invalid 槽之前（`tests/forward_parity.rs:408-445`）。
- **LM**：logits 在 padding 行精确 `0`；全 padding 且 embedding/head 为 `inf` 时仍输出全 `0`，loss 报 `next-token loss requires at least one adjacent valid pair`；重复 token id 的 embedding 梯度累加，未使用行精确 `0`；31 键集合精确。
- **AdamW**：4 步 oracle 的 `values`/`m`/`v`、全局 `grad_norm`、`clipping_scale` 全部在容差内；零范数使用单位裁剪；失败步骤不改变任何状态位（`tests/adamw_parity.rs`）。
- **erf**：201 点全部 `<= 2 ulp`，`erf(±6)` 命中饱和分支（`tests/fixtures_math.rs:58-76`）。

### 5.3 中心差分自证

`tests/gradcheck.rs` 覆盖 `(D,W,S) ∈ {(1,1,1),(2,3,1),(1,2,2)}` × `cap ∈ {1,2,3}` × `T ∈ {1,2,3,4}` × `causal ∈ {false,true}`，共 72 组；`h = 1e-6`，判据 `|err| <= 1e-8`，并对截断选择检查“选中/拒绝分数间隔 > 10·h·|grad|”（`tests/gradcheck.rs:17-22`、`:76-100`）。

本次运行 72 组全部通过，最大绝对误差 `3.3693734421753505e-11`（`D=2,W=3,S=1,cap=3,T=4,causal=false`，位于 `pair_value.2.weight[2]`）。

### 5.4 训练 smoke 实际数值

本次运行 `tests/training_smoke.rs`（100 步）输出：

```text
training smoke step 60: train=0.002008673352884261 held=0.05381851401924297
training smoke: initial_train=2.8058774219352625 final_train=0.0006932541477917948
                initial_held=2.798234606158155 final_held=0.0585463046485916 steps=100
```

与 `tests/fixtures/training_calibration.json` 的 Python 校准值对比：

| 指标 | Python/torch | Rust | 差值 |
|------|--------------|------|------|
| initial train | `2.805877421935264` | `2.8058774219352625` | `1.3e-15` |
| step100 train | `0.0006932541477917971` | `0.0006932541477917948` | `2.3e-18` |
| step100 held | `0.058546304648592014` | `0.0585463046485916` | `4.2e-16` |

测试同时断言：initial train/held 与校准值相差 `<= 1e-9`；100 步后 `train < 0.01` 且 `< 0.5 * initial`，`held < 0.5` 且 `< 0.2 * initial`；第 60 步 `train < 0.02`、`held < 0.3`；每步 loss 与 `grad_norm` 有限且 `> 0`；同 init 的前 10 步 `loss.to_bits()` 完全一致（`tests/training_smoke.rs:120-291`、`:294-313`）。held-out 是同一合成循环任务上的 4 条序列，不代表一般语言建模泛化。

### 5.5 门禁结果

在本 workspace 上实际执行：

| 门禁 | 命令 | 结果 |
|------|------|------|
| 测试 | `cargo test -p cra-general --locked --offline` | exit 0，**211 passed / 0 failed**（lib 173、main 0、adamw_parity 5、checkpoint 2、contract 11、fixture_manifest 1、fixtures_math 1、forward_parity 6、gradcheck 1、gradient_parity 2、lm_parity 2、prefix_causal 2、training_smoke 3、doctests 2） |
| 编译 | `cargo check -p cra-general --all-targets --locked --offline` | exit 0，无 warning |
| Clippy | `cargo clippy -p cra-general --all-targets --locked --offline -- -D warnings` | exit 0 |
| 格式 | `cargo fmt -p cra-general -- --check` | exit 0 |
| 夹具复现 | `<torch-python> -I crates/cra-general/tools/generate_fixtures.py --check` | exit 0，`OK 8 fixtures match the committed bytes and manifest`（CPython 3.12.15 + torch 2.8.0） |
| 训练 CLI | `cargo run --release ... -- --steps 50 --seed 0` | exit 0，initial `2.805877421935` → step50 `0.002848257635` |
| 示例 | `cargo run -p cra-general --example train_bigram --locked --offline` | exit 0，`2.11025339` → `0.00004292` |

## 6. 构建与测试命令

以下命令均在仓库根 `/Users/coreryblack/Code/AstralLight-CRA` 执行（crate 在根 `Cargo.toml:2` 的 `members` 中）。

```bash
# 编译（若 Cargo.lock 尚无 cra-general 条目，首次去掉 --locked 生成）
cargo check -p cra-general --all-targets --locked --offline

# 完整 crate 测试（含 11 个集成测试与 doctest）
cargo test -p cra-general --locked --offline

# 静态检查
cargo clippy -p cra-general --all-targets --locked --offline -- -D warnings
cargo fmt -p cra-general -- --check

# 训练 CLI / 示例
cargo run --release -p cra-general --bin cra-general --locked --offline -- --steps 50 --seed 0
cargo run -p cra-general --example train_bigram --locked --offline
```

夹具只在需要重新生成时运行（要求能 import torch 2.8.0 的 Python；本 workspace 实测环境为 CPython 3.12.15 + torch 2.8.0）：

```bash
<torch-python> -I crates/cra-general/tools/generate_fixtures.py            # 写入 tests/fixtures
<torch-python> -I crates/cra-general/tools/generate_fixtures.py --check    # 重生成两次并逐字节比对
```

运行时与测试都不读取 `tools/` 下的脚本；`--check` 只用于确认夹具与 manifest 未被漂移。

## 7. 限制与未覆盖（CPU f64、无 GPU、无 packed documents/增量缓存、非预训练 LM 等）

- **仅 `f64` + CPU + 行主序。** 无 `f32`、无 dtype/device 抽象、无 GPU/CUDA、无 Python FFI、无 `build.rs`、无 `extern "C"`。Python 的 dtype/device/autocast 错误在 Rust 中不适用（`src/lib.rs:13-15`）。
- **仅单轮 core。** 无多轮 slot 迭代、无 RoPE、无 packed document 边界隔离、无增量 cache/生成、无权重 tying（`src/lib.rs:16-18`）。checkpoint 只覆盖 `Trainer` 状态（模型、AdamW moments、step、config），不含学习率调度、梯度累积或数据迭代器状态；没有自动重试/回滚或跨设备迁移。
- **无预训练 LM。** `GeneralCraLm` 是从确定性初始化开始训练的小模型；本仓库的验收任务只是 16 词表、长度 16 的合成循环 next-token 任务，不构成对自然语言能力或泛化的证据。
- **pair 网格开销。** 有序 pair 网格为 `[B,T,S,T,T]`，存储 `O(B*S*T^3)`，选择最多 `O(B*S*T^3 * log(T^2))` 次比较（`src/lib.rs:31-37`）。`max_tokens` 是唯一硬上限，没有额外内存守卫，大 `T` 可能耗尽内存；示例限定 `T<=16`。
- **top-k 是离散选择。** `indices`/`valid`/`weights` 不可微，梯度只经 `GatherLast`/`GatherRows` 到达被选位置；平局顺序由 flat index 决定，不应对平局做梯度断言。
- **检查策略是 crate 内部实现。** `Check::Full`/`Check::None`、`Vjp` 与 `Tape::push` 均非公开 API（`pub(crate)`，`src/tape/mod.rs:61-66`、`:264`）；`Check::None` 的白名单（core 参数叶子 + LM embedding/head）变更需同步更新本文与测试。
- **AdamW 容差按当前夹具量级校准。** `2e-15` 的状态容差与 `1e-15` 的 `grad_norm` 相对容差对应 `a[4]/b[2]/c[3]`、值 `<=0.4`、梯度 `<=10` 的 4 步夹具（`tests/adamw_parity.rs:20-21`）；改变张量规模或范数算法需要重新校准，不能沿用该容差。
- **无性能结论。** 未做 benchmark，也不声称相对 Python 或任何实现的性能优势；已报告的只有测试通过与否和训练 loss 数值。
- **夹具加载面。** Rust 测试直接按文件名加载 `forward.json`/`gradients.json`/`lm.json`/`adamw.json`/`erf_table.json`/`lm_init.json`/`training_calibration.json`；`manifest.json` 目前由生成器 `--check` 与人工核对使用，测试本身不解析它。`tests/support` 带 `#![allow(dead_code)]`，因此“某个夹具加载器不再被调用”不会触发编译警告，新增/删除夹具时需人工检查调用点。
- **LM 的 `logits` 节点语义。** 本实现的 `logits` 节点是掩码后的 `[B,T,V]`（padding 精确 0）；参考导出器记录的是 head 的原始 pre-mask 输出。valid 行一致，padding 值不同，因此夹具比较 valid 行或 `output`，不比较全体 padding 项（`src/lm/mod.rs:73-84`）。
