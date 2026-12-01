# 架构

本文说明 workspace 分层、C0 固定算子的语义、三臂差异与验证拓扑。实现细节以源码为准；实验状态以协议与证据为准。

## 1. Workspace 分层

Workspace 定义在 [`Cargo.toml`](../Cargo.toml)（edition 2024，resolver 3）。依赖方向：

```text
cra-models ──> cra-reference
cra-data   ──(dev)──> cra-models
cra-gpu    （独立，无 Cargo 依赖；运行时 dlopen CUDA）
```

| crate | 职责 | 明确边界 |
|---|---|---|
| [`cra-reference`](../crates/cra-reference/src/lib.rs) | `#![forbid(unsafe_code)]`；f64 固定 CRA 算子（proposal、read、writeback、pool、rope）、解析 VJP 与固定流缓存。 | 有界标量参考，不是 decoder、trainer 或 CUDA 实现；离散 pair 选择不参与梯度。 |
| [`cra-gpu`](../crates/cra-gpu/src/lib.rs) | 严格 FP32 CUDA 原语：typed layout/分配、单有序 stream/event、GEMM 与 strided GEMM、RMSNorm 前向/反向、pair proposal kernel。 | 不是完整 decoder/trainer；无自动 TF32/BF16 或 host 回退；不是吞吐基准。 |
| [`cra-models`](../crates/cra-models/src/lib.rs) | 三臂 T0/L0/C0、packed decoder、因果损失、AdamW、packing/checkpoint、KV cache 等价、PyTorch CPU oracle 测试。 | CPU 透明参考，规模有界；不是生产训练器。 |
| [`cra-data`](../crates/cra-data/src/lib.rs) | 语料构建/审计/冻结、tokenizer 比较、评测候选、scaling 数据流工具；`formal_fit` fail-closed 守卫。 | 不训练模型；准入与导出必须经过 manifest 与哈希校验。 |

## 2. C0 固定算子语义

候选配置 `Config::CANDIDATE_45M`（[`cra-models/src/lib.rs`](../crates/cra-models/src/lib.rs)）在 1-indexed 层 4/8/12 以固定 CRA 替换 dense attention：

| 项 | 值 |
|---|---|
| width / heads / ffn / blocks | 512 / 8 / 1536 / 12 |
| vocab / context | 8192 / 1024 |
| selected layers | `[4, 8, 12]` |
| slots / slot_width / rounds | 3 / 64 / 2 |
| relation width | 32 |
| shortlist / pair_cap | 8 / 16 |

算子语义（[`head.rs`](../crates/cra-reference/src/head.rs)、[`proposal.rs`](../crates/cra-reference/src/proposal.rs)）：

- **只用合法前缀**：读取限制为同一 sample、同一 segment、且不晚于当前 token 的位置；batch/segment 互相隔离。
- **双 role proposal**：左右两个 role 各自维护 shortlist，交叉后按 rank sum、再按左 rank 排序，受 `pair_cap` 约束；返回 packed 行索引，不复制 K/V。
- **双读与写回**：位置读与 pair 读经 `mix_gate` 混合；写回带 gate 与 delta，另有 slot 池化；配置为无跨 token slot 状态（`cross_position_state = false`）。
- **固定路由**：`adaptive_routing = false`、`evidence_bias = false`；离散 pair 选择按 straight-through 处理，不反传排序/top-k，也不宣称其可微。
- **共享 K/V**：`shared_key_value = true`；C0 的 K/V 与 role endpoint 由同一 token 投影派生。

## 3. 三臂与参数

配置草案见 [`experiments/configs/`](../experiments/configs/)（均为 `draft_not_instantiated`）。

| 臂 | 结构 | 参数 | 说明 |
|---|---|---:|---|
| T0 | dense decoder-only Transformer | 45,101,568 | 基线 |
| L0 | 层 4/8/12 各复用两次 | 45,101,568 | 12 个唯一 block，15 次执行；执行深度不是 FLOPs 匹配 |
| C0 | 层 4/8/12 替换为固定 CRA | 48,758,808 | 相对 T0/L0 +8.11% |
| C0 控制 | 仅把 C0 的 FFN 1,536 → 1,344 | 45,219,864 | 相对 T0/L0 +0.2623%，用于容量对照 |

参数账来自 [`readiness-audit.md`](../experiments/reports/readiness-audit.md)（R1）。两个 width profile 不可合并；参数接近也不等于 FLOPs 匹配。主端点候选为同等训练 FLOPs 下 C0 vs L0 的精确题准确率，且外部知识对所有臂关闭（[`evaluation_protocol.yaml`](../experiments/protocol/evaluation_protocol.yaml)）。

## 4. 数值与设备策略

- **数值链**：Rust f64 参考 → 独立 PyTorch CPU oracle → SM80 FP32/FP64 夹具 → 有界混合精度（P2/P3）诊断。每层只证明其声明范围。
- **CUDA**：`cra-gpu` 只做严格 FP32（`--fmad=false`、无 FTZ），运行期 `dlopen` `libcuda.so.1` 与 `libcublas.so.{13,12}`；CUDA/cuBLAS 是 Linux 运行时依赖。
- **BF16**：只存在于显式 fixture 策略（`-DCRA_FIXTURE_BF16`、`-DCRA_FIXTURE_FP32_SELECTION`）；不是默认训练精度，也不构成 Tensor Core 或混合精度训练证据。
- **宿主标签**：`host-*` 结果只对宿主有效；设备证据必须带匹配的 `cuda-sm80-*` 标签，两者不可互换。

## 5. 验证拓扑

```text
PyTorch CPU oracle (reference/pytorch)
        │  独立构造 T0/L0/C0 与固定算子
        ▼
Rust f64 reference (cra-reference) ──► 解析 VJP / 有限差分
        │  同一夹具与有序 pair
        ▼
CUDA fixtures (reference/cuda, SM80) ──► 前向/反向/一步 AdamW
        │
        ▼
host mixed decoder (P1/P2/P3) ──► 数值漂移与离散选择漂移分离
        │
        ▼
（未完成）全尺寸解码、并行后端、真实训练与性能
```

| 证据 | 位置 |
|---|---|
| 三臂 CPU 前向与参数账 | [`experiments/verification/forward/three-arm-cpu-v1`](../experiments/verification/forward/three-arm-cpu-v1/) |
| PyTorch 三臂解码器 oracle | [`experiments/verification/backward/three-arm-decoder-torch-cpu-v1`](../experiments/verification/backward/three-arm-decoder-torch-cpu-v1/) |
| 固定算子 CUDA 前向/反向（A100） | [`experiments/verification/a100-fixed-fixture-v1`](../experiments/verification/a100-fixed-fixture-v1/) |
| 三臂 width-8 CUDA 解码器 | [`experiments/verification/three-arm-cuda-decoder-v1`](../experiments/verification/three-arm-cuda-decoder-v1/) |
| 混合精度与 checkpoint 重放（host） | [`experiments/verification/decoder-mixed-replay-v1`](../experiments/verification/decoder-mixed-replay-v1/) |
| 并行 GPU 基础切片 | [`experiments/verification/parallel-gpu-foundation-v1`](../experiments/verification/parallel-gpu-foundation-v1/) |

## 6. 不变量

- `formal_fit` 只接受 manifest 固定且索引/载荷摘要匹配的 released 输入，并要求 source 与 family 不相交；缺项 fail-closed。
- 所有臂共享同一 seed 的语料快照、tokenizer、采样顺序、packing、目标掩码与 cursor；短缺时报错，不用重复遍历补足。
- 证据不得跨 profile/宿主合并；fixture 计时、静态 FLOPs 估算和提交摘要都不能冒充实测性能。
- 固定 CRA 的选择是离散的：梯度只覆盖连续分支；任何“可微 top-k”或 Tensor Core 加速主张都需要新证据。
