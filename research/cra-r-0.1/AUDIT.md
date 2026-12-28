# 初代 CRA 数学、梯度与证据审计

**审计范围。** 初代冻结运行标识见 [isolation.json](evidence/isolation.json)；本机可读源码是审计对象，不等同于正式进程源码。此专项不接管初代训练。以下行号指向同级 `AstralLight-CRA` 源树，按本机可见快照核对。

## 计算图（单 head、单 token）

令模型宽度 `D`、head 宽度 `k`、关系宽度 `a`、状态宽度 `h`、槽 `m`、轮 `r`。第 `t` 个位置只读同一 batch、同一文档前缀 `I_t`（含本位置）；旋转位置为文档内序号。`x` 表示块的预归一化输入。

1. **静态投影。** `q⁰=W_q x_t`, `K_i=RoPE(W_k x_i,i)`, `V_i=W_v x_i`, `A_i=W_L K_i`, `B_i=W_R K_i`；`s⁰_m=tanh(W_init x_t+e_m)`。不同层/不同 head 有各自参数。该 head 内只有 `e_m` 是 Slot 专属；位置与关系矩阵、门、写回和池化跨 Slot、跨 Round 共享，没有 Round 专属参数。见 [参数与投影](../AstralLight-CRA/research/python-training/cra_training/model.py#L268-L295)、[静态路径](../AstralLight-CRA/research/python-training/cra_training/model.py#L545-L661)。
2. **Position Read。** `q=RoPE(q⁰+W_sq s,t)`，`P=softmax_I(q·K_i/sqrt(k))V`。位置 Softmax 是连续梯度路径，作用域由 prefix mask 固定。见 [轮与读取](../AstralLight-CRA/research/python-training/cra_training/model.py#L667-L723)。
3. **Pair Proposal。** `u=W_rel[x_t;s]`。左右评分各为 `p^L_i=u·A_i`、`p^R_j=u·B_j`。对同一可见前缀分别取稳定降序 Top-L；同分按位置。对两个端点秩的笛卡尔积按 `(left_rank+right_rank,left_rank)` 遍历，过滤 `i=j`，取首 K；`(i,j)` 与 `(j,i)` 不等价。不是全局对每对端点打分后 Top-K。见 [选取](../AstralLight-CRA/research/python-training/cra_training/model.py#L745-L868)、[秩顺序](../AstralLight-CRA/research/python-training/cra_training/selection.py#L215-L229)。
4. **Pair Read。** 对选定边 `f_ij=A_i⊙B_j`，`z_ij=u·f_ij/sqrt(a)`，`v_ij=W_pair[V_i;V_j;f_ij]`，`R=∑softmax(z)_ij v_ij`。`g=1[非空] σ(W_g[x_t;s]+b_g)`，`y=(1-g)P+gR`。空集 `R=0,g=0`，不是把伪端点加入分母。见 [Pair Read](../AstralLight-CRA/research/python-training/cra_training/model.py#L430-L512)、[混合](../AstralLight-CRA/research/python-training/cra_training/model.py#L930-L936)。
5. **写回与池化。** `s'=s+σ(W_w[x_t;s;y]+b_w)⊙W_d y`，写回逐维门控且已有恒等残差。若 `W_d y=0` 则精确保留，但不保证新增方向不抵消旧状态；雅可比为 `I+∂update/∂s`，并不保证多轮不爆炸或梯度不衰减。最终 `b_m=softmax_m((W_p x_t)·(W_s s^R_m))`，池化**最后一轮读取** `∑b_m y^R_m`，不是直接输出 `s^R_m`；投影回块宽，再接残差与 FFN。Slot 在各轮独立、最后以池化协同；若单 Slot，最后一次写回只进入常数为 1 的池化，单独看最终写回可无预测梯度。见 [写回与池化](../AstralLight-CRA/research/python-training/cra_training/model.py#L938-L998)。
6. **Decoder。** T0 全部 dense causal；L0 在指定层复用整块并再执行一次；C0 在指定层替换注意力算子，在 head 内递归，不重复外层 FFN。使用跨文档屏蔽的 shift-1 token CE，非关系/答案目标。见 [执行规则](../AstralLight-CRA/research/python-training/cra_training/config.py#L157-L171)、[预测目标](../AstralLight-CRA/research/python-training/cra_training/model.py#L1323-L1380)。

**梯度。** 架构说明中若以 straight-through 指代硬路由，按实际实现纠正：没有定义该代理梯度。独立 PyTorch 固定算子的选择显式脱图，见 [cra_fixed.py](../AstralLight-CRA/reference/pytorch/cra_fixed.py#L25-L52)；其 forward 投影缓存不是 Rust 增量缓存。硬表的索引不携带梯度：显式 `no_grad`/`.detach()` 的分支和最终以整数 rank/top-k 索引处理的分支都不可对 membership 求导。现有端点投影和关系查询不是“零梯度参数”：`W_L,W_R,u` 同时出现在已选关系的乘积、读 logit/值中，读出更新它们，下次前向排名可间接变化；较早轮的状态亦有连续跨轮路径。未选边没有自身 Pair 梯度，但端点可能通过它的另一条入选边、位置分支共享 K/V 或其他 token/slot/round 取到梯度。仅通过 rank 使用的独立分数则没有 LM 路径。Top-K 在排名边界处通常不连续；不可把固定支持下的梯度当排名改变的梯度。初代 Rust `FixedVjp` 同样固定有向 Pair：[vjp.rs](../AstralLight-CRA/crates/cra-reference/src/vjp.rs#L10-L39)。

**等价与表达。** 当 Pair 关闭、`W_sq=0` 时，所有 slot/round 的 `P` 都相同，归一化池化退化为同一标准 causal RoPE Attention（保留同一 Q/K/V/out；M=1 是简单充分条件而非必要）。有向 `A_i⊙B_j` 是显式三线性打分项、并带关系值路径；这不是对任意固定资源下函数空间严格包含的证明。Loop 的整块复用和 head 内回读在路径与成本上不同。

**缓存与 Flash。** Rust 流式参考按文档维护静态 K/V 与端点特征；新 token 重新做自身的 slot/round，文档切换清空文档历史，缓存不保存上一 token 的认知状态作为当前状态。完整前向/Cache 等价需要相同顺序、RoPE 序号、精度、tie、防交叉文档；本原型没有增量 KV。Python `combined` 共用静态投影，按 chunk 截掉共同不可见后缀，使用在线或重算 position read、packed stable shortlist、按端点聚合和 rematerialization 等特性，是否启用以实际 backend 为准。Pair 特征项正确的重排是 `∑_i A_i⊙(∑_j w_ij B_j)`，**不是两个边际均值的乘积**。模拟 BF16 的逐 Pair 舍入破坏这类重排的等价。参见 [缓存](../AstralLight-CRA/crates/cra-reference/src/cache.rs#L18-L45)、[Flash 设计](../AstralLight-CRA/experiments/verification/python-training-optimization-v1/optimization-design.md#L62)、[选择等价与精度漂移](../AstralLight-CRA/experiments/verification/python-training-optimization-v1/selection-equivalence.md#L78)。FP64/FP32 夹具等价不是一般精度/编译/分块等价；已有 512 chunk、compile、BF16 的 Pair 漂移记录。

## 100 步执行验收，不是能力验收

| 指标 | T0 | L0 | C0 |
|---|---:|---:|---:|
| 初始 dev loss | 9.4822 | 9.4518 | 9.5439 |
| M1 dev loss | 4.1579 | 4.2054 | 4.0704 |
| M2 dev loss | 4.4533 | 4.3992 | 4.4752 |
| 100 步 dev loss | 4.3826 | 4.2875 | 4.4855 |
| 纯更新 tok/s | 19,005 | 15,502 | 7,943 |

[100 步机器记录](../AstralLight-CRA/experiments/formal-pretraining/cra-v1-three-arm/run-v1/real-data-acceptance-soak100.json)：三臂均记录执行通过，约 3.27M corpus tokens/臂；摘要报告有过时的 in-progress 表述，以实际回执为限。C0 在 M1 比 T0 低 0.0875，100 步反高 0.1029；纯更新 tok/s 为 T0 的约 42%。这些是单次短程等 Token 截面、不是等成本结论；需要多 Seed 曲线、组合 holdout 和配对消融，不读取正式盲测设计本架构。

[两文档机制探针](../AstralLight-CRA/experiments/formal-pretraining/cra-v1-three-arm/infrastructure/raw/mechanism-probe-soak100-C0.json)：Gate 从约 0.49 降到 0.40–0.42 不等于贡献下降，应同时看 `||gR||`、`||(1-g)P||`、夹角和冻结干预的损失差；Slot 距离约 1.0 不能证明分工；第二轮相对更新约 0.39–0.41 不能证明收益。模板记忆、门塌缩、候选锁定、状态覆盖都是待检验解释。没有读取任何 Checkpoint，因而没有新增初代机制干预或正式训练结果。
