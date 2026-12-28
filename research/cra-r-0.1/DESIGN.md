# CRA-R/0.1：固定硬候选上的可学习重评分

## 数学定义与假设

独立原型沿用 [初代 head 方程](AUDIT.md#计算图单-head单-token)；`β=0` 是**本原型的 CRA-Base 数学对照**，不是冻结正式实现的替代物。在同一轮、head、Slot 的同一合法前缀，保持两个硬 Top-L、交叉 rank 遍历、Pair cap 与 ref tie 不变。只改入选对的连续读 logit：

```text
u       = W_rel [x;s]
A_i,B_j = W_L K_i, W_R K_j
p_ij    = (u·A_i + u·B_j) / √a
z'_ij   = (u·(A_i ⊙ B_j))/√a + β p_ij
R       = Σ_(ij ∈ S) softmax_S(z')_ij W_pair[V_i;V_j;A_i⊙B_j]
```

`β` 是固定无量纲运行配置（首测 `0.25`，候选 grid 预限 `0,0.25,1`）；未引入参数、额外维度或 Slot/Round。`β=0` 精确绕过附加 logit；使用相同权重时，第一轮硬表不变，但改变 `s` 后，下一轮硬表可能不同。分数不是重排裁决，不能宣称实现了梯度穿过硬索引。无候选返回零且 gate 置零；单 Pair 的 Softmax 为 1，LM 对附加 logit 梯度为零。无新写入 `W_d y=0` 时精确保留状态。

固定支持 `S`、视 read logit 和 value 为独立变量时，`∂R/∂p_e=β w_e(v_e-R)`（入选）或 0（不入选）。真实参数梯度叠加已有 read/value 路径、该新路径以及后续轮的连续链。共同的 logit 平移没有效果：如所有选边共享左端点，属于该端点的共同 proposal 偏置在此 softmax 中抵消。边界无梯度保证。FP64 有限差分先断言 ledger 不改变，另测同分 tie；不把差分跨越离散边界解释成错误。

### 可选 Mode C 目标

仅训练时，基于**模型已生成**的完整交叉 shortlist 池 `C`（最多 `L²`，可包含未被 cap 选入的对）评分：

`ℓ_rel = logsumexp_{e∈C} p_e - logsumexp_{e∈C∩Y} p_e`。

`Y` 为当前合法、充分可见的 next-relation 并集。允许多个正样本；这是“选中任一兼容下一关系”的边际，不监督整条求解序列，也不强制逐个覆盖 `Y`。列表对有向，v0.1 标签只监督无向端点，两个方向可同时进入正集合；需辨识方向/类型的任务不能以本目标验证方向/类型能力。非法/不可见标注拒绝或不产生监督；完全漏掉正样本记 `missed`，无标签记 `unlabeled`，两者从分母略过，不偷偷插入 gold 边。不对 shortlist 之外的端点提供直接梯度。分母只计覆盖的 `(batch, query, head, slot, round)`，加权系数独立，零权重时不接触标注或构建监督账本。多正样本的梯度为 `softmax_C − 1_Y softmax_(C∩Y)`，因此能给 cap 外但池内的正负边信号；重复/漏覆盖率应按边与 query 同时报，避免有效分母漂移掩盖问题。

- **Mode A**：所有对照只看同一 Token 流与因果 LM CE。首要比较 CRA-Base vs CRA-R（无辅助）。
- **Mode B**：未来在四架构共同设等信息、等预算辅助读头，匹配可见前缀、标签和有效分母。原型未实现，不能拿 C 和 A 抵作 B。
- **Mode C**：仅允许 CRA 专属 `L_relation`；独立比较同架构 A/B/C。答案、状态和预算辅助只留可独立加入的公式 `L_task=L_LM+λ_relL_rel+λ_ansL_ans+λ_stateL_state+λ_budgetL_budget`，后三项初版均未实现。不把真状态/答案作为前向输入。

**备选筛选。** 端点级集合 CE 可提供 shortlist 外的梯度，适用于持续低覆盖的情况，但会丢失端点配对对应关系；候选池内排序更便宜却受覆盖上限。STE 有偏且需定义虚拟支持，Soft Top-K / sparse relaxation 只考虑本地池，可能更费显存且要验证 train–hard-infer 差；Gumbel 便于探索但有随机方差、复现和 tie 风险。全部推迟至现方案有机制证据；不构造 `T×T×T`。当前连续重评分无法自己学习漏召回端点，是明确可证伪边界。

## 变体、参数、复杂度

| 变体 | 唯一数学变化 | 门槛与失败模式 |
|---|---|---|
| CRA-Base | 冻结方程/β=0 | 首先对齐固定支持、相同输入与参数，不以独立简化 LM 代替正式模型 |
| CRA-R | β 附加连续 logit；Mode C 单独开监督 | 支持未变化时测非退化梯度；无稳定收益、覆盖过低或代价超限则拒绝 |
| CRA-P | 候选 `P+gδ_rel(P,S)` 而非凸混合 | 以相同候选表测质量和代价；需首验证尺度与梯度；后续才比较 state-driven gate/read/write/execute |
| CRA-W | 暂不实现，初代已有残差保留 | 仅跨轮 Jacobian、历史干预证实覆盖问题后研究归一、保留及可逆性 |
| CRA-S | M=1/2/3 加 mask 干预；协同后置 | 功能判据是按任务类型的可归因贡献，不是正交；如引入交换优先 M×常数预算，禁跨 token/doc |
| CRA-L | 固定 R=1/2；再看 R>2 | 灰度头读同一末端映射，记录 `Δ=loss_r−1−loss_r`；区分只读 probe、训练头、正式预测 |
| CRA-RP/RPW | 只组合已独立通过的变体 | 不能用组合提升掩盖单项无效 |
| CRA-Adaptive | Budget 上限对象（M、R、L、K） | 初版只提供固定 Budget 和 R 截断。未来扩展层数、交换/输出预算，不把真实标签、难度或 loss 当路由输入 |

预算目标未来为 `L_task+λ_cost E[cost(B)]`；需按实际 kernel 路径记录成本，区别路由理论 FLOPs 和 Batch 实际执行。快速/关系/深度路径以后用 token 可见状态预测边际收益；比较不确定性、状态变化及关系需求，不设低熵等于正确；检查快速/深度塌缩、训练/推理偏移、过早停止和 GPU 分组开销。

单 CRA head 参数数（矩阵无偏，门偏置保留）：

`3kD+kh+hD+Mh+2ak+a(D+h)+k(2k+a)+(D+h+1)+h(D+h+k+1)+hk+hD+h²`。

总参数：词嵌入与 tied 输出 `vD`、最终 norm `D`；每层两 norm `2D`、SwiGLU `3Df`、普通注意力 `4D²` 或 CRA `Hp_head + D²`。L0 的额外执行不增加参数。CRA-R 与同规模同形状 Base **Δ参数 0**；小型枚举与配置计算见 [scales.json](configs/scales.json)。

每个 query/head/slot/round：前缀长度 `t` 的 Position 与端点打分 `O(t(k+a))`，完整稳定排序原型 `O(t log t)`（目标为 `O(t log L)` 或流式有界选择）；交叉池原型 `O(L² log L)`，可预计算 rank 遍历使之 `O(L²)`；既有取 K 的关系值需 `O(K(ak+k²+a))` 的朴素投影量级，线性聚合实现可将值投影移到聚合之后。固定候选 CRA-R 在已评分端点上每条被选边额外 2 取数、1 加、固定比例与 1 加 logit，额外 `O(K)` 执行和至多 `O(K)` autograd 中间值；推理不必生成 cap 外实值。Mode C 每槽额外 `O(L²)` gather、scores、监督掩码与 logsumexp；生产应以有标注 query 和 chunk 为单位释放。只换 logit、不换 feature/value 线性性，兼容按端点聚合、在线归一化、硬表 replay、重计算与 K/V/左右特征缓存；需要实测浮点顺序、显存访问、kernel launch 和 Tensor Core 稳定性。原型的 Python 批循环不是吞吐基准。

## Rust 独立参考交接契约

当前 `rust-reference` 以显式可见前缀的左右标量分数生成稳定的有向 Pair 池，再取前 K、按 `z+βp` 做 FP64 加权。输入分数须有限，候选不得重复或自连。后续全 head oracle 接收显式 `[batch, position, width]`、连续 document IDs、相同矩阵和旋转/预算配置；输出最终读、逐轮读/写状态与 `(batch, query, head, slot, round, ordered pair)` 账本。固定支持 VJP 接收相同账本与输出 cotangent，回传输入矩阵和所有参数梯度：仍包含连续重评分 `βp`，不经过 rank/索引；固定支持差分与手算先比对，再测自然前向的 tie 和 empty case。禁止以输出相等掩盖账本不同；增量 KV 必须另验 reset、prefix 和 cache parity。当前 Rust 未声称实现全 head、VJP 或 cache。

**可证伪。** 先验条件依次为非退化 score 梯度、监督覆盖率、未见结构组合正确率与成本。若固定预算同 Seed 下新增的直接梯度不能带来可重现的质量—成本收益，或收益全来自额外标签，就不采纳 CRA-R 为默认。GPU 正确性、真实学习优势、12M→45M 迁移均非本阶段结论。
