# 通用 CRA Rust 原生实现

`cra-general` 是任务无关的 CRA core 及因果 LM 的 Rust 实现。默认使用 CPU `f64`；可选 `cuda` feature 提供混合训练和推理路径：线性层和位置读取的批量矩阵乘法及其反向使用 CUDA FP32，其余算子和梯度累积使用 CPU `f64`。默认优化器在 CPU，训练时也可显式选择实验性 FP32 CUDA AdamW。CUDA 驱动调用由同仓 `cra-gpu` 封装。

## 通用模型从空经历启动

[GeneralCra::fresh](src/core/mod.rs) 和 [GeneralCraLm::fresh](src/lm/mod.rs) 共用[无固定槽的递推核心](src/core/stream.rs)，从随机初始化的参数和空单元集合开始。向量输入和 token 输入都可以通过一次可消费的前向记录接收实际反馈。

```rust
use cra_general::{Result, lm::{GeneralCraLm, TokenBatch}};

fn example() -> Result<()> {
    let mut model = GeneralCraLm::fresh(18, 32, 12, 101)?;
    let x = TokenBatch::from_i64(vec![1, 2], vec![5, 6], None)?;
    let prediction = model.forward(&x)?;
    let event = model.observe(prediction, 9)?; // 9 是随后实际观测到的 token
    let next = model.forward(&x)?;
    println!("{:?} {:?}", event.changes, next.circuit(0, 1));
    Ok(())
}
```

- 每个核心有 9 个参数张量，每个单层 LM 有 13 个。固定槽身份、固定槽池化、选对网格和外部候选库都不在新图内。动态模型的 `selection()` 是形状为 `[B,T,0,0]` 的空兼容记录。可用 `stream_state` 查看按有效位置排列的活动，LM 的节点名带层前缀。
- 同一条序列中，前一个有效位置与当前地址通过共享的成对 MLP 交互。新序列从零活动开始。命中持久单元时，当前活动与经验地址经同一个成对 MLP 生成新的内部活动。下一位置选择连接时能读到该活动。经验值仍参与当前输出。多层 LM 的持久单元仍在最后一层读写。双向向量前向只能读取，不能提交反馈。
- `forward` 不改变持久状态。单次 `observe` 要求同一个体、当前版本、单行因果输入和至少两个有效位置。持久单元至多观察最近 32 个有效输入。已有组合能解释实际后果时更新连接证据。已有完全相同输入的直接记录仍会接收真实反馈。没有直接记录的成功组合不会因此生成整题记忆。
- `snapshot` 和 `restore` 将状态绑定到参数与配置。用 `inference_checkpoint::save_new` 保存带持续状态的 LM。动态生成入口当前重新计算完整前缀。修改权重会使待反馈记录失效并清空认知状态，带活跃经历的模型不能直接交给训练器。
- 需要指定层数和轮数时，用 `LmConfig::dynamic` 和 `init_lm_with_layers`。配置中 `slots` 与 `pair_cap` 同为零表示动态布局，两者都为正表示固定布局。原有独立 Session 和外部候选记忆接口限固定布局。
- `circuit` 的每次发放通过 `prior_position` 标出同一计算上次驱动本行活动的位置。`Evolution::context_observations` 与 `context_scalars` 分别报告连接的条件对照次数和所有连接累计统计占用的浮点数。`ReadMode::NoContext` 可关闭依状态变化的增益，`WithoutContext(edge)` 只干预一条边，`NoRelay` 可关闭等分时沿用先前路径的偏好。
- `Evolution::recall(edge)` 报告局部经历的复查计数，`recall_scalars()` 单独统计保留的经历浮点数。`ReadMode::NoRecall` 保留累计统计，关闭局部回忆。`WithoutRecall(edge)` 只关闭一条边的回忆。`UncheckedRecall` 为无条件相似检索对照。
- 需要等待真实后果时，对同一个体的当前因果前向调用 `model.defer(forward)?`。只有包含不同连接的完整竞争路径适用。`Pending::select_review(&offers)` 在同一版本的机会中返回一个可复查的索引或 `None`。得到真实后果后调用 `model.settle(pending, observed)?`。结算当时的连接及已封存的观察提案，直接学习仍使用 `observe`。未结算对象由调用者持有，不能复制、不能跨个体或重载，不存入快照。
- 两条以上完整路径给出相同预测且实际反馈不符时，核心保留一个待解释事件。后续输入会触发[端口寻址](src/core/evolution/hnsw.rs)和[关系扩散](src/core/evolution/diffusion.rs)。用 `report.finding` 观察提案与检验，用 `evolution().discoveries()` 查看待解及保留数量。只有 `circuit.survey.applied` 为真时，新方法才接管这个位置。其输出还可以作为同一行后续单元的输入。
- `Discovery::Hnsw` 为默认策略。通过首次观察前的 `set_discovery` 设置精确检索、随机抽取、只检索或旧版直接吸收对照。`ReadMode::NoDiscovery` 可对同一个体屏蔽新方法，`ReadMode::NoContinuation` 仅切断新方法向后续单元的显式传递。它们都不能提交反馈。
- 当目标位置的完整路径与某个已验证方法的端口角色唯一对应，顺序却不同时，核心也会试算重排后的方法。若两个预测都符合反馈，报告 `Finding::Ambiguous`。查看 `evolution().transfers()` 了解开放、验证和否决数量。具体位置的 `circuit.survey.transfer` 区分直接验证、推断、冲突等状态。
- 对向量模型或单层 LM 调用 `model.challenge(&materials, budget)?`，材料是原顺序下没有答案的单行输入。得到 `Some(q)` 时，向环境提交 `q.input`，将实际后果交给 `model.settle(q.pending, observed)?`。预算限制内部前向次数，丢弃未结算问题不会形成证据。没有可询问的输入时返回 `None`。宿主提供材料、机会和实际后果。
- `ReadMode::ExactScope` 要求原始顺序，`ObservedOnly` 另允许直接验证过的顺序，`ForceTransfer` 忽略顺序证据并强制执行可唯一匹配的方法。三种干预均不能提交反馈。
- 默认策略下，换序的真实反馈只更新该方法的适用证据，避免把方法选择失败记成共享连接的执行失败。两份材料按原角色还原后地址全部相同、结果相反、只改变一个顺序关系时，核心才在相应情境中建立这一项区分。通过 `evolution().representations()` 读取端口、证据事件号、预测与验证事件。持久状态存证据，重载时重新推导情境。
- `model.challenge` 还会在相反经历之间构造新输入缩小差异，或尝试在未见排列中反驳初步判断。观察 `circuit.survey.context`。只有独立验证过的判断才可产生 `Transfer::Local` 或 `Transfer::Excluded`。没有局部结论时沿用已有顺序判断。相同输入与反馈下，`ReadMode::Pairwise` 关闭局部判断，`ReadMode::WithoutRelation(Relation(i,j))` 只屏蔽依赖该关系的局部路径。首次经历前设置 `Discovery::Pairwise` 可运行 V6 历史策略。

## 用原生经历训练通用模型

[第一轮训练与干预报告](../../experiments/verification/cra-native-training-v1/README.md) · [Rust 训练入口](examples/native_training.rs) · [训练器](src/train.rs) · [独立查询损失](src/lm/loss.rs)

`Trainer::train_episode(support, queries, answers, read, lr)` 接受动态模型。每步从空经历用当前参数重建一段按时间排序的单行示范。查询共用这份状态，每行只输入前缀，单独传入一枚答案 token。只在最后一个有效位置计算全词表交叉熵。查询反传一次并更新冷模型，处理示范时不反传。检查点包含参数和 AdamW 状态。

`ReadMode::Full` 使用完整前向，`AddressOnly` 只允许单元通过地址影响递推活动。干预仅对查询有效。若要单独比较有无示范，传入空的 `support`。训练过程中更新权重后不保留旧表示下的认知单元，持续运行的推理个体仍使用原有快照接口。

## 事件流和工作记忆

[第二轮报告](../../experiments/verification/cra-native-training-v2/README.md) · [神经前向](src/lm/working.rs) · [Rust 实验](examples/working_memory.rs) · [因果测试](tests/working.rs)

`EventBatch.events` 放独立事件的 token 前缀，`steps[t][b]` 选择第 b 条流在时刻 t 的事件行。行号只用于索引，未选行不会进入该条流。输入表可复用同一事件。单个事件受原有 token 上限约束，事件间不增加位置表。样本边界和事件边界由调用方提供，整段历史在一次前向中计算，跨调用不会自动延续。

`GeneralCraLm::forward_events(&batch, ReadMode::Full, WorkingMode::Learned)` 返回每个事件的预测、更新后的工作状态和读写门。每步先用旧状态参与当前预测，再形成下一状态。所有时刻共用原有张量。用 `Trainer::train_events` 训练，监督每条流的末次答案。调用 `forward` 仍走原 token 图。实验保留两个入口的即时测试，也报告原入口的延迟失败。
