# 通用 CRA Rust 原生实现

`cra-general` 是任务无关的 CRA core 及因果 LM 的 Rust 实现。默认使用 CPU `f64`；可选 `cuda` feature 提供混合训练和推理路径：线性层和位置读取的批量矩阵乘法及其反向使用 CUDA FP32，其余算子和梯度累积使用 CPU `f64`。默认优化器在 CPU，训练时也可显式选择实验性 FP32 CUDA AdamW。CUDA 驱动调用由同仓 `cra-gpu` 封装。

### 通用模型从空经历启动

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
- 需要指定层数和轮数时，用 `LmConfig::dynamic` 和 `init_lm_with_layers`。配置中 `slots` 与 `pair_cap` 同为零表示动态布局，两者都为正表示固定布局。原有独立 Session 和外部候选记忆接口限固定布局。下面的图文模型及固定槽参考实验有各自的入口。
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
- [反例后的局部重构、盲测和当前复现脚本](../../experiments/verification/cra-native-evolution-v7/README.md)
- [答对后的追问与迁移边界](../../experiments/verification/cra-native-evolution-v6/README.md)
- [共同出错后的观察重组与符号测试](../../experiments/verification/cra-native-evolution-v5/README.md)
- [设计回顾](../../docs/cra-design-review.md) · [经历复查与延迟反馈](../../experiments/verification/cra-native-evolution-v4/README.md)
- [历史单元交互实验](../../experiments/verification/cra-native-evolution-v3/README.md) 包括配对经历、两步到三步的迁移、符号输出和旧题回归。
- [无槽历史基线](../../experiments/verification/cra-native-evolution-v2/README.md) 使用全新初始化。[早期实验](../../experiments/verification/cra-native-evolution-v1/README.md) 的结果对应当时的固定槽混合架构与历史检查点。

### 用原生经历训练通用模型

[第一轮训练与干预报告](../../experiments/verification/cra-native-training-v1/README.md) · [Rust 训练入口](examples/native_training.rs) · [训练器](src/train.rs) · [独立查询损失](src/lm/loss.rs)

`Trainer::train_episode(support, queries, answers, read, lr)` 接受动态模型。每步从空经历用当前参数重建一段按时间排序的单行示范。查询共用这份状态，每行只输入前缀，单独传入一枚答案 token。只在最后一个有效位置计算全词表交叉熵。查询反传一次并更新冷模型，处理示范时不反传。检查点包含参数和 AdamW 状态。

`ReadMode::Full` 使用完整前向，`AddressOnly` 只允许单元通过地址影响递推活动。干预仅对查询有效。若要单独比较有无示范，传入空的 `support`。训练过程中更新权重后不保留旧表示下的认知单元，持续运行的推理个体仍使用原有快照接口。

### 事件流和工作记忆

[第二轮报告](../../experiments/verification/cra-native-training-v2/README.md) · [神经前向](src/lm/working.rs) · [Rust 实验](examples/working_memory.rs) · [因果测试](tests/working.rs)

`EventBatch.events` 放独立事件的 token 前缀，`steps[t][b]` 选择第 b 条流在时刻 t 的事件行。行号只用于索引，未选行不会进入该条流。输入表可复用同一事件。单个事件受原有 token 上限约束，事件间不增加位置表。样本边界和事件边界由调用方提供，整段历史在一次前向中计算，跨调用不会自动延续。

`GeneralCraLm::forward_events(&batch, ReadMode::Full, WorkingMode::Learned)` 返回每个事件的预测、更新后的工作状态和读写门。每步先用旧状态参与当前预测，再形成下一状态。所有时刻共用原有张量。用 `Trainer::train_events` 训练，监督每条流的末次答案。调用 `forward` 仍走原 token 图。实验保留两个入口的即时测试，也报告原入口的延迟失败。

### 原生图文联合解码（Rust CPU 研究候选）

[multimodal](src/multimodal/mod.rs) 让连续像素块和 UTF-8 字节共享因果骨干及一个 256 类字节输出头。没有外部视觉模型。用 `Mixer::Slots(4)` 选择按时间读写的四槽候选，用 `Mixer::Transformer(3)` 做三头因果注意力对照。两者都能按行并行训练，也能从 `Decoder::session()` 开始，依次传入 `patch` 和 `byte` 做增量推理。每条样本创建新会话，达到配置长度后停止。模型用 `Decoder::to_json` 和 `from_json` 保存及载入推理权重。

[联合实验入口](src/bin/native-joint.rs) 训练同一个模型进行单图分类、左右图指令和英文下一字节预测。图像按四块展开，输入不附带类别。Fashion-MNIST 的十类答案直接使用数字字节 0–9，任务提示是单图 `?`、双图 `L` 或 `R`。模型没有学习任意自然语言看图问答。下面从仓库根目录加载已有本地权重，输出原始字节及 UTF-8 容错显示。

```sh
weights=experiments/runs/cra-native-joint-confirm-v1/slots-48-4-101.json
cargo run --release --locked -p cra-general --bin native-joint -- infer "$weights" interleaved 'Alice' 8
# 也可以在输出长度后传入一张或两张按行存储的 28×28 灰度 u8 原始图。
# target/release/native-joint infer "$weights" interleaved L 1 left.raw right.raw
```

输入布局由调用方指定，必须与训练一致。权重在忽略的 runs 目录，生成命令、数据约定、对照结果和局限见[实验报告](../../experiments/verification/cra-native-joint-v1/README.md)。

### 动态开槽与认知重构（可选）

用 `Mixer::Adaptive(4)` 新建并训练图文模型。每层主链读取前两个位置。推理时，模型根据主链特征估计开槽的净纠错收益，超过成本阈值才把此前的图文输入汇入四个槽。槽的读出与当前查询经逐通道门控合入主链，另一个预测器决定是否保留。两个预测器都从训练样本上两路答案的对错差学习，推理不需要难度标签。旧的固定槽模型继续使用原路径，动态版本需要独立训练。

- 普通 `logits` 和 `session` 默认使用 `Policy::Learned { cost: 0.08 }`。用 `decoder.routed(&batch, policy)?` 取回逐输出的决策及分数，或用 `routed_session`、`prefill_patch`、`prefill_byte` 跳过无需预测的前缀。最后一个输入用 `byte` 或 `patch` 获取分数，`decision()` 查看实际开槽、写回与补算次数。新问题另建会话。
- `Off`、`Always`、`Checked` 和 `Adaptive { gap }` 用于消融，分别为关闭、强制采用、按分差复核、分差触发加复核。学习式路由每次只做一次词表投影。训练仍同时评估两个出口，返回二者的平均交叉熵。
- 如有独立的结构化知识库，可在选取输出字节之前调用 `knowledge.merge(&mut logits, coverage)?`。它用图文模型的预测作为关系查询起点，把到达同一终点的候选概率相加，更新指定字节集合的分数。路径由调用方给出。该接口显式启用，关系读取另计成本。
- [复现实验和限制](../../experiments/verification/cra-adaptive-reconstruction-v1/README.md)列出了固定输出预算下的正确率、真实开槽率、计时和多候选退化。该候选尚未接管通用 LM 的默认路径。

### 从公开示例选择关系路径

[planning](src/multimodal/planning.rs) 在图文解码后、采样前提供可选的有预算搜索。针对离散关系，先用 `Planner::observe` 从单项提示和终点示例学习对应关系。推理时给出无序目标提示和其他关系表上的输入输出示例。模型可以选择原答、组合多步、验证失败后扩大候选范围，或在预算不足时保留原答。只将通过全部示例的候选交给 `Plan::merge`。可以在同一目标的多个查询上复用已确认的计划。

```rust,ignore
use cra_general::multimodal::planning::{Budget, Planner, Search};

let mut planner = Planner::new(&reader, 3)?;
for (cue, example) in &training {
    planner.observe(*cue, example)?;
}
let budget = Budget { trials: 40, hops: 192 };
let report = planner.search(&goal_cues, &public_examples, Search::Recover(budget))?;
if let Some(plan) = report.plan {
    plan.merge(&reader, alphabet, &query_keys, &query_values, &mut logits)?;
}
```

一个提示字节表示一个待推断的关系或空操作。公开示例使用独立的结构化事实表，调用方要提供这些示例。候选长度受提示槽数限制。搜索中的验证跳数和最终执行的跳数分别计费。[路径实验](../../experiments/verification/cra-path-planning-v1/README.md)覆盖缺失提示、错误提示、无提示和同预算随机搜索。原有显式路径接口仍可独立使用。

### 结构化关系读取与组合（可选 CPU 实验）

[relation](src/relation.rs) 接收已分字段的事实、起始状态和关系序列。每次查询共享权重，将预测状态带入下一步。训练只需要最终标签。原有 GeneralCra、文本 LM 和检查点默认行为保持不变。

- `ReadMode::Full` 在完整 CRA 中只更新最后一个查询目标，保留位置、选对、门控和写回。
- `Position` 用一个槽按键寻址，独立读取值。`Factored` 还分开实体与关系的寻址子空间。两者都省去 pair 和写回分支，在一次前向中复用事实投影。
- 使用 `RelationReader::new(core, V, mode, seed)?.trainer(adam)?` 和 `train_step(&batch, &labels, lr)`。输入宽度为 `2*V+R`，其中 V 是状态数，R 是关系特征宽度，最大 token 数包括查询。每个样本的事实数和步数在批内相同。输入键形状为 `[B,F,V+R]`，值为 `[B,F,V]`，起点为 `[B,V]`，每步为 `[B,R]`。
- 轻量路径可用 `trainer.reader().compile_position()?` 生成只读快照。`logits` 在步间传递 softmax 分布，`greedy_logits` 用于确定性离散转移，步间只传最高分状态。后者改变多步预测语义。快照可用 `to_json` 和 `CompiledReader::from_json` 保存及恢复，继续训练后需重新导出。

在仓库根目录复测[已训练样例](../../experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json)，无需下载数据。

```sh
cargo run --release --locked -p cra-general --bin relation-probe -- replay \
  experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json
```

样例使用四个离散状态、三种关系和十二条事实，调用方给定查询路径。适用边界、速度比较、失败案例及训练命令见[实验报告](../../experiments/verification/cra-relation-reader-v1/README.md)。

### 自主组合与重构的研究目标

目标是让训练出的模型在持续任务中提出多个可能跨模块或领域的候选，将未确认想法保留为假设，选择少量有成本的验证，再根据实际反馈决定是否组合、修正、采用或回滚，并把可用结果接回任务状态。候选可能单独无益、组合后才有效；按输入规模选择不同方案与在同一任务内分阶段接力也是不同机制。应同时计入提案、验证、切换和最终执行的成本，并观察各类负载的退化，不能只用平均收益或模型生成的解释作为成功证据。

这是研究目标，不是当前 core 已具备的能力。现有 hard top-k 的排序不可微，候选支持集外的关系没有经该选择得到直接梯度；core 内的 slot 写回和推理缓存也不等同于跨任务步骤的验证后记忆。可探索用真实训练轨迹、候选/反馈与成本相关的学习信号来训练提案和验证决策，但必须在独立留出的任务上测量，并与等预算的简单策略和搜索对照。仿造人类措辞、重放老师轨迹或执行固定规则不能证明自主跨领域联想。

当前提供一个实验性 Rust 合成探针：[环境与评分器](src/cognitive_probe.rs)接收模型提出的候选与有限探针请求，支持单方案、按规模分流、顺序接力和条件接力；最终隐藏样本只在回合终止后评分。[模型驱动](src/bin/cognitive-probe.rs)在训练集用固定教师轨迹做 next-token 训练，并让模型在独立的 Dev/HeldOut 回合自回归生成动作。格式错误、无效动作和未完成回合均计入结果。`grammar` 仅约束输出语法，`unconstrained` 不约束；报告保留实际 token、已公开的反馈及调用计数。示例：

```sh
cargo run --release -p cra-general --bin cognitive-probe -- \
  --train-episodes 2 --dev-episodes 1 --heldout-episodes 1 --epochs 1 \
  --context 384 --width 4 --slots 3 --pairs 2 --decode grammar
```

它使用三种匿名操作、一维规模和少量手写曲线，只测试受限环境中的动作链，不代表真实硬件、跨学科泛化或自主创造能力。候选可以直接提出完整 DSL，父候选可以为空或尚未验证；因此它还没有证明模型将已验证想法写回并用于重构。有限语法 oracle 是离线评分上界，不是被测模型；训练教师的候选与探针位置固定，也不证明自主探索。报告里的模拟任务与交互成本不含模型生成的 FLOPs、耗时或能耗，不能据此宣称优于穷举的总算力。多槽或多 pair 配置本身也不是机制有效性的证据。

另有 CPU 实验入口 `cognitive-policy`：以模型自己采样的动作和终局所选方案的模拟回报做 on-policy 策略梯度，不注入教师候选，训练中不枚举 oracle。`--mask syntax` 是默认设置，只约束动作语法；模型仍可能生成环境无效的动作。可选的 `--mask public-state` 只在动作首 token 根据公开确认的候选状态和剩余探针预算筛选动作类型，后续参数仍由模型从原语法中生成。它不会生成、选择或排序候选，也不会替模型执行验证、接受、拒绝或写回；该约束本身不能作为模型学会这些规则的证据。报告逐 token 记录实际采样支持集、裁剪数、强制选择数和掩码耗时；`mask_seconds` 单列支持集构建时间，`generation_seconds` 仍包含模型前向。`--feedback hidden` 隐去后续输入中的探针测量值，用于与 `visible` 对照，但动作事件与预算仍可见。训练只在当前参数快照采集的整批轨迹上更新一次，并校验行为概率；该实验路径会物化 `[B,T,V]` 的 logits 与 cotangent，尚不适合大词表大批次。可在同一合成任务、随机种子、动作/探针预算和相同掩码模式下调用 `cognitive-baselines --model-report` 配对固定方案、随机提案与有界目录搜索；这些对照并不自动匹配模型的 FLOPs 或训练成本。例：

验证反馈的槽写回另由低层 API 显式启用：`GeneralCraLm::forward_low_memory_with_feedback_mask` 与 `Trainer::train_policy_gradient_batch_with_feedback_masks` 接收逐 token 的 `feedback_seen` 布尔掩码。仅当一条完整公开探测回执已进入该 token 的因果前缀后，写回许可才打开，并沿后续有效 token 保持打开；visible 与 hidden 消融可共享相同事件掩码，测量数值仍只通过实际输入 token 进入模型。该门是全局逐 token 的硬许可，禁止未观察到完整回执时写入整个槽 delta；它不将回执绑定到特定候选，也不会判断结果是否有利，许可打开后仍由可微的模型 write gate 和 delta 处理输入。因此它不是候选级验证器，也不能证明模型学会了按收益选择写回。槽状态在完整因果前缀上每次重算，不跨独立调用缓存；调用方必须只在回执编码完整后从其后的 token 起置位，并在 rollout 与训练重放中传入相同掩码。

实验入口还支持 `--mask public-parameters`，从公开历史和规则约束候选 ID、操作、阈值、父项及探测参数，并保留其他选项由模型采样。合法前缀检查会扫描公开尺度域，并最多检查候选容量加一条未评分的策略完成形式，以排除无后继的前缀；这部分时间计入掩码开销。该约束不是模型学会规则，也不挑选最优候选；其公开能力约束比当前模拟器执行器的实际检查更严格。`--feedback-writeback on` 启用上述写回许可。`--baseline leave-one-out` 使用同批其他轨迹的回报均值，单条轨迹回退零基线。`--probe-bonus` 默认 0；非零时仅在训练轨迹含完整公开探测回执时加一次奖励，与数值大小无关。原始任务回报、探索奖励和评估结果分别记录，探索奖励可能鼓励无益探测，应做关闭对照。

`--candidate-memory on` 是 CPU 实验性候选级路径，与全局 `--feedback-writeback on` 互斥。它为每个公开候选编号维护独立槽：空父提议不写入验证内容；组合提议从模型所选父槽初始化；完整探测回执只更新所属候选，拒绝时清除该槽。候选编号 logits 分别读取各自槽，候选动作可以读取公开的活跃槽。在线生成在动作调用之间保存槽张量，并从上次边界扫描新 token；训练将轨迹与事件计划绑定，从空槽在单张 tape 上重放，使后续动作损失能跨回执更新反传。语言模型的前缀 core 仍重算，当前路径尚不是持久化到检查点的跨任务记忆，也不证明门已经学会挑选有益方案。增量底层 API 接受的 bank 和边界必须来自同一可信事件账本；API 本身不能证明来历或增量前缀生命周期一致。

仅离线评估会把实际最终方案与受支持的单操作基线比较，记录扣除交互成本前后的改善；训练轨迹不调用该比较。多种子配对入口为 `experiments/run_candidate_memory_multiseed.sh`，候选路径缺失时脚本拒绝回退。它使用 Python 汇总已经生成的结果，训练和推理仍由 Rust 执行。

```sh
cargo run --release -p cra-general --bin cognitive-policy -- \
  --seed 42 --updates 2 --episodes-per-update 4 --dev-episodes 1 --heldout-episodes 3 \
  --width 2 --slots 2 --pairs 2 --rounds 2 --context 128 \
  --max-actions 6 --max-probes 2 --max-action-tokens 16 --feedback visible --mask public-state > policy.json
cargo run --release -p cra-general --bin cognitive-baselines -- \
  --seed 42 --dev-episodes 1 --heldout-episodes 3 --max-actions 6 --max-probes 2 \
  --model-report policy.json > controls.json
```

前向、反向、离散 top-k 选择、next-token 交叉熵、AdamW 与训练循环用 Rust 实现；训练与推理不调用 Python。CUDA feature 通过 `cra-gpu` 的 FFI 使用 NVIDIA 驱动和 cuBLAS。本 README 不包含性能基准，也不对训练效果作超出所测任务的结论。

## 1. 定位（Rust 是主实现；Python 仅一次性夹具/前期验证）

- **Rust 是主实现。** 模型前向、tensor 级反向 tape、core 的 27 个参数及语言模型参数命名空间、判定错误消息、优化器与训练器都以 Rust 代码为准。
- **Python 用于离线夹具、校准与实验结果汇总：**
  1. 离线、一次性生成 committed 数值夹具 `tests/fixtures/*.json`（`tools/generate_fixtures.py`）。该脚本不是 Cargo target，CI/测试不调用它。
  2. 设计阶段的前期校准与探针（`research/general-cra` + torch 2.8.0），其数值被固化进 `tests/fixtures/training_calibration.json`。
  3. 汇总已经由 Rust 实验程序生成的结果，例如 `experiments/cognitive_policy_summary.py`；它不参与训练或推理。
- **测试不执行 Python。** `tests/support/mod.rs:1-13` 明确说明：夹具按数据读取，Rust 实现与之比对，模块中没有任何 Python 执行路径。
- **夹具可复现。** `tools/generate_fixtures.py --check` 会在临时目录重生成两次、要求两次逐字节一致，再与 committed 文件及 manifest 的 SHA-256 比对（`tools/generate_fixtures.py:24-30`）。
- **依赖。** 默认使用 `serde_json` 读取 JSONL；可选 `cuda` feature 依赖同仓 `cra-gpu`。模型训练与推理不调用 Python。

### 原生文本训练与推理

新建 `train-text` 模型时默认采用动态布局。显式提供 `--slots` 或 `--pairs` 选择固定槽对照。恢复已有运行时沿用其配置。两种布局的参数集合不同，不能直接交换权重。本轮仅检查初始化、前向与零步检查点，没有执行训练。

`train-text` 逐行读取 UTF-8 文本或 `.jsonl` 中的 `text` 字段，每行视为独立文档，默认使用 256 个 UTF-8 字节 token。可重复传入 `--data`，按给定顺序流式读取多个语料分片；恢复时须保持文件及其顺序一致。可选 Rust 原生 byte-level BPE 从训练语料拟合子词合并；它保留字节回退，因此源文本可以无损编码和解码。窗口重叠一个 token，保留窗口交界处的预测目标，文档不会拼接。

训练默认按源顺序取批次；新运行可通过 `--shuffle-buffer N --seed 42` 启用确定性的有界批次打乱。该缓冲局部重排最多 `N` 个已读取批次，不是对整个语料的均匀随机排列，也不打乱批次内部的文档窗口。每个 epoch 排空缓冲后才进入下一轮，随机状态、源游标和未消费批次一同保存到检查点；恢复时未显式指定的打乱参数沿用检查点，显式指定时必须一致。`N` 最多 4096，并按批次尺寸限制缓冲中 token、掩码及固定开销的估算值不超过 64 MiB；序列化、恢复和分词本身还会占用额外内存。启用打乱的运行使用新检查点格式，旧版本读取器会拒绝它。新格式的运行检查点将游标段限制在 256 MiB；单独加载数据游标文件的 API 会整体读取文件，不受该外层限制。源文件检查使用长度和修改时间，并不验证内容哈希。

运行检查点保存会分两遍计算游标长度与校验和，并直接写入原子临时文件；打乱批次的十六进制数据按固定大小分块编码，无须先构造完整编码字符串。运行检查点加载通过有界读取器解码游标，不再先把整个游标段复制到独立内存缓冲；打乱游标解码直接从 JSON 解析器提供的字符串缓冲构建最终批次数组，避免再复制整份 hex 字符串；JSON 解析器本身仍需缓冲完整的 hex 字段。单独调用数据游标的 `to_bytes` 仍会返回完整内存缓冲；保存和加载仍需要打乱批次快照及其他工作空间，64 MiB 不是总进程内存上限。

训练和评估可用 `--data-format auto|text|jsonl` 覆盖按扩展名判断的默认行为，并用 `--text-key content` 选择 JSONL 的其他顶层字符串字段；这两个选项对 tokenizer 拟合和模型训练一致生效。训练恢复时，未指定的格式和字段沿用检查点中的设置；显式指定时必须与原运行一致。评估使用其自身指定的数据格式和字段。

纯文本输入会先分块校验每篇文档，再按窗口读取：字节分词的工作内存随窗口大小增长；BPE 对不超过 256 KiB 的文档使用堆编码，对更长文档按 merge rank 流式处理，工作内存受窗口、读取缓冲区和规则数约束。长文档且 merge 数不少于 8192 时使用稀疏事件跳过不相关规则，并以可暂停的续处理栈保持精确顺序；稠密状态仍可能退化，最坏需要 O(NM) 操作。活跃稀疏流使用 v5 数据游标保存续处理状态，旧版本不能恢复它；旧 v1–v4 活跃文档恢复后仍使用原算法直到文档结束。BPE 拟合纯文本或 JSONL 时会扫描并校验完整记录，只保留有界样本。JSONL 实际训练会先完整校验记录，再把最后一个匹配的字符串字段逐步解码到临时 spool，随后按窗口训练；内存不随记录长度增长，但临时磁盘空间会随解码后字段长度增长。游标只记录源行边界、spool 偏移和有限的分词状态，恢复时会重新校验源行并重建 spool，不保存临时路径或完整文本。Unix 上 spool 使用 0600 权限并立即 unlink；其他平台在流关闭或报错时删除命名临时文件。

训练反向传播只保留参数梯度，在对应 VJP 完成后释放中间节点的梯度；需要检查所有中间梯度时仍可使用公开的诊断反向接口。 训练器的 CPU AdamW 直接更新模型权重，不再保留另一套完整 FP64 参数；恢复时直接接管已解码的动量，不先分配另一对零动量。两套 FP64 动量、梯度和前向工作区仍需内存。模型存在其他只读克隆时，更新会按写时复制隔离克隆。独立使用的公开 AdamW 仍保留自身参数。

CPU 线性层及分块语言模型输出头在计算量达到阈值时使用 Rust 标准库线程，按互不重叠的输出或输入行分片，并保持每个数值的归约顺序；训练输出头反向按实际监督行数选择线程数。默认线程数不超过 8 或进程可用 CPU 数，可在启动前设置 `CRA_GENERAL_CPU_LINEAR_THREADS=1` 使用单线程，或设置更大的正整数指定上限；该设置在进程内首次使用时读取。小规模计算仍走串行路径。

CPU 的训练、评估和生成在启用 `--low-memory` 时逐行计算 position attention，并在反向时重算分数，避免保存其 `[B,T,S,T]` 分数和权重及边展开中间量。内部低内存路径逐目标计算左右端点分数、选择 pair，并在反向时重算选中分数；它只暂存当前目标的 `[S,T]` 分数和梯度，无须保留完整 `[B,T,S,T]` 端点分数网格、`[B,T,T]` source mask 或边展开索引。选中 pair 的结果仍随 `B*T*S*K` 增长，并可能因数值检查和反向重算增加计算；稠密长序列的计算量仍至少随 `T` 平方增长。公开前向接口保留完整诊断节点。

CUDA 的内部低内存训练、评估和生成也按目标块重算位置分数，并以 FP32 CUDA 矩阵乘法计算位置读取及其反向；块大小由显式设备预算和常驻设备内存决定，主机侧权重块以 8 MiB 为目标，单个目标超限时仍至少保留一行。同一次前向或反向内复用设备端 content 缓冲，反向每块的 content 梯度在主机累加。分块会改变 FP32 归约顺序，因此结果不保证与完整矩阵乘法逐位相同。使用主机 pair 选择器时端点也逐目标重算；显式 CUDA pair 选择器仍使用完整端点网格和临时 source mask。该 CUDA 路径尚未实机验收。

训练专用输出头按有效 token 行分块计算 logits、交叉熵及梯度，不构造完整 `[B,T,V]` logits 和 cotangent；单块 logits 和输入各以 8 MiB 为目标上限，若单行本身超过上限则至少保留一行。训练反向在完成 logits 检查及每行损失计算后原位复用 logits 块保存 cotangent；CPU 大块并行仍需有界输入梯度暂存，CUDA 训练仍需设备输出头梯度工作区；仅前向的评估和生成按前向工作区预算临时复用输出头权重，不要求为梯度预留显存。分块归约可能与整块 CUDA 结果有浮点差异；设备数值尚未验收。

对于超出常规权重缓存、且显存预算足以建立临时输出头 session 的多块 CUDA 训练，权重梯度在设备端跨块以 FP32 累积，全部分块结束后只下载一次；输入梯度仍逐块返回 CPU。预算计入常驻权重、梯度缓冲及前向或反向的峰值工作区。与逐块下载后以主机 FP64 累加相比，这会改变跨块舍入，小梯度可能丢失，也可能更早出现溢出。梯度有限性在最终下载时检查，因此极端情况下后续分块错误可能先于此前的梯度溢出被报告；设备数值和传输收益尚未验收。预算不足时继续使用原有逐块路径。

```bash
cargo run --release -p cra-general --bin train-text -- \
  --data corpus.txt --seq-len 8 --width 8 --batch 1 --accumulation 2 \
  --low-memory --steps 10 --checkpoint cra-text.bin
cargo run --release -p cra-general --bin train-text -- \
  --data corpus.txt --tokenizer bpe --tokenizer-vocab-size 2048 \
  --tokenizer-sample-bytes 131072 --seq-len 8 --width 8 \
  --steps 10 --checkpoint cra-bpe.bin
cargo run --release -p cra-general --bin train-text -- \
  --data corpus.txt --tokenizer bpe --layers 2 --seq-len 8 --width 8 \
  --shuffle-buffer 4 --low-memory --steps 10 --checkpoint cra-two-layer.bin
cargo run --release -p cra-general --bin train-text -- \
  --data corpus.txt --layers 1 --rounds 2 --seq-len 8 --width 8 \
  --low-memory --steps 10 --checkpoint cra-two-round.bin
cargo run --release -p cra-general --bin train-text -- \
  --data corpus.txt --seq-len 8 --batch 1 --accumulation 2 --low-memory \
  --steps 10 --resume cra-text.bin \
  --checkpoint cra-text-resumed.bin
cargo run --release -p cra-general --bin generate-text -- cra-text.bin 'hi' 4 --low-memory
cargo run --release -p cra-general --bin export-inference -- cra-text.bin cra-inference.bin
cargo run --release -p cra-general --bin generate-text -- cra-inference.bin 'hi' 4 --cached
cargo run --release -p cra-general --bin generate-text -- cra-inference.bin 'hi' 4 --cached --streaming-prefill
cargo run --release -p cra-general --bin generate-text -- cra-two-layer.bin 'hi' 4 --cached --streaming-prefill
cargo run --release -p cra-general --bin generate-text -- cra-text.bin 'hi' 4 --cached --sample --temperature 0.8 --top-k 40 --seed 42
cargo run --release -p cra-general --bin eval-text -- cra-text.bin \
  --data heldout.txt --seq-len 8 --low-memory
```

`eval-text` 使用检查点中的 tokenizer 对指定语料计算按有效 next-token 数加权的平均负对数似然和困惑度；可重复指定 `--data`，用 `--max-batches` 限制评估批次数。困惑度以该 tokenizer 的 token 为单位，不同 tokenizer 的数值不宜直接比较。评估只读取给定语料、不更新权重；输出头按有效行分块，检查全部有效位置，但不构造完整 `[B,T,V]` logits 或梯度缓冲。

训练可选 `--lr-schedule cosine --schedule-steps 10000 --warmup-steps 500 --min-lr 0.0001`，以 `--lr` 为峰值先线性预热，再在总更新步数内余弦衰减到最低学习率。不预热时首步使用峰值；仅有一步的计划首步使用峰值，后续保持最低值。`--steps` 仍表示本次运行要执行的更新数；`--schedule-steps` 表示整个计划的更新数，超过后保持最低学习率。调度配置保存在运行检查点中，恢复时默认沿用；若显式指定，必须与已保存配置一致。

梯度按有效目标数加权后执行一次 AdamW 更新。训练入口逐个读取和消费微批，累积步数增加时不必同时保留全部输入批次；读取或前向出错时不会提交该次优化器更新。`train-text` 将模型、优化器、tokenizer merges、数据游标和运行设置保存到同一个原子检查点；恢复和 `generate-text` 使用检查点里的同一 tokenizer。BPE 默认最多读取 256 KiB 文本样本，`--tokenizer-sample-bytes` 最大 1 MiB，词表请求上限为 32768 项；可用重复 pair 不足时实际词表会更小。所有有界样本都使用增量 pair 计数与索引；样本字节上限不是拟合过程的内存上限，索引本身还会占用内存。直接调用 tokenizer 编码时，不超过 256 KiB 的输入使用增量合并堆，时间复杂度为 O((N+M) log N)、额外空间为 O(N+M)；更长输入使用逐 merge 扫描，时间复杂度为 O(NM)，工作区为 O(N)。流式训练的长文档也按 merge rank 处理，规则很多时可能很慢。这里 N 为字节数，M 为 merge 数。BPE 不做 GPT 风格预切分，也不兼容现有 GPT tokenizer 文件。

拟合新 BPE 时可传入 `--tokenizer-sample-strategy reservoir`，用固定种子的文档级蓄水池扫描全部数据源，让后面的文档也有机会入样；默认 `prefix` 保持原有按文件顺序取前缀的行为。采样至多保留 1024 篇非空文档的 UTF-8 前缀，按文档数均摊源文本字节预算；少文档时动态调整配额，单篇文档可使用完整预算。每篇文档单独参与拟合，不跨文档合并。整个语料会逐文档校验，被选中的文档会再次读取，因此长文档可能被完整扫描两次；长文档内部仍只取前缀。样本字节上限不是进程内存上限，token 数据和拟合索引需要额外空间。恢复训练直接使用检查点中的 tokenizer，不能再显式指定采样策略；兼容旧用法的 `--tokenizer-sample-bytes` 在恢复时不会重新拟合，也不会与原拟合请求比较。

`train-text --layers N` 可训练多个参数独立的因果 CRA 层，默认一层、最多 37 层；`--rounds R` 指定每层共享参数的活动更新轮数，默认一轮、最多 16 轮。每层和每轮沿用相同的有效位置掩码和因果约束。固定槽布局当前每轮重建 mask 和源投影，计算量与 tape 内存随轮数增加；这不是已验证的算力节省方案。训练图中的激活 reshape 节点共享底层数值缓冲，修改共享 tensor 时才复制；训练仍需保存其他中间值和优化器状态。恢复时省略 `--layers` 或 `--rounds` 会沿用检查点中的值，显式传入则必须一致。单轮训练检查点保持原有格式；多轮模型使用新版本，旧程序会拒绝读取。

`export-inference` 可从训练检查点导出只含模型参数和 tokenizer 的推理包：单轮单层为 `CRAINF01`、单轮多层为 `CRAINF02`，多轮为 `CRAINF03`。导出完整验证源检查点，目标文件必须不存在。`generate-text` 和 `eval-text` 同时接受推理包和训练检查点；推理包不能用于续训，续训仍需原训练检查点。导出使用同目录临时文件和硬链接创建目标，目标文件系统须支持硬链接。

恢复时会校验语料文件元信息、批次配置、学习率及其调度、累积次数、设备、低内存模式和 tokenizer 选择；未指定的 `--batch`、`--seq-len`、`--accumulation` 和低内存模式从检查点恢复，显式指定时必须一致（可用 `--no-low-memory` 显式指定关闭）。显式指定的 `--width`、`--slots` 和 `--pairs` 也必须与模型一致。设备仍需按原运行指定，CUDA PTX 须再次显式提供；请求的 BPE 词表上限也保存在运行设置中，即使实际可用合并较少也能用原值恢复。检查点不保存未提交的微批梯度。生成默认使用贪心选择，也可显式启用 `--sample`，通过 `--temperature`（默认 1）、`--top-k`（默认全词表）和 `--seed`（默认 0）控制温度、候选数及可复现的随机流；超过词表大小的 top-k 按词表大小处理，平分时优先较小 token ID。相同种子要求 logits 与浮点实现一致，CPU 和 CUDA 的舍入差异可能改变结果。默认完整重算前缀；单轮的单层和多层 CPU 模型均可选 `--cached`，首次完整检查提示词，之后按层缓存历史源投影并只计算新增目标。缓存生成尚不支持多轮模型或 CUDA；各步共享只读 core 参数，训练修改权重时使用写时复制。CPU 另可显式添加 `--streaming-prefill`，逐 token 构建源缓存以降低长提示词的预填充峰值；L 层的持久源缓存约为 O(LTW)，单目标工作区约为 O(TW + ST + SKW)，其中 K=min(pair_cap,T²)，仍会随模型和上下文增长。成功时结果与完整预填充对照一致，但提示词的多个位置或计算阶段同时出现数值错误时，报告的首个错误可能不同。输出头把 token 无损展开为原始字节；任意生成的 byte 序列仍可能不是合法 UTF-8。生成长度须在模型 `max_tokens` 内。此入口从随机初始化训练 CRA LM，不导入 GPT 等预训练权重。

在具有 CUDA 驱动和 cuBLAS 的 64 位 Linux 主机上，可在上述训练或生成命令中增加 Cargo 参数 `--features cuda`，并在 `--` 后增加 `--device cuda:0`，可选 `--cuda-budget BYTES`。设备不可用时直接报错。此路径在线性层及位置读取的矩阵乘法前后传输数据；线性权重采用有界缓存，按形状和 FP32 位模式精确匹配，并在工作区预算不足时淘汰。最近一组线性输入行也可在显式缓存限额内按形状和 FP32 位模式精确复用上传，供连续的同输入前向投影和反向 VJP 共享；输入变化或进入不消费线性输入的其他 CUDA 工作区前会释放。超出普通缓存限额的大词表输出头，在设备预算允许时可临时跨分块复用权重；预算不足时继续使用常规 CUDA 路径。缓存缓冲仍计入 CUDA 预算。非线性、默认 pair 选择、损失和梯度累积仍在 CPU，尚非设备驻留或多卡训练。这些矩阵乘法的 f64 输入和反向梯度会舍入到 FP32，可能下溢；反向是该混合精度计算的近似梯度，不保证与纯 f64 逐位相同。分块生成在极接近平分时也可能因舍入改变 token 选择。当前主机没有 CUDA，设备数值验证尚未运行。

在支持 SM80 的 NVIDIA GPU 主机上，可从仓库根目录编译仓库内核并显式执行设备测试：

```bash
nvcc -ptx -arch=compute_80 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  crates/cra-gpu/kernels/general_pair_select_f64.cu -o /tmp/cra-general-pairs-f64.ptx
export CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX=/tmp/cra-general-pairs-f64.ptx
cargo test -p cra-general --features cuda --test cuda_lm -- --ignored
cargo test -p cra-general --features cuda --test cuda_multilayer -- --ignored
cargo test -p cra-general --features cuda --test cuda_multilayer_cli -- --ignored
cargo test -p cra-general --features cuda --test gpu_linear -- --ignored
cargo test -p cra-general --features cuda --test cuda_weight_cache -- --ignored
cargo test -p cra-general --features cuda --lib -- --ignored --test-threads=1
cargo test -p cra-gpu --test general_pair_select_f64 -- --ignored
```

实验性 `DeviceAdamW` 可通过训练参数 `--trusted-adamw-ptx /tmp/cra-general-adamw.ptx` 显式启用，参数、一阶和二阶矩及梯度使用打包 FP32 设备缓冲区，梯度范数和裁剪系数使用 FP64 缩放平方和归约。启用时已有状态会转为 FP32；训练步上传梯度并只下载供下一轮主机前向使用的参数，moments 留在设备，检查点生成时再下载真实矩状态。设备优化器检查点记录其后端，续训时必须再次提供可信 PTX，推理只需模型和 tokenizer。检查点恢复会临时分配替换缓冲区。此路径尚未经过 GPU 数值验收。数值预检失败不会提交更新，但异步设备故障无法保证回滚。调用者必须保证 PTX 由仓库内核按指定 ABI 和严格数学参数编译；任意 PTX 可在设备上执行代码。可在上述主机编译内核并执行设备测试：

`optim::ParameterLayout` 提供按名称排序的参数布局和 f64/f32 有限值转换，记录形状、偏移、长度与 decay 标志。

```bash
nvcc -ptx -arch=compute_80 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  crates/cra-gpu/kernels/general_adamw.cu -o /tmp/cra-general-adamw.ptx
export CRA_GPU_GENERAL_ADAMW_PTX=/tmp/cra-general-adamw.ptx
export CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX=/tmp/cra-general-pairs-f64.ptx # 已按上文编译
cargo test -p cra-gpu --test general_adamw -- --ignored
cargo test -p cra-general --features cuda --test cuda_text_cli -- --ignored
```

`--low-memory` 路径不构造 `[B,T,T,T]` pair mask 或 `[B,T,S,T,T]` pair-score 网格。CPU 选择器对右端点排序并合并每个左端点的候选流，保留浮点舍入形成的平分和索引稳定排序；它省略 `pair_scores` 诊断节点。候选分数大量相等时仍可能退化，其他张量也占内存，因此这不是无限长上下文或多卡方案。

训练、生成和评估 CLI 均可在 `--device cuda:0 --low-memory` 下显式传入 `--trusted-pair-select-ptx /tmp/cra-general-pairs-f64.ptx`，启用 FP64 CUDA pair 选择；内核可用上面的 `nvcc` 命令编译。此参数表示调用者确认 PTX 由本仓库内核按文档中的 ABI 和严格数学参数编译：任意 PTX 可以在设备上执行代码。训练检查点会记录选择器模式，但不保存 PTX；恢复此类运行时必须再次提供可信 PTX，不能静默切换为 CPU 选择器。Rust API 仍可通过 `CudaBackend::open_with_pair_select_ptx` 显式启用。设备端 pair 选择尚未在本机验证。

实验性分区 FP64 pair 选择器可在训练、生成和评估 CLI 中以 `--device cuda:0 --low-memory --trusted-pair-select-partitioned-ptx /tmp/cra-pairs-partitioned.ptx` 显式启用，不能与 `--trusted-pair-select-ptx` 同时使用。Rust API 提供 `TrustedGeneralPairPartitionedPtx` 和 `CudaBackend::open_with_experimental_pair_select_ptx`。调用者必须确认 PTX 由仓库内核按指定 ABI 和严格数学参数编译。它在 cap 不超过 4 时完整枚举合法 pair 后分区合并，更大 cap 回退原选择器；默认 CUDA 路径不启用它。训练检查点用独立格式记录该选择器，续训时须再次提供对应 PTX；旧版本会拒绝新的检查点格式。当前环境没有 nvcc 或 GPU，这个实验内核尚未编译或实机验证，不能作为已验收功能。

```bash
nvcc -ptx -arch=compute_80 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  crates/cra-gpu/kernels/general_pair_select_f64_partitioned.cu -o /tmp/cra-pairs-partitioned.ptx
CRA_GPU_GENERAL_PAIR_SELECT_F64_PARTITIONED_PTX=/tmp/cra-pairs-partitioned.ptx \
  cargo test -p cra-gpu --test general_pair_select_f64 device_partitioned_selector_matches_full_sort_for_small_and_fallback_caps -- --ignored
export CRA_GPU_GENERAL_PAIR_SELECT_F64_PARTITIONED_PTX=/tmp/cra-pairs-partitioned.ptx
cargo test -p cra-general --features cuda --test cuda_partitioned_text_cli -- --ignored
cargo test -p cra-general --features cuda --test cuda_partitioned_inference -- --ignored
```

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
  -> 一个或多个参数独立的 causal core（每层可共享参数多轮更新槽状态）
  -> 仅 valid 行 lm_head
  -> logits [B,T,V]（padding 行精确 0）
```

单层模型的 core 节点和参数沿用 `core.*`；多层模型按 `core.layers.{i}.*` 命名，每层使用自己的参数。输入嵌入位于层栈之前，输出头位于层栈之后；这些层级命名不表示同一槽状态在多轮间被复用。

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
| `src/weights.rs` | 动态核心 9 键、固定核心 27 键，LM 另有 4 键、形状校验、`init_core`/`init_lm` |
| `src/core/mod.rs` | `GeneralCra`/`Batch`/`Forward`/`Gradients`/`SelectionTrace` 公开门面与校验顺序 |
| `src/core/build.rs` | 单轮与共享参数多轮前向建图：edge-only 投影、pair 选择与槽状态写回 |
| `src/core/backward.rs` | cotangent 校验、valid 行 seed、梯度收集、参数/输入梯度有限性检查 |
| `src/lm/mod.rs` | `GeneralCraLm`/`TokenBatch`/`LmForward`；valid 行 embedding 与 head |
| `src/lm/loss.rs` | 相邻 valid pair、数值稳定 CE 与 logits cotangent |
| `src/optim/adamw.rs` | 全局裁剪、解耦衰减、`expm1` 偏差校正、先预检再原地更新；避免全参数暂存副本 |
| `src/train.rs` | `Trainer` 按布局构造 AdamW、单步训练、写回权重 |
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

- `GeneralCra::new` 校验布局对应的键与形状，**不**校验有限性（`src/core/mod.rs:230-245`）；有限性由 `forward` 报 `NonFiniteParam`。
- `Forward` 拥有自己的 tape，因此不存在“脱离 tape 读值”的接口（`src/core/mod.rs:150-155`）。
- `Gradients::node(name)` 对已注册节点物化稠密数组（未触达为精确零），未注册名返回 `None`（`src/core/backward.rs:43-84`）。
- LM 的 `Gradients::input()` 为空 `Vec`（token id 是离散量），单层模型的 `params()` 含 13 个动态布局键或 31 个固定布局键（`src/lm/mod.rs:473-484`）。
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
5. 所有 core 参数有限（相对名）；
6. valid 行 embedding 有限，消息同 core 的 `valid tokens must contain only finite values`；
7. valid 行 logits 有限，消息 `non-finite values in valid language-model logits`。

`Error` 的 `Display`：`Value` 原样输出消息；`NonFinite(name)` 输出 `non-finite values in {name}`；`NonFiniteParam(name)` 输出 `non-finite values in parameter {name}`，其中 `name` 不带 `core.` 前缀（`src/error.rs:57-73`）。

## 4. 训练示例命令

### 4.1 训练 CLI

```bash
cargo run --release -p cra-general --bin cra-general --locked --offline -- --steps 50 --seed 0
```

以下数值来自改为动态布局之前的固定槽历史运行。新版本尚未实测训练曲线。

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

## 7. 限制与未覆盖

- **CUDA 是混合路径。** 线性层与位置读取的矩阵乘法及其 VJP 在设备上以 FP32 执行；相同输入行的多次投影可在限额内复用一组输入缓冲。可显式启用 FP32 GPU AdamW 和 FP64 GPU pair 选择，其他算子与梯度累积仍在 CPU 上。尚无完整的设备驻留或多卡训练，本机没有设备验收结果。
- **多轮与架构边界。** LM 支持共享参数的多轮 slot 迭代，但不含外部验证器的内生门控持久写回；无 RoPE、无 packed document 边界隔离，也没有权重 tying。默认贪心生成重算完整前缀；CPU 可选源投影缓存，CUDA 暂无增量 cache。`Trainer` 的独立 checkpoint 保存模型和优化器；`train-text` 的运行 checkpoint 另外保存数据游标、运行设置及可选学习率调度，不保存未完成的微批梯度。
- **无预训练 LM。** `GeneralCraLm` 是从确定性初始化开始训练的 CRA 模型；BPE 提供训练语料子词表示，但当前不导入 GPT 等预训练架构或权重。本仓库现有验收任务只是 16 词表、长度 16 的合成循环 next-token 任务，不构成对自然语言能力或泛化的证据。
- **pair 选择开销。** 默认路径的有序 pair 网格占 `O(B*S*T^3)` 存储；低内存路径不物化网格，CPU 以排序和候选流合并求精确 top-k，最坏情况下仍可能扫描大量平分候选。两者都可能在大 `T` 时耗尽内存或花费大量计算时间；尚无规模化性能验收。
- **top-k 是离散选择。** `indices`/`valid`/`weights` 不可微，梯度只经 `GatherLast`/`GatherRows` 到达被选位置；平局顺序由 flat index 决定，不应对平局做梯度断言。
- **检查策略是 crate 内部实现。** `Check::Full`/`Check::None`、`Vjp` 与 `Tape::push` 均非公开 API（`pub(crate)`，`src/tape/mod.rs:61-66`、`:264`）；`Check::None` 的白名单（core 参数叶子 + LM embedding/head）变更需同步更新本文与测试。
- **AdamW 容差按当前夹具量级校准。** `2e-15` 的状态容差与 `1e-15` 的 `grad_norm` 相对容差对应 `a[4]/b[2]/c[3]`、值 `<=0.4`、梯度 `<=10` 的 4 步夹具（`tests/adamw_parity.rs:20-21`）；改变张量规模或范数算法需要重新校准，不能沿用该容差。
- **无规模化性能结论。** 尚未做系统性的规模化 benchmark，也不声称相对 Python 或任何实现的性能优势；小规模本机测试不能推断大型模型或 CUDA 的吞吐。
- **夹具加载面。** Rust 测试直接按文件名加载 `forward.json`/`gradients.json`/`lm.json`/`adamw.json`/`erf_table.json`/`lm_init.json`/`training_calibration.json`；`tests/fixture_manifest.rs` 另行校验 manifest 与文件的对应关系和摘要。`tests/support` 带 `#![allow(dead_code)]`，因此“某个夹具加载器不再被调用”不会触发编译警告，新增/删除夹具时需人工检查调用点。
- **LM 的 `logits` 节点语义。** 本实现的 `logits` 节点是掩码后的 `[B,T,V]`（padding 精确 0）；参考导出器记录的是 head 的原始 pre-mask 输出。valid 行一致，padding 值不同，因此夹具比较 valid 行或 `output`，不比较全体 padding 项（`src/lm/mod.rs:73-84`）。
