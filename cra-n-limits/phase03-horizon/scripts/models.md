# CRA 008　全部配对个体的双任务部署

> 此页保留完整本地科研档案的目录与命令。Git 版本使用[公开复训与核验流程](../PUBLIC.md)，原始封包、历史检查点和预编译程序另行封存。

在 Apple Silicon Mac 上解压后进入本目录。这个包提供最终部署与显示编码，每个目录只有一个模型。可执行文件本身是独立 Rust 推理程序。它只读所选目录下的 model.ckpt 与 codec.json。输入由标准输入或指定的 JSONL 文件给出。无训练、答案核对、自动修复、联网和外部求解。

### 用同一个种子比较

~~~sh
shasum -a 256 --quiet -c SHA256SUMS
for arm in CRA Post Quick Free Tf TfPrior TfPriorFree Locked
do
  echo "$arm"
  echo '{"kind":"calculate","left":"1000","op":"-","right":"0001"}' | ./cra-horizon-demo "main/2666886717/K/math/$arm"
done
~~~

加减接受 1 至 64 位同宽数字串，允许前导零。题目需非负且结果在同一宽度内，程序不会检查或修正答案。display 是原模型的显示结果，glyph_and_state_low_first 为从低位开始的符号编号和内部状态。直接 Transformer 的第二字节为占位符。可以直接换题。

~~~sh
for arm in CRA Flip4
do
  echo "$arm"
  ./cra-horizon-demo "replica/600969726/K/math/$arm" <<'END'
{"kind":"calculate","left":"01","op":"+","right":"59"}
{"kind":"calculate","left":"3","op":"+","right":"6"}
{"kind":"remember","a":8,"b":3,"delay":32}
{"kind":"delayed","a":["0018","0007"],"b":["0025","0012"],"op":"+","ask":"AB","delay":32}
END
done
~~~

这里 Flip4 从同一前缀强制翻转第 4 次决定，随后按正常预算继续训练。两条路径各自有算对和算错的题。这个示例供复核具体失误，不作为整体排名。

### 索引

- main 与 replica 各 20 粒种子。每粒有 215 份联合部署。与原始记录的差额为 K、F 各两个单任务对照。没有按分数筛选，保留所有负对照、失败、强制和提前知道未来的条件。它们的科学用途不同，排名请按完整报告。
- index.csv（完整本地档案） 的 arm 和 path 对应原实验方法名和源封包中的相对位置，directory 是包内路径，sha256 是模型校验值。相同权重可能在不同条件下出现。
- K 训练开销上限为 480 亿条 CPU 退役指令。F 采用登记的更新次数，实际成本不同。math 学习两个算术上下文，switch 和 late 分别早、晚换到非加性机器。不同课程的权重不连续。
- CRA 为本轮延迟评价，Post 只看长试训，Quick 只看短期，Free 为本轮目标的固定图，Hold 保持原图但支付试训成本。Tf、TfPrior 分别是同图 Transformer 和写前键版本，Free、Post 后缀沿用相同策略。Direct 是不共享图的直接 Transformer，Locked 是 006 固定 Trace，Control 关闭分离项。Flip1 至 Flip4 只用于 K 的反事实检查，按人类习惯从 1 编号。带 Hindsight 的方法提前知道 B。带 OnFree 的三个接线对照用了指定结构。其他详细方法名、评价条件与先验见登记（完整本地档案）。
- 每个种子的 first.jsonl 与 alternate.jsonl 是从原卷抽出的首末两个序列和首末两组记忆提示。后者用于 switch、late，输入为匿名符号对。换课模型只接受 frames、read、remember。不同个体的编码不同，跨个体请使用它们各自的原始文件。两道示例不代表整体准确率。

~~~sh
./cra-horizon-demo main/2666886717/K/math/CRA main/2666886717/first.jsonl
./cra-horizon-demo main/2666886717/K/late/TfPrior main/2666886717/alternate.jsonl
~~~

完整工作区与 Rust 复训包包含源码和训练条件。这里没有训练状态、题库、标准答案或辅助转移表。[Apache 2.0](../LICENSE)
