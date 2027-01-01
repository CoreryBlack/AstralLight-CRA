# 数据、推理与复核文件

> 此页保留完整本地科研档案的目录与命令。Git 版本使用[公开复训与核验流程](../PUBLIC.md)，原始封包、历史检查点和预编译程序另行封存。

[工程入口](../README.md) · [研究报告](REPORT.md) · [登记方案](../cfg/PREREGISTRATION.md) · [命名与推理矩阵](../scripts/panel.py)

## 原始记录

每粒种子及其所有策略保存在独立 ZIP。根目录为 [正式封包摘要](../provenance/archives.sha256)，下分 dev、main、replica。每个包把逻辑路径放入 INDEX.json，值按 SHA-256 和原始字节数排列。相同字节按内容去重，实体在 b/摘要。ZIP 注释是索引的 SHA-256。完整封存清单另覆盖 ZIP 自身。提取工具只创建新目录，按路径校验每个文件。

~~~sh
source env.sh
python3 scripts/packet.py main first jobs/K-LongContrastScopeDelayed
python3 scripts/packet.py main first jobs/K-LongContrastScopeDelayed tmp/sample-fit
python3 scripts/packet.py main first readout/K-LongContrastScopeDelayed/final tmp/sample-outputs
(cd tmp/sample-outputs && shasum -a 256 -c EXTRACT.sha256)
~~~

first 是该批预先列出的首个种子，也可传入 [seeds.json](../cfg/seeds.json) 中的编号。第三个参数传入点号代表提取整个包。重跑时给新的目标路径。

| 逻辑位置 | 内容 |
|---|---|
| seed.json、exposure.json | 个体、初值、实际作业次序和训练接口的 4 个文件摘要 |
| data/first、machine | 无标签题面、训练材料、评分真值、私有显示表。后两者不作为训练输入 |
| data/course、alternate、later | 实际学习顺序。对齐输入的匿名符号、最终标签与记忆问句 |
| data/bound、extension | 记忆、组合、超出长度的盲测试题和真值 |
| training.sha256、predictions.sha256 | 分别对完整训练子树和预测子树建立索引摘要 |
| jobs/预算-方法/fit.json | 已执行计划、实际步数、账本、图结构、读出中心数和部署摘要 |
| jobs/预算-方法/final.ckpt | 独立前向计算所需的冻结模型。只有本文件和输入题面进入正式推理 |
| initial.state、final.state、final.life、history.json | 新方法的初末学习器、完整末态、已结算的轨迹。含训练状态，不能当作精简部署文件 |
| warm.ckpt、point0.ckpt 到 point3.ckpt | 初学、四个分支决定及巩固后的独立部署视图。最后还会用剩余算力训练 |
| r0 至 r3/before.state、life.bin | 决策前共同状态与本轮完整可恢复状态。目录内含当时的承诺、提示、反馈和损失 |
| quick0/1.state、post0/1.state、later0/1.state | 路径 0 是当前图，路径 1 是新图。第 8、232、376 步的训练状态。中短课程步数见各自计划 |
| a.json、b.json、commit.json、feedback.json | 两路预测、先前承诺与实际延迟后果。预测先写入，当前 B 只在选择后用于更新 |
| loss.json 与 r*/loss.json | 活动路径及各分支各段的原始损失，早期获胜或短时下降不作为终点分 |
| readout/预算-方法/读出点/ | 各组实际预测与 run.json，含检查点、前向输入输出摘要和成本。旧方法保留各自格式 |

## 推理输出格式

- graph 和 far 都按题面顺序写数据。每个位置两个 u8，分别为低位在前的结果符号和原始状态。直接 Transformer 第二字节是占位，不用于推断状态。每道题的输入以一个长度字节和一个上下文字节开头，随后是数对符号。
- events、distant 按提示顺序存每个查询的预测。连续两问共享先前经历，只改变最后的查询。两问必须都正确才算完成。
- compound 每道题先写每个位置的两个取回符号，再写每个位置的输出符号和状态。越出算术符号范围时输出 255 哨兵。CL 同时要求全部输入取回正确、全部结果正确。只看最后答案是 CL_answer。
- 部署样例的 codec.json 将人类书写的符号转成匿名编码。它只负责显示和题面转换，不包含局部转移表、训练例或候选答案。两套换课试验的另一个上下文采用人工规则，只接收匿名帧，避免误读为默认加减法。
- 模型只在固定输入宽度内输出，使用时需要保留前导零，问题应无越界和负结果。模型不会额外检查数学合法性，也不会用计算器修改回答。

## 从表格追到一次错误

每粒种子在 [evidence](../evidence) 下都有自己的目录。scores.csv 是每个预算、方法、读出点上的全部准确率，resources.csv 和 inference.csv 是实际费用，curves.csv.gz 已压缩分段损失，choices.csv 含观察、预测、历史系数和反馈，inversions.csv 是从同一前缀反转单次决定的独立终局，retention.csv 把旧题按题号对齐。structures.csv 的 hash 是检查点摘要，比较拓扑应使用 graph、left 和 right。independent.csv 记录另一套 Rust 评分器的复算数。

错误索引 errors.csv.gz 的 question 从 0 起。wrong_symbols、wrong_inputs 是错位掩码，最低位对应最先产生的位置。kind 由独立评分端定义。0 为匿名数学，1 为双问记忆，2 为读取后组合，3 为超范围长题，4 为额外延迟记忆，5 和 6 为换课前的数学与新机器。组合问题按原数学题号定位。换课的两个编号各自引用其来源试卷。符号输出和状态字节以完整 ZIP 为准。

分析表存于 [analysis](analysis)。by_seed.csv 每行是一个个体对一个方法和预算的结果，estimates.csv 按方法与指标给出统计量，paired.csv 是实际配对差，comparisons.csv 是登记检验和决策。trajectories.csv 为本轮模型每条训练路径的六个固定读出点。旧版逐时间点的原始记录见每粒种子的 scores.csv。warm、point0 至 point3、final 表示初学、四轮巩固后和预算用完时。未采集的项目保持空白。

[分支复核](../review/paired)、[事后局部比较](../review/dissection)、[覆盖验证](../review/coverage)、[历史归因](../review/history)和[统计复核](../review/statistics)都没有被训练程序读取。[同卷先后次序](../review/crossover/all/records.csv)记录每轮四个时点各自的整题正确数。[重新计费](METER.md)的完整训练和预测位于 review/remeter/批次/种子/课程.zip，其内部摘要格式与原 ZIP 相同。individual.csv 给出原步数、实测步数和配对得分变化。额外复核的时钟与存储开销在原预算之外。分支归档也可按 INDEX.json 中的字节摘要提取。

## 只拿模型，给它陌生题

[公开复训说明](../PUBLIC.md)和[命令说明](../scripts/models.md)面向想直接试题的读者。每个种子对应 215 份终局部署。219 个训练条件中，另四个为 K、F 各自的 Locked-Graph 和 Locked-Recall，只有单项能力，仍在原始 ZIP 内。目录里的 Flip 从 1 开始，原始方法 Flip 和 r 文件夹的轮次从 0 开始。压缩包里的 index.csv 对应原始方法全名和 SHA-256。[导出与复测](../scripts/deployments.py)逐份重新读取解压后的权重和编码表，用原生 Rust 命令行验证原始首尾各一个序列与两组记忆题，并核对涉及这两路终局的新增区分题。见[实际回执](../review/deployments.csv)。

在完整项目根目录可按下面的方式解压和使用。为了保持示例不变，执行时给一个新的临时目录。

~~~sh
source env.sh
(cd delivery && shasum -a 256 --quiet -c CRA-008-models.zip.sha256)
unzip -q delivery/CRA-008-models.zip -d tmp/fresh-demo
cd tmp/fresh-demo/CRA-008-models
shasum -a 256 --quiet -c SHA256SUMS
for arm in CRA Flip4
do
    echo "$arm"
    ./cra-horizon-demo "replica/600969726/K/math/$arm" <<'END'
{"kind":"calculate","left":"01","op":"+","right":"59"}
{"kind":"calculate","left":"3","op":"+","right":"6"}
END
done
~~~

这里没有载入原计算图外的参考程序。模型可以做错。正确答案留到推理后核对。其他课程使用上面说明的原始帧输入。内容只对该种子的符号编码有效。

## 补充实验及原始输出

| 目录 | 索引与用途 |
|---|---|
| [local](../review/local) | 每个种子 46 个快照，每个 400 个合法局部探针和 736 个复查题。端口按 target 对齐 |
| [timeline](../review/timeline) | 末段连续更新后的读出、转折、真实末态、九次盲卷。tick 0 为第四轮结算之后 |
| [parts](../review/parts) | 图、编码器、路由和类别中心单项替换。额外快照不用作部署 |
| [votes](../review/votes) | 沿原路径，按同一轮可用的不同观测投票。只替换当次判断 |
| [first](../review/first) | 逐道 L 与 X 的第一处错误，原始状态码与局部探针逐字节比对 |
| [domain](../review/domain) | 原试卷可达转移和固定部署全域计数。original 与 meter 的种子不能合并 |
| [direct](../review/direct) | 一至三位真实枚举前向。预测时未标注合法性，计分才排除不合法整题 |
| span（完整本地档案） | 各快照匿名输入响应、状态转移及实际扩展前缀。只允许从初态开始运行 |
| [ranges](../review/ranges) | 1–64 位精确整数。在 observed.csv 中仅取某粒种子的原顺序，再按每行从 1 到 64。对应种子 bin.gz 解压后每组 112 字节，先 56 字节完全正确题数，再 56 字节合法总数，均为无符号小端 |
| [sets](../review/sets) | 同一输入上两侧均正确的交集、仅甲答对、仅乙答对、两边都错。终局另按原题号比对 R、CL。原始个体 ZIP 中含最短见证的两路真实输入输出 |

对照题集的 detail.csv 每个比较有 4 行，两种上下文各自包含全部和留出输入。先按种子过滤，保持原有顺序。每个种子 ZIP 的 intersection.gz 对应每行的 64 个宽度，每个宽度以 56 字节小端整数存一个交集大小。甲乙各自的总正确数从 ranges 的 key、context、domain 定位。减去交集即各自的独有题数。directions.bin 仍按 detail 顺序，每个方向一个 65 字节单元，长度 0 表示没有单方独有的整题，其余按长度取紧随其后的有序对值，十位是左符号，个位是右符号。witness.csv 中 l、r、truth、a、b 都按执行顺序写，即算术低位在前。读取时请保留前导零。input 按十六进制给出原始题面。ZIP 内 costs.json 按实际读出的键关联去重问题及模型。它只用于核算额外观测费用。

## 在新目录校验补充记录

已封存记录不用再次训练就能复算。脚本仅接受新的输出目录，默认不改写材料。[重算脚本](../scripts/recount.sh)从补充读出和原始 ZIP 复算表格、逐宽整数并与原件比较，也会按题面校验最短见证的两个独立前向。全部 1–64 位结果都留在表和压缩文件中。交互图为便于浏览只展示 7 种长度，集合判断仍用全部长度。

~~~sh
source env.sh
bash scripts/recount.sh all tmp/extra-check
python3 scripts/supplement_audit.py all reports
python3 scripts/set_report.py verify all
bash scripts/reports.sh all tmp/regenerated
~~~

要从检查点独立重建某项观测，可按需使用下列命令。它们读取完整工程中的主档和依赖的其他已封存观测。运行时的指令与耗时会产生新记录，不应要求计费字段与初版相同。后面几项完整推理量很大。已保存的统计资料不会读取下列新目录。

~~~sh
source env.sh
for name in localview tail components
do
    python3 "scripts/$name.py" run all "tmp/extra-$name"
    python3 "scripts/$name.py" summary all "tmp/extra-$name" "tmp/extra-$name"
done
python3 scripts/first_error.py all tmp/extra-first
python3 scripts/vote.py run all tmp/extra-votes
python3 scripts/universe.py original all tmp/extra-domain
python3 scripts/universe.py meter all tmp/extra-domain
JOBS=2 python3 scripts/direct.py run all tmp/extra-direct
python3 scripts/direct.py summary all tmp/extra-direct tmp/extra-direct
JOBS=2 python3 scripts/rangeview.py all tmp/extra-span
python3 scripts/scope.py all tmp/extra-ranges tmp/extra-span
python3 scripts/sets.py all tmp/extra-sets
~~~

精简训练包可在独立目录内对原步数和新实测预算分别复训。相同步数用于检查确定性，新的计费停止点可能导致尾部步数变化。包内包含独立 Rust 评分器，使用方式见[公开复训说明](../PUBLIC.md)。完整工程中重跑硬件计费的补充检查可执行下列命令。新结果不得替换原始对照。

~~~sh
source env.sh
(cd delivery && shasum -a 256 --quiet -c CRA-008-rust.zip.sha256)
unzip -q delivery/CRA-008-rust.zip -d tmp/second-rust
(cd tmp/second-rust/CRA-008-rust && shasum -a 256 --quiet -c SHA256SUMS)
JOBS=2 python3 scripts/remeter.py run all tmp/second-rust/CRA-008-rust tmp/second-cost
python3 scripts/remeter.py verify all tmp/second-cost tmp/second-cost
~~~

