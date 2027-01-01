"""Generate the research readout only after publication.py has checked both complete panels."""
from publication import *

TITLE={'history':'长题与历史基线','parity':'与同图 Transformer 非劣','superiority':'超过同图 Transformer','protection':'原能力保持','own_history':'延迟历史与选择消融','forecast':'选择和预测后悔','terminal':'单点选择反转','separation':'目标函数与邻域','shared_memory':'记忆与组合严格胜出'}
def section(d):
    n=len(SEEDS[d.batches[0]])
    h=d.batches
    header=[BNAME[i] for i in h]
    tf={g:d.success(g)for g in ('parity','superiority','protection')}
    cnt=lambda g:d.frac(g)
    legacy=[*SHORT[:8],'LongContrast@Free','LongContrast@ScopeHold','LongContrast@ScopeQuick']
    wins=[compact(m) for m in legacy if d.passes(('history','math','L',label('math',m)))]
    outcome='达到本实验的整体追平标准' if tf['parity'][0]==24 else '尚未达到整体追平标准'
    superiority='全部端点均有优胜证据'if tf['superiority'][0]==24 else'不能主张全面超过'
    hold='通过所有预设保持检验'if tf['protection'][0]==27 else'仍有保持条件未获确认'
    causal=[TNAME[t]for t in TASKS if d.meaningful(t)]
    cause=('、'.join(causal)+'通过独立收益条件')if causal else '三个课程都没有证实延迟历史的稳定独立收益'
    success='、'.join(wins) if wins else '没有一项对照在两批同时达到严格优胜'
    comparison=[]
    for t,k in QUESTS:
        line=[query(t,k)]
        for m in [MAIN,'LongContrast@Free',MIRROR[0],MIRROR[1],'Tf'+MAIN,'TfPrior'+MAIN,'TfLong@FlatDirect']:
            line.append(d.vals(t,k,m))
        comparison.append(line)
    decisions=[]
    for t in TASKS:
        items=[]
        for h0 in h:
            a=d.summary(h0,t,'b_actual')
            f=d.summary(h0,t,'terminal_gap','revision')
            items.append(f"{a['reversals']} / {a['decisions']} · {a['revisions']} · {f['chosen_better']}/{f['ties']}/{f['chosen_mistakes']}")
        decisions.append([TNAME[t],*items,'通过'if d.meaningful(t)else'未证实'])
    lines=[]
    for g in TITLE:
        items=d.all(g)
        lines.append([TITLE[g],*(sum(e['decision']=='pass'for e in (d.tests(k)[j]for k in items))for j in range(len(h))),cnt(g),d.frac(g,'F')if g!='terminal' else'—'])
    complete=md(['课程','两个上下文同时通过','其中只测留出输入时通过'],[
        [TNAME[t]]+[' / '.join(str(d.coverage(x,MAIN,t,domain=domain)['complete'])+' / '+str(n) for x in h).replace(' / '+str(n)+' / ',' / '+str(n)+' ｜ ')for domain in ('all','held')] for t in TASKS])
    eq=[(g,k)for g in ['parity','superiority']for k in d.all(g)]
    # Build a conservative list. The smallest simultaneous condition is a paired seed batch.
    gap=[k for k in d.all('parity')if not d.passes(k)]
    below=[k for k in gap if any(y['decision']=='below'for y in d.tests(k))]
    note='两批都通过了全部 24 项非劣检验。' if not gap else f'{len(gap)} 项非劣比较未在两批同时通过，其中 {len(below)} 项至少有一批检测到低于界限的证据。'
    vmd=lambda x:"，".join(x)
    links=' · '.join(f'[{BNAME[q]}全量表](analysis/{q}/comparisons.csv)' for q in h)
    d.send('REPORT.md',f"""# CRA 008　后续学习能否帮助选择结构

第三阶段内的配对实验 · CRAN-B-270101-001 · Apple M5 CPU · 每批 {n} 粒种子 · [研究结论](FINDINGS.md) · [预登记](../cfg/PREREGISTRATION.md) · [交互图表](explorer.html) · [复现](REPRODUCTION.md)

**泛化。** 在相同指令预算下，主 CRA 对六个同图 Transformer 的 24 项非劣比较中，有 **{cnt('parity')}** 在两批同时通过，严格优胜 **{cnt('superiority')}**。{outcome}，{superiority}。{note}

**选择。** 以第 8 步为短期观察，让每条路径都训练到第 376 步。{cause}。对照保留同样的图和目标函数，直接使用长试训结果的 Post 是识别个人历史作用的关键。[贡献分解](CONTRIBUTIONS.md)把日程、分离项、分支成本、长试训和个人历史的增量分别列出。

**保护。** 算术及记忆的预设非劣条件同时通过 **{cnt('protection')}**，{hold}。主 CRA 在延迟双问 R 为 {d.vals('math','R',f=pct)}，在读回操作数再完整计算的 CL 为 {d.vals('math','CL',f=pct)}。只答对最后数值但读错中间操作数的题在 CL 中计错。

## 先看整题泛化

下表均为百分数，每格依次是 **{d.head()}**。所有方法各自完整训练，使用相同题目和反馈流。固定图 Free 使用本轮目标，短判 Quick 只按早期成绩做决定，长试训 Post 直接按第 232 步做决定。表中的两个同图 Transformer 也使用主法的延迟选择。另四个强对照及完整区间在[逐项对照表](GENERALIZATION.md)。直接 Transformer 不使用共享图。

{md(['整题','CRA 延迟','固定图','短判','长试训','TF 同图','TF 写前键','TF 直接'],comparison)}

![各次训练后测试整题曲线](figures/learning.svg)

**既有方法。** 在 L 上相对 006 固定和短试训、007 选择方法及本轮同目标控制，预设 11 项比较中双批严格胜出 {cnt('history')}。{success}。逐批差值、区间和校正后 p 见[历史对比](GENERALIZATION.md#history)。等更新 F 的结论独立呈现。

## 真正改变了几次决定

每格按顺序列出「早期与后续 B 严格反向次数 / 全部决定数 · 因历史修正改判的次数 · 在这些改判中实际选择相对反转的终局胜/平/负」。精确到每次决定，统计检验以种子为单位。终局看双运算的 L 或各换课的新任务混合整题。反转某个决定时继续训练，之后的选择允许改变。

{md(['课程',*header,'历史独立收益'],decisions)}

[同卷比较](CROSSOVER.md)固定考题和评分，单独数两条分支先后反超的次数。[选择与反转](SELECTION.md)列出反向样本、同分、反馈误导、分支曲线和逐次复核。判定须同时满足 B 后悔量小于短判和长试训，且最终整题胜过短判、长试训和错配历史。比较收益时还需确认每个个体真正遇到了多少次反向事件。

## 抽题准确率之外

[全域计数](DOMAIN.md)覆盖固定宽度与符号条件下的所有合法输入。[定位首错](LOCAL.md)、[末段复习](TAIL.md)及[逐步回放](stability.html)解释具体个体。对首次换课的同票另见[投票记录](VOTES.md)。路由关掉后重新校准的结果见[组件诊断](COMPONENTS.md)。这些都是打开成绩后的解释性检查。

利用已封存预测，按当前上下文、输入对、模型状态和参照状态检查可达转移。只有每条需要的边都实际出现、且输出一致，才能计作通过。每项计同时通过两个上下文的个体数，分母是每批 {n}。这项补充分析不改变原验收条件。

{complete}

直接 Transformer 不满足有限状态检查的前提。适用范围限于已训练的编码、低位先行、按位对齐、固定精度和当前两种上下文。跨任务测试是在相同接口下改学另一条非加性规律，仍需 512 道新任务反馈。不能据此推断自然语言、任意公式、乘除或无反馈跨领域能力。

## 计算和证据

- CRA 活动神经参数 **2,407**，含 2,175 个共享核心参数和 232 个图参数。同图 Transformer 2,367，直接 Transformer 2,317。K 控制计算成本，参数规模接近，未强行补齐差额。训练另有备用分支、优化器、读出中心、结构历史和反馈材料。成本见[资源表](RESOURCES.md)。
- 每条 K 训练最多 480 亿条 CPU 退役指令，含比较和未被采用分支。F 对本轮各活动任务给 2,048 次更新。所有可比个体用 1,024 个完整序列结果和 512 个记忆反馈，支持集可再用。两种条件分别报告。
- 早换课在首轮开始接触另一上下文，晚换课在第三轮引入。双运算、早换课和晚换课分别从相同初值开始，每一个体在自身的一生里持续继承权重、图、优化器和经验。跨课程不合并种子。
- 图族、按上下文的两处二阶消息开关、类间分离训练目标、历史归并、观察维度和残差估计方法都有人工先验。认知图与神经计算共用前向和梯度，未接外挂求解器。模型选择了有限计算结构，未证明能自行发明新的评价算法。详见[架构](ARCHITECTURE.md)。

## 预登记检验总表

前两列列出 K 每批单独通过数，同时通过列按同一个假设在两批都通过计数。各族的比较彼此相关，不能用通过项数给模型打总分。

{md(['检验族',*header,'K 同时通过','F 同时通过'],lines)}

20 个配对种子各是一批独立单位。每个检验按整粒种子做 10,000 次配对 Bootstrap、双侧精确符号交换和分族 Holm 校正。非劣容差 2 个百分点，判定还要求区间下界越过相应界限。高分饱和时零宽区间只描述本批观测。校正后未确认非劣仍可能只是证据有限。

{links} · [能力保持](RETENTION.md) · [逐种子与异常](CASES.md) · [历史归因](INFLUENCE.md) · [算力与内存](RESOURCES.md) · [数据格式](FORMAT.md) · [独立复核](REPRODUCTION.md) · [重新计费](METER.md) · [工程入口](../README.md)
""")
def generalization(d):
    headers=[BNAME[h] for h in d.batches]
    def test_table(keys,b):
        return md(['终点','对照',*[t+' 差 [95% 区间] · p'for t in headers],'判断'],[
            [query(k[1],k[2]),compact(k[3]),*d.wins(k,b),' / '.join(d.wins(k,b,'direction'))] for k in keys])
    def bench(t,metrics,b):
        methods=[MAIN,*MIRROR,*PEERS,*CASUAL]
        if t=='math':methods+=SHORT
        return d.metrics(t,methods,metrics,b)
    p=['# 泛化、迁移与历史基线','[总报告](REPORT.md) · [交互曲线](explorer.html) · [范围与闭包](../review/GENERALIZATION.md)',
       f'所有百分数均依次显示 **{d.head()}**。主检验与复核不合并。表中的差为主 CRA 减去对照，单位为百分点。p 为分族 Holm 校正后双侧值。连续进借位 L 的每道题长 8、16、32 位，每一位的输入对均被留出，且中间各位必须依靠前一步传递的状态。X 随机抽取 6、12、24、48、64 位的留出输入对。两者都要求整道题所有输出正确。H3 含一个被留出的局部输入，Mixed 同时含留出与未留出的输入。']
    for b in ['K','F']:
        p+=['## '+('K　等计算' if b=='K' else 'F　等活动更新，算力另计'),
             '### 匿名加减法',bench('math',['L','X','H3','Mixed','R','CL'],b)]
        for t in ('switch','late'):
            p+=['### '+TNAME[t],bench(t,['new_Mixed','new_H3','new_LegalLong','old_L','old_H3','R'],b)]
        if b=='K':
            p+=['<a id="history"></a>']
        p+=['### 固定历史和试训策略的严格优胜检验',
            '006 的 E、Inherited 在触发搜索时分别为 21 个候选提供 48 次更新。007 比较八次，每路 88 次。008 主法比较四次，每路 376 次。006 的 Locked 采用旧目标，008 的 Free 沿用历史拓扑和新训练目标，省下的计算留给活动路径。这两个对照分别回答版本进步和当前选择增量。',
            test_table(d.all('history',b),b),'### 同图 Transformer 全部比较',
            '表中 TF 同图使用因果注意力，TF 写前使用时间上向前偏一位的键。每种都有延迟、固定图和长试训三种条件。最右两列分别应用独立检验族的非劣和严格优胜标准。相同差值在不同零假设下 p 不相同。低于界限表示在该比较自身界限下有相反方向证据。',
            md(['终点','对照',*[t+' 差 [区间]'for t in headers],'非劣 p','严格 p','非劣判断','严格判断'], [
              [query(k[1],k[2]),compact(k[3]),*[ci(r,2,True)for r in d.tests(k,b)],
               ' / '.join(pval(r['holm']) for r in d.tests(k,b)),
               ' / '.join(pval(r['holm']) for r in d.tests(('superiority',*k[1:]),b)),
               ' / '.join(d.wins(k,b,'direction')),' / '.join(d.wins(('superiority',*k[1:]),b,'direction'))]for k in d.all('parity',b)])]
    p+=['## 哪种长度首先暴露问题',
        'L 各长度包含各 48 题，X 各长度包含各 32 题。L_add、L_sub 分别为 72 题的整题得分。X_symbols、L_digits 按位置加权。后者仅用于查错。',
        d.metrics('math',[MAIN,*MIRROR,*PEERS,*CASUAL,'Locked-Trace','Adaptive007'],['L8','L16','L32','L_add','L_sub','L_digits']),
        d.metrics('math',[MAIN,*MIRROR,*PEERS,*CASUAL,'Locked-Trace','Adaptive007'],['X6','X12','X24','X48','X64','X_symbols']),
        '## 相同参数上限与不同训练目标','切换后的任务含非加性匿名有限状态机。其旧、新上下文各自有不同含义。人工开启、提前查看结果的参照不参与排名。以下为 K 下的描述性消融。',
        md(['训练方法','双运算 L','双运算 X','早换新','早换旧','晚换新','晚换旧','双问 R'],[
            [compact(m)]+[d.vals(t,k,m)for t,k in [*QUESTS[:2],('switch','new_Mixed'),('switch','old_L'),('late','new_Mixed'),('late','old_L'),('math','R')]]
            for m in [MAIN,'Long@ScopeDelayed','LongContrast@Free','Long@Free','LongContrast@ScopeHold','LongContrast@ScopePost','LongLocal@ScopeDelayed','LongContrast@Delayed','MidContrast@ScopeDelayed','LongContrast@BothOnFree','LongContrast@ScopeCoin','LongContrast@ScopeHindsight']]),
        '下面是涉及分离目标、编辑邻域、试训长度的登记对照。目标和表示偏置的作用不能挪作延迟经验的收益。',
        test_table(d.all('separation'), 'K'),'## 完整状态覆盖',
        '检查当前模型的离散前向在可达前缀上是否与参照对应。实测边缺失且未出现冲突的个体单独标为待定。全域看所有 100 种局部输入对，留出域只看 22 种。每项要求本个体的两个上下文都通过。终点全对指该课程的 L 或 new_Mixed。终点全对仍有可能在其他输入或旧任务上失败。']
    for t in TASKS:
        rows=[]
        for method in [MAIN,*MIRROR,*PEERS,'Long@ScopeDelayed','Long@Free']:
            for h in d.batches:
                a=d.coverage(h,method,t);b=d.coverage(h,method,t,domain='held')
                rows.append([compact(method),BNAME[h],a['n'],a['complete'],a['partial'],a['mismatch'],b['complete'],a['perfect'],a['perfect_mismatch']])
        p+=['### '+TNAME[t],md(['方法','批','个体','全域通过','待定','已见冲突','留出域通过','终点全对','全对仍有冲突'],rows)]
    p+=['全部通过时，若把种子视为独立同分布的个体，20 个样本中零次失败仍对应约 13.9% 的单侧 95% 失败率上界。上界计算为 1 − (0.05)^(1/20)。本项为补充风险说明，不能据此把零失败外推到任意环境。']
    d.send('GENERALIZATION.md','\n\n'.join(p))


def selection(d):
    headers=[BNAME[h] for h in d.batches]
    p=['# 谁在什么时候选对了结构',
       '[总报告](REPORT.md) · [比较协议](../cfg/PREREGISTRATION.md) · [分支复核方案](../review/PLAN.md) · [算法](ARCHITECTURE.md)',
       '四次选择都发生在同一个体连续训练期间。Quick 用第 8 步 A 的逐位差，平票时参考整题。Post 用第 232 步 A 的四项差。Delayed 在 Post 上加本个体过去真实 B 与预测偏差的修正。每个个体在作决定前分别有 0、1、2、3 条已结算经历。B 是未来训练反馈，模型在承诺之后才会得到。第 376 步的独立考试和所有终局反转都由训练外的观察者测量。',
       '## 一次决定的三种后果',
       'B 表示四项实际差的均值，包含新序列、记忆和两类旧题的保持。376 表示继续学习后在独立盲测上的整题差。终局表示真正继承、完成后续全部训练时的整题差。双运算用 L，换课用 new_Mixed。严格反向只计两端都有方向且相反的例子，分母里的早期同票和后果同票可能重叠。每格的「选对」只数严格占优，平局另列。']
    measures=[('b_actual','B'),('gap_376','376'),('terminal_gap','终局')]
    rows=[];revise=[];flips=[];changes=[];clocks=[];pairs=[];early=[]
    for t in TASKS:
        for h in d.batches:
            for key,title in measures:
                a=d.summary(h,t,key);f=d.summary(h,t,key,'reversal');c=d.summary(h,t,key,'revision')
                rows.append([TNAME[t],BNAME[h],title,a['decisions'],a['early_tie'],a['ties'],a['reversals'],a['quick_better'],a['post_better'],a['chosen_better'],
                         f['chosen_better']+'/'+f['decisions'] if int(f['decisions']) else '—'])
                revise.append([TNAME[t],BNAME[h],title,c['n'],c['decisions'],c['chosen_better'],c['ties'],c['chosen_mistakes'],d.summary(h,t,key,'B_conflict')['decisions']])
            info=d.addon(h,t,'contrasts')
            routes=d.addon(h,t,'routes')
            assert len(info)==len(SEEDS[h])*4
            changes.append([TNAME[t],BNAME[h],sum(int(v['accepted'])for v in routes),sum(int(v['accepted'])>0 for v in routes),sum(int(v['active_final'])>0 for v in routes),
                sum(int(v['visits'])for v in routes),sum(int(x['quick'])!=int(x['post'])for x in info),
                sum(x['chosen']!=x['post']for x in info),sum(int(x['chosen'])!=int(x['quick'])for x in info),
                sum(abs(float(x['forecast'])-float(x['late_score']))>1e-10 for x in info)])
            for k in ('L','X','R','CL')if t=='math'else('new_Mixed','old_L','R'):
                effect=[float(x['chosen_minus_flip_'+k])for x in info]
                a=d.pair[h,'K','terminal',t,k,'flip-each']
                assert abs(mean(effect)-float(a['difference']))<1e-10
                flips.append([TNAME[t],BNAME[h],k,sum(v>0 for v in effect),sum(v==0 for v in effect),sum(v<0 for v in effect),
                    change(min(effect)),change(max(effect)),ci(a,2,True),pval(a['holm'])])
            for j in range(4):
                here=[v for v in info if int(v['round'])==j]
                early.append([TNAME[t],BNAME[h],j+1,j,sum(x['chosen']!=x['post']for x in here),
                    pretty(mean(abs(float(x['forecast'])-float(x['late_score']))/4 for x in here),5),
                    *[percent(d.value(h,t,'regret_at_'+str(j+1),z),3) for z in [MAIN,*MIRROR[:2]]]])
            for x in d.addon(h,t,'averages'):
                if int(x['round'])!=-1 or x['metric']!=base(t):continue
                clocks.append([TNAME[t],BNAME[h],x['updates'],*[percent(x[k])for k in ('base','edit','quick','post','chosen')],change(x['selected_minus_rejected'])])
            for method in ('Post','Quick','Hold','DelayFrozen','DelayShuffled','DelayNegated'):
                match=[r for r in d.addon(h,t,'path_pairs')if r['control']==method]
                eq=[r for r in match if int(r['same_plan'])]
                assert len(match)==len(SEEDS[h])
                pairs.append([TNAME[t],BNAME[h],method,len(eq),sum(int(r['same_final'])for r in match),sum(int(r['tail_gap'])!=0 for r in eq),
                    sum(float(r['difference'])!=0 for r in eq),change(mean(float(r['difference'])if int(r['same_plan'])else 0 for r in match),3),
                    change(mean(float(r['difference'])if not int(r['same_plan'])else 0 for r in match),3)])
    p+= [md(['任务','批','后果','决定','早同','后同','严格反向','短判选对','长试选对','历史选对','反向中选对'],rows),
        '各课程不可合并成更多独立个体。表内样本描述没有额外显著性检验。[历史归因](INFLUENCE.md)另列同一对候选下替换部分个人经历的影响。严格比较按个体先平均四次，再做种子级推断。',
        '## 延迟经历真正改判时',
        '改判表示在同一对分支上，主方法给出的决定与直接采纳长试训不同。胜、平、负是相对另一个选择的结果。最后一列用全部决定，统计 B 的偏好与该后果方向严格冲突的次数。后两种后果只看对应整题，不能用它们直接指代多目标 B。',
        md(['课程','批','后果','涉及个体','改判','胜','平','负','全体与 B 反向'],revise),
        '## 结构与评价具体发生了什么变化',
        '接受次数指采纳改图。末图开启按部署时任一开关为开计数。启用轮次指每轮末的活动图。预测变化数按四维预测和与 Post 相差超过 10⁻¹⁰ 统计，只是数字变化的记录，未用于决定是否更新。',
        md(['课程','批','接受次数','曾接受人数','末图开启人数','启用轮次','短与长不同','主与长不同','主与短不同','预测变化'],changes),
        '### 从第一轮到第四轮',
        '修正幅度为两种预测之差绝对值除以四。后悔量表示若当时能知道 B，少损失多少个百分点。末三列来自三个独立完整训练轨迹，所面对的候选可能已经发生变化。各轮的任务难度也可能不同，因此下降趋势单独不能证明学会了评价。',
        md(['课程','批','轮次','已结算条数','改判','平均修正幅度','延迟后悔','短判后悔','长试后悔'],early),
        '## 两条路径都实际训练之后',
        '以下为事后统一盲测准确率，单位为百分数，每个个体先平均四轮。三种决策只按各自可用的 A 和历史决定。把这些决定回标到几个已存时点得到表中后四列。第 8 步的历史选中列只表明后来选中的路径当时表现如何。',
        md(['课程','批','步','原路径','改图','按短判','按长试','按历史','历史选中减未选'],clocks),
        '## 只反转一个决定',
        '从选图前的同一起点反转这一次选择，其余继续原生学习。四项反转各自单独训练到相同 K 上限，后面可能重新收敛。该效应包括后续判断和可用训练量的变化。表中胜负以单次反转为单位。差和 95% 区间为先在一个体内平均四次的百分点变化。',
        md(['课程','批','指标','胜','平','负','最差','最好','差 [区间]','校正 p'],flips),
        '## 相同选择下的计算量差异',
        '四次结构选择完全相同的个体先核对提案地址、训练尾段前的部署字节与最终图。若最后又训练了相同步数，还必须核对最终检查点。末两列将总体整题均差拆成两部分，分母均为全批种子数，求和等于总体均差。只有路由改变的那部分可能源自选择改变，仍包含计算成本差异。',
        md(['课程','批','对照','同选择','同终局字节','同路不同步','同路不同分','同路贡献','异路贡献'],pairs)]
    for budget in ('K','F'):
        p+=['## '+budget+'　同分支评估与独立政策对照','B_regret 和 B_mse 都是越低越好，差按对照减主法。后悔量和正确率的差以百分点显示，MSE 保留原单位。置信区间按种子配对，p 在各自的检验族内校正。完整运行的比较使用各自的长期轨迹。']
        data=[]
        for g in ['forecast','own_history','terminal']:
            for key in d.all(g,budget):
                items=d.tests(key,budget)
                if key[2]=='B_mse':
                    fmt=lambda x:f"{float(x['difference']):+.5f} [{float(x['lo']):+.5f}, {float(x['hi']):+.5f}]"
                else:fmt=lambda x:ci(x,3,True)
                data.append([TNAME[key[1]],key[2],compact(key[-1]),*[fmt(x)+' · '+pval(x['holm'])for x in items],' / '.join(map(decision,items))])
        p+=[md(['任务','终点','对照',*[v+' 差 [区间] · p'for v in headers],'判断'],data)]
    p+=['## 具体例子','按封存的种子顺序和轮次，分别列出各自最早的正作用、负作用、无作用案例。all 指所有决定，revision 只看主法与 Post 分歧。没有该类事件就没有对应行。0 保持，1 改图。早期、B、376 三列均为改图减原图。最后一列为实际决定减反转决定的终局整题差，单位百分点。',md(['批','任务','范围','种子','轮','短','长','历史','早期','B','376','终局收益'],sum((d.examples(t,'terminal_gap')for t in TASKS),[])),
        '全部分支的逐次对照，包括两套 Transformer 的同一选择器，在 '+ '、'.join(f'[{BNAME[h]}](../review/dissection/{h}/summary.csv)'for h in d.batches)+'。']
    d.send('SELECTION.md','\n\n'.join(p))
def retention(d):
    p=['# 切换后保住了哪些旧题','[总报告](REPORT.md) · [工作记忆测试定义](../cfg/PREREGISTRATION.md)',
       '分开报告两件事。相对历史程序或同目标新程序的保持按独立训练后做配对非劣检验。个体内的变化则是第一次看到新任务之前和最后检查点逐题对齐的结果。即使新答对的题恰好抵掉退步也会记作有遗忘。',
       '## 切换前、后逐题比对',
       '早换课用 warm，晚换课用第二轮结束。已对、后来丢失、新答对、最后答对都是占全部题的百分数。条件遗忘率为每个起初有正确题的个体算丢失比例后平均，附上有分母的个体数。旧任务和记忆各有 72 与 160 组。新任务引入后仍可复习旧支持集。']
    for b in ['K','F']:
        rows=[]
        for t in ['switch','late']:
            for method in [MAIN,*MIRROR,*PEERS]:
                for h in d.batches:
                    r=d.retain[h][b,label(t,method),'old_L']
                    for k in ['old_L','R']:
                        r=d.retain[h][b,label(t,method),k]
                        lost=[float(x['lost'])/float(x['solved'])for x in r if int(x['solved'])]
                        assert len(r)==len(SEEDS[h])
                        if b=='F'and method not in (MAIN,MIRROR[1],MIRROR[2],'Tf'+MAIN,'TfPrior'+MAIN):continue
                        rows.append([TNAME[t],BNAME[h],compact(method),k,
                            *[percent(mean(float(x[var])/float(x['n'])for x in r))for var in ('solved','lost','gained','end')],
                            sum(int(x['lost'])>0 for x in r),pct(mean(lost))if lost else'—',len(lost)])
        p+=['### '+b,md(['任务','批','方法','旧能力','已对','丢失','新增','终局','有丢失者','条件遗忘率','有分母者'],rows)]
    controls=[MAIN,*MIRROR,*PEERS,'TfLong@FlatDirect','Locked-Trace','Inherited-Trace','Adaptive007']
    p+=['## 双问记忆与读取后计算',
        'R 要求两个问句同时答对。XR 延迟到 40 和 58 个干扰位置。CL 要求每个操作数都从延迟 32 的读取中正确恢复，且计算的每一位都对。CL_answer 只看最终答案。CL_all_read 衡量所有操作数都读取正确的整题占比。',
        d.metrics('math',controls,['Near','R','R_one','R32','XR40','XR58','CL_all_read','CL_answer','CL']),
        '同图 Transformer 与 CRA 使用一致的后续任务接口。组合读出错误可能被运算抵消，只看最终答案会遗漏这部分错误。以下是 K 下同一个已训练模型的单次推理干预。每格依次为 '+d.head()+'，均为百分数。']
    items=[]
    for h in d.batches:
        for t in TASKS:
            for prefix,desc in [('','原前向'),('plain_','关闭二阶交互'),('reset_','每位清零'),('nolink_','断开两个端口'),('hidden_','屏蔽历史输入'),('short_','记忆窗 5'),('cut_','移除写前键')]:
                keys=['H3','L','X','R','CL']if t=='math'else ['old_H3','old_L','new_Mixed','R','new_H3']
                items.append([TNAME[t],BNAME[h],desc,*[percent(d.value(h,t,prefix+k))for k in keys]])
    p+=[md(['任务','批','干预','H3 或旧 H3','L 或旧 L','X 或新混合','R','CL 或新 H3'],items),
        '— 表示该次干预没有读取该评测块。关闭二阶交互只撤掉部署时的交互，不撤销训练时发生的权重更新。对未启用的路径，去除交互不应该改变前向结果。']
    for b in ['K','F']:
        for group in ('protection','shared_memory'):
            p+=['### '+b+'　'+TITLE[group],('非劣容差为 2 个百分点。'if group=='protection' else '按严格胜出检验。')+'差为百分点。',md(['终点','对照',*[BNAME[h]+' 差 [95% 区间] · 校正 p'for h in d.batches],'判断'],[
                [query(k[1],k[2]),compact(k[3]),*d.wins(k,b),' / '.join(d.wins(k,b,'direction'))]for k in d.all(group,b)])]
    d.send('RETENTION.md','\n\n'.join(p))


def cases(d):
    p=['# 逐个体记录与失败案例','[总报告](REPORT.md) · [归档格式](FORMAT.md) · [结构决定](SELECTION.md)',
    '所有种子按登记顺序。百分数是完整答对率。全域列是两个上下文全部可达转移的事后核对，✓ 表示两个上下文都通过，× 表示至少一处已见冲突，? 表示尚未覆盖。分支路径从 00 开始，左右位是随机上下文的二阶交互开关。每个数字串表示一次决定后继承的活动结构。']
    rows=[]
    for h in d.batches:
        ledger=load(ROOT/'review/coverage'/h/'local.csv')
        for t in TASKS:
            ls=[];counter=[]
            keys=['H3','L','X','R','CL'] if t=='math' else ['old_H3','old_L','new_H3','new_Mixed','R']
            for v in d.by[h]['K',primary(t)]:
                s=v['seed'];q=[r for r in ledger if r['seed']==s and r['method']==primary(t) and r['budget']=='K'and r['domain']=='all']
                assert len(q)==2
                badge='×' if any(a['status']=='mismatch'for a in q)else'?'if any(a['status']=='partial'for a in q)else'✓'
                route=next(w for w in d.addon(h,t,'routes')if w['seed']==s)
                path=f'../evidence/{h}/{s}'
                ls.append([f'[{s}]({path}/scores.csv)',*[percent(v[k])for k in keys],badge,route['path'],
                    f'[反转]({path}/inversions.csv) · [错题]({path}/errors.csv.gz)'])
                for r in q:
                    if r['status']!='complete':
                        j=r['first_failed_index']or'—'
                        counter.append([s,r['context'],r['status'],r['failed'],j,r['mismatches'],r['missing'],r['witness']or'—',
                            int(r['first_error'])+1 if r['first_error']else'—',
                            (r['output']+' / '+r['target'])if r['output']else '—'])
            p+=['## '+BNAME[h]+' · '+TNAME[t],md(['种子',*keys,'全域','结构路径','定位'],ls)]
            if counter:
                p+=['未通过的上下文。原题编号从 0 开始。证据按低位至高位显示，点号分开各个输入对，末位有需要时补齐到可表示范围。该证据来自封存输出的局部组合，不进入评分和模型训练。',md(['种子','上下文','结论','原卷错误数','原卷首错题号','冲突边','缺失边','输入对证据','首错位','预测 / 目标'],counter)]
            else:p+=['这批主方法的两个上下文均完成全域检查。']
        for s in SEEDS[h]:
            raw=ROOT/'evidence'/h/str(s)
            a=json.loads((raw/'verified.json').read_bytes())
            rows.append([BNAME[h],s,a['resources'],a['scores'],a['choices'],a['errors'],
                f'[逐轮]({os.path.relpath(raw,ROOT/"reports")}/choices.csv) · [所有末态](analysis/{h}/by_seed.csv) · [归档](../{RAW.relative_to(ROOT)}/{h}/{s}.zip)'])
    p+=['## 完整索引','错题行同时包括全部模型、干预和中间检查点。行数不是独立失败次数，也不能拿来比较模型。',md(['批','种子','完整拟合','推理组','已审计决定','错题行','存档'],rows)]
    d.send('CASES.md','\n\n'.join(p))
def resources(d):
    p=['# 等算力、等更新与资源审计','[总报告](REPORT.md) · [硬件和编译器](../cfg/hardware.txt) · [冻结口径](../cfg/PREREGISTRATION.md)',
       'M5 CPU 上以进程退役指令计费。K 含提案、分支完整训练、选择、优化和构建部署状态。每条联合训练路径的上限 48 G，1 G 为十亿条。006 序列式对照按数学、记忆各 24 G。单任务对照只有 24 G，单列不排名。F 是相同活动任务步数，实际指令不同。一个联合步同时更新两个任务。1,024+512 指交付的完整标签数，受控复习引起的再次暴露随方法而异。',
       '同一行的两个数是 '+d.head()+' 的种子均值。活跃、部署和历史为实际序列化或按原始结构计量的 KiB，RSS 按 macOS 进程最大驻留字节换算为 MiB。活动支路计一次参数。新方法按四份最大学习器快照、最大已见材料、待结算数据、最大单个部署、个人历史和四个输入字节流合计训练存储。副本不计入单个模型的神经参数，但占用训练存储。计量细节和所有分支的原始数值见逐种子 resources.csv、inference.csv 与 fit.json。']
    limits=[];totals=[]
    for h in d.batches:
        a=d.by[h]
        current=[r for (b,m),rows in a.items()if b=='K'and m not in ('Locked-Graph','Locked-Recall') for r in rows]
        works=[r for (b,m),rows in a.items()if m not in C['reference']for r in rows]
        f=[r for r in works if r['budget']=='F']
        allrows=sum(a.values(),[])
        assert all(float(r['math_labels'])==1024 and float(r['stream_labels'])==512 for r in current)
        assert all(float(x['math_steps'])==float(x['recall_steps'])==2048 for x in f)
        observed=[r for s in SEEDS[h] for r in load(ROOT/'evidence'/h/str(s)/'inference.csv')]
        assert len(observed)==len(SEEDS[h])*1491
        def add(k,items,field,lo,hi,factor=1):
            q=[float(r[field])for r in items]
            assert lo<=min(q)<=max(q)<=hi,(k,min(q),max(q),lo,hi)
            fmt=lambda z:pretty(z/factor,0 if factor==1 else 4)
            limits.append([BNAME[h],k,len(q),fmt(min(q)),fmt(max(q)),fmt(hi)])
        add('K 联合训练 G',current,'instructions',.98*C['limit'],C['limit'],1e9)
        add('各推理组 G',observed,'inst',0,C['inference'],1e9)
        add('新组活动神经参数',works,'peak_neural',0,2407)
        add('活动字节',allrows,'active_bytes',0,C['state'])
        add('部署字节',allrows,'deploy_bytes',0,C['deployment'])
        add('训练 RSS MiB',allrows,'rss',0,C['peak_rss'],2**20)
        add('推理 RSS MiB',observed,'rss',0,C['peak_rss'],2**20)
        peak=max(int(float(r['peak_neural']))for r in allrows)
        totals.append([BNAME[h],len(allrows),len(f),len(observed),peak,pretty(sum(float(r['instructions']) for r in allrows)/1e12,2),
            pretty(sum(float(r['inst']) for r in observed)/1e12,2),pretty(sum(float(r['seconds'])for r in allrows)/3600,2)])
    p+=[md(['批','指标','个数','最小','最大','上限'],limits),
        md(['批','所有拟合','本轮 F','推理组','含旧版峰值参数','训练 T','推理 T','训练分项累计时'],totals),
        'T 为万亿条指令。训练分项累计时是模型内部计时段相加的小时数，并行运行会重叠。它不等于用户等待时长。并行度、硬件调度、休眠和缓存会影响时间。外部诊断、封包写盘、反转对照和完整重放均单列在相应对照或审计开销内。macOS 计费字段不能给出可靠焦耳读数，能耗未报告。硬件指令不等价于 FLOPs、瓦时或 GPU 时间。']
    methods=[MAIN,*MIRROR,'Long@ScopeDelayed','MidContrast@ScopeDelayed',*PEERS,*CASUAL,'Locked-Trace','Inherited-Trace','E-Trace','Adaptive007','Speed007']
    for b in ('K','F'):
        def x(k,m,scale=1,rnd=0,t='math'):
            return d.vals(t,k,m,b,lambda r:pretty(r/scale,rnd)if r is not None else'—')
        p+=['## '+b+'　双运算与记忆共同训练',
             md(['方法','训练 G','活动更新','影子或搜索步','数学步','记忆步','尾部步','训练秒','末测 G'],[
                 [compact(m),x('instructions',m,1e9,2),x('active_updates',m),x('search_steps',m),x('math_steps',m),x('recall_steps',m),x('tail',m),x('seconds',m,1,2),x('infer_inst',m,1e9,2)]for m in methods]),
            '### 学习效率',
            '首次达到 90% 只在保存的六个时点判断。未到者按删失保留，条件均值只看已达到者。最后一次和前一次都有相同数量的反馈，区别在于尾部继续训练。前缀均值是五个训练前缀分数的等权平均，不能当作面积或显著性检验。L/G 为每十亿条训练指令带来的终点百分点。',
            md(['方法','五点均值','达到率','达到者平均反馈','尾部前 L','尾部后 L','L/G'],[
                [compact(m),d.vals('math','prefix_mean',m,b),d.vals('math','threshold90',m,b),
                 x('threshold90_feedback_if_hit',m),d.vals('math','pre_tail_score',m,b),d.vals('math','L',m,b),x('L_per_G',m,.01,3)]for m in methods if m not in SHORT])]
        if b=='K':
            p+=['### 存储与图规模',md(['方法','核心参数','图参数','读出中心标量','节点','边','活动 KiB','部署 KiB','RSS MiB'],[
              [compact(m),x('base',m),x('graph',m),x('centers',m),x('nodes',m),x('edges',m),x('active_bytes',m,1024,2),x('deploy_bytes',m,1024,2),x('rss',m,2**20,2)]for m in methods]),
              '图节点与边使用同一图接口的计数。直接模型未挂载该图，不代表其神经网络没有连接。以下进一步分解本轮训练开销。各项有复用或峰值时刻不同，不能直接相加。推理缓存按评测批次的峰值统计。',
              md(['方法','历史 B','最大中间 B','快照 KiB','样本 KiB','推理特征 KiB','缓存 KiB','实际访问结构种类'],[
              [compact(m),x('archive_bytes',m),x('pending_bytes',m),x('live_snap',m,1024,2),x('signals_bytes',m,1024,2),x('infer_features',m,1024,2),x('infer_cache',m,1024,2),x('unique_visits',m,1,2)]for m in methods if m not in SHORT])]
        p+=['### 两个换课环境',md(['课程','方法','训练 G','活动更新','影子步','末测 G','达到率','达到者平均反馈','尾部前','尾部后'],[
           [TNAME[t],compact(m),x('instructions',m,1e9,2,t),x('active_updates',m,1,0,t),x('search_steps',m,1,0,t),x('infer_inst',m,1e9,3,t),
            d.vals(t,'threshold90',m,b),x('threshold90_feedback_if_hit',m,1,0,t),d.vals(t,'pre_tail_score',m,b),d.vals(t,'new_Mixed',m,b)]for t in ('switch','late')for m in [MAIN,*MIRROR,*PEERS,*CASUAL]])]
    p+=['## 成本解释',
        '四次候选比较只保留一条活动路径。另一路共 1,504 次真实更新，比 007 的 704 步多 800 步。减少候选并没有降低分支计算量。和 Free 比较可以观察把这部分算力直接投入原路径的机会成本。与同图 Transformer 的比较还受每步指令开销不同的影响。请同时查看 K 与 F。推理指令是整套相应试卷的一次推理，换课没有双运算组合题，绝对值只作同课程对照。直接 Transformer 使用平坦的尾部学习率，并且没有离散图，学习率日程和结构的影响在这条直接基线上无法分开。同图两组沿用主法的尾部衰减。']
    d.send('RESOURCES.md','\n\n'.join(p))
def build(phase,dst):
    d=Paper(phase,dst)
    for f in (section,generalization,selection,retention,resources,cases):f(d)
    print(d.phase,d.n,'individuals per condition, generated six report sections')
if __name__=='__main__':build(sys.argv[1],sys.argv[2])

