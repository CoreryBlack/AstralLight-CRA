"""Descriptive read-only appendices. Never used for selection/training or formal tests."""
from publication import *
from first_error import MODELS
from statistics import median
REVIEW=ROOT/'review'
def rows(sub,h,name):
    p=REVIEW/sub/h/name
    if str(p).endswith('.gz'):
        with gzip.open(p,'rt')as f:return list(csv.DictReader(f))
    return load(p)
def add(sequence,key):
    return sum(int(q[key]) for q in sequence)
def level(sequence,key):
    return mean(float(q[key])for q in sequence)
def picked(seq,**kw):
    return [r for r in seq if all(r[k]==str(v)for k,v in kw.items())]
def writepage(dest,key,body):
    textfile(dest/(key+'.md'),'\n\n'.join(body))
def eq(items):
    assert len(items)==1
    return items[0]
def bymethod(key,m):
    return label('math',m)==key
def pack(x):
    return ' / '.join(str(v)for v in x)
def sections(phase):
    return [('K',groups(phase)),('F',groups(phase))]
def local(phase,dest):
    H=groups(phase);M=primary('math')
    p=['# 长题为什么会在同一位置先出错',
       '[研究结论](FINDINGS.md) · [逐步回放](stability.html) · [短题方案](../review/LOCAL.md) · [长题方案](../review/FIRST.md) · [原始读数](../review/local) · [逐个体首错](../review/first)',
       '看过主结果后追加的诊断。原数学模型只收题面，400 道探针把每个有序对各放在四种合法短题里。两种直接放入最低位，两种靠更低一位自然触发进位或借位。每个检查点都重新跑了原 736 题，预测与封存输出逐字节一致。补充题不送回训练，不修正正式成绩。']
    first={h:rows('first',h,'by_seed.csv')for h in H}
    table0={h:rows('local',h,'all.csv')for h in H}
    wrong={h:rows('local',h,'errors.csv')for h in H}
    costs=[r for h in H for r in rows('local',h,'cost.csv')]
    links=Counter()
    for h in H:
        records=rows('first',h,'first.csv.gz')
        index={(x['seed'],x['index']):x for x in picked(wrong[h],method=M,budget='K',point='final')}
        for q in picked(records,method=M,budget='K'):
            k=(h,q['seed'],q['probe'],q['test'])
            links[k]+=1
            r=index[q['seed'],q['probe']]
            assert int(q['match']) and q['observed']==r['shown'] and q['target']==r['reference']
    agg=[r for h in H for r in picked(first[h],budget='K',method=M)]
    assert sum(links.values())==add(agg,'wrong')
    p+=[f"在 K 下，主 CRA 有 {add(agg,'wrong'):,} 道 L 或 X 长题出错，合计 {add(agg,'count'):,} 道。逐题从最低位定位第一次错误，{add(agg,'edge09'):,} 道把 0 和 9 混淆。{add(agg,'match'):,} 道在短题里找到了相同的运算上下文、同样的输入对和同样的内部前态，读出的符号和后态也相同。共涉及 {len({x[1] for x in links})} 个不同的学习个体、{len({x[:3] for x in links})} 个「个体、局部输入」组合。这种集中现象在等更新预算下会改变。"]
    if phase=='all':
        h='replica';s=SEEDS[h][0];file=REVIEW/'local'/h/f'{s}.zip'
        z,_,get=read_track(file)
        data=[]
        with z:
            trace=json.loads(get('K-'+M+'/final/ports.json'))['traces']
            alpha=json.loads(get('codec.json'))['glyph']
            for n,name in [(63,'06＋03'),(36,'03＋06')]:
                steps=trace[n]['steps']
                display=''.join(str(alpha.index(x['response'][0]))for x in steps[::-1])
                for i,step in enumerate(steps):
                    target={x['target']:x for x in step['ports']}
                    u=target[0]['scores'];v=target[1]['scores']
                    y,c=step['response']
                    assert [target[j]['chosen'] for j in (0,1)]==[y,c]
                    data.append([name if not i else '',('个位','十位')[i],','.join(map(str,step['input'])),
                          pretty(u[alpha[0]],4),pretty(u[alpha[9]],4),alpha.index(y),pretty(v[0],4),pretty(v[1],4),c,display if i else ''])
        p+=['## 把两个加数对调',
            f"独立复核登记顺序的首位个体 {s} 计算 06＋03 时，个位选择 0，送出状态 1，十位因而读成 1，得到 10。交换两输入后，它在个位输出 9，状态 0，答案是 09。两种次序都在训练中留出。这个例子把差异定位到第一个位置。",
            '原输入按上下文、左符号、右符号、内部前态排列，数字为匿名编号。写出栏按该个体的显示表解码。单列 0 和 9 的符号分值是为了查第一处差异，符号端实际上在十类中选择。状态列保留原始编号。分值可为负数，不能作为概率。',
            md(['题面','位置','原输入','符号 0','符号 9','写出','状态 0','状态 1','传递','答案'],data),
            f'[原生端口记录](../review/local/{h}/{s}.zip)内的 K-{M}/final/ports.json 保留所有十类读数。按 target 区分两个端口，不能按存储顺序猜测。']
    p+=['## 主 CRA 的全部局部错题',
        '只列 K 最终部署。数字对留出指受检的局部输入，辅助位可以来自其他组合。L 与 X 两列记录正式长题首错对应的题数，不把首错后的传播重复计算。短题错了、正式长题未受影响的输入同样保留。']
    ls=[]
    for h in H:
        for r in picked(wrong[h],method=M,point='final',budget='K'):
            ls.append([BNAME[h],r['seed'],r['index'],r['left']+r['op']+r['right'],r['truth'],r['prediction'],
                '是' if int(r['held'])else'否',r['first_error_low_first'],*[links[h,r['seed'],r['index'],k] for k in ('L','X')]])
    p.append(md(['批次','种子','编号','短题','真值','预测','留出','首错位从 0 计','L','X'],ls))
    p+=['## 比较相同的局部位置和正式长题',
        '400 题按人独立计算。对调两项的检查只看加法，每人有 90 对不同加数的无序配对，含进位和不含进位各 45 对。异答表示两个顺序答案不同。相同错误也可能在两个方向同时出现。长题的首错同状态要求与对应的短题逐字节匹配，状态碰巧不同的情形不算命中。']
    for b,H0 in sections(phase):
        ls=[]
        for m in MODELS:
            name=label('math',m)
            for h in H0:
                v=picked(table0[h],method=name,budget=b,point='final')
                a=picked(first[h],method=name,budget=b)
                assert len(v)==4*len(SEEDS[h]) and len(a)==2*len(SEEDS[h])
                errors=400*len(SEEDS[h])-add(v,'all_wide')
                assert errors==len(picked(wrong[h],method=name,budget=b,point='final'))
                ls.append([compact(m),BNAME[h],errors,88*len(SEEDS[h])-add(v,'held'),add(picked(v,op='+'),'asymmetric'),
                    *[add(picked(a,test=k),'wrong')for k in ('L','X')],add(a,'match'),add(a,'edge09'),add(a,'hit0')])
        p+=[f'### {b}　各列均为次数',md(['方法','批次','短题错','留出错','异答对','L 错','X 错','首错同状态','首错 0↔9','最低位错'],ls)]
    p+=['## 怎样解释这一失误',
        '当前图把 0 和 9 读成不同符号，错误同时可能改变送到下一个位置的状态。即便每次只剩一处局部输入不稳定，它在长题中也有很多出现机会。长题之间共用同一个体和局部输入，这些错误不能充当相互独立的统计证据。仅凭读数还不能确认是哪一次更新或哪一个权重引起偏移。重新计费后能否保持这一观察，见[全域核对](DOMAIN.md)。',
        f"本次附加检查读取 {add(costs,'models'):,} 个部署点，共 {add(costs,'probes'):,} 条短题，连同原题通过 assess 额外计量 {add(costs,'assessed'):,} 条指令。端口观察器与外部判分另计。不同检查点可能包含相同字节。"]
    writepage(dest,'LOCAL',p)

def tail(phase,dest):
    H=groups(phase)
    proof=[r for h in H for r in rows('timeline',h,'proof.csv')]
    stream={h:rows('timeline',h,'trace.csv')for h in H}
    status={h:rows('domain/original',h,'streaks.csv')for h in H}
    local0={h:rows('timeline',h,'stability.csv')for h in H}
    aggregate=[r for h in H for r in status[h]]
    n=len(aggregate)
    ever=lambda g:sum(int(r['yes'])>0for r in g)
    miss=lambda g:sum(int(r['drop'])>0for r in g)
    assert add(proof,'ticks')==add(aggregate,'n')
    p=['# 学会之后能否保持',
       '[研究结论](FINDINGS.md) · [逐步回放](stability.html) · [诊断设计](../review/TAIL.md) · [逐步预测](../review/timeline) · [全域依据](DOMAIN.md)',
       f"在等计算的双运算课，{n} 个个体中，{add(aggregate,'initial')} 个在末段开始时通过全域检查，{ever(aggregate)} 个在这段期间至少通过一次，{miss(aggregate)} 个曾从通过变为不通过。到预算用尽，{add(aggregate,'final')} 个通过。其余 {n-add(aggregate,'final')} 个中有 {ever(aggregate)-add(aggregate,'final')} 个曾经通过，还有 {n-ever(aggregate)} 个在这段时间里一次也没有通过。这里的结论只涉及最后一次选图之后的训练，不能断言更早时从未掌握。",
       f"原生 Rust 从第四轮结算状态另行复算了 {len(proof)*3} 段联合训练，共 {add(proof,'total'):,} 次更新。使用相同权重、优化器、时钟和已有反馈，结构不再变化，起点、损失和终点与原记录一致。每段训练保存九个测试点，共 {add(proof,'groups'):,} 组考试。数学课程另存全部 {add(proof,'ticks'):,} 个逐步状态的 400 题观测，共 {400*add(proof,'ticks'):,} 条真实短题输出。计数包括更新前的起点。所有额外读数只作事后诊断，未用来挑选模型或决定停训时刻。",
       '## 全域正确性的变化',
       '在离散前向中按相同编码、初态和可达输入核对两种运算。全域通过要求 1–64 位、低位在前、按位对齐、定宽无溢出的两种运算全部正确。未覆盖状态单列。连续列表示直至预算结束，至少最后若干个状态一直通过的个体数。窗口长度只帮助解释波动，不是新的验收线。']
    data=[]
    for h,q in status.items():
        data.append([BNAME[h],len(q),add(q,'initial'),ever(q),miss(q),add(q,'final'),
                     *[sum(int(x['last_run'])>=k for x in q) for k in (8,32,128,512)],add(q,'not_covered')])
    p+=[md(['批次','个体','开始时','曾通过','曾失去','结束时','连续 8','连续 32','连续 128','连续 512','未覆盖状态数'],data),
        '下表列出最终未通过的个体，步数 0 代表第四轮刚结算。最后失去指首次从对变错的各次转折中最晚的一次。曾经只在极少数状态通过的个体与大多数时间通过的个体都保留。',
        md(['批次','种子','预算终点步','通过状态数','总状态数','首次通过','失去次数','最后失去'],
           [[BNAME[h],r['seed'],int(r['n'])-1,r['yes'],r['n'],r['first']if r['first']!='-1'else '—',r['drop'],r['last_lost']if r['last_lost']!='-1'else '—']for h in H for r in status[h]if r['final']=='0'])]
    p+=['## 400 道局部题怎样变化',
        '以个体和局部题组成一条轨迹。首尾都对仍可在中间答错。丢失和恢复按实际相邻更新累计，一条轨迹可能反复贡献。这些观测彼此相关。',
        md(['批次','题轨迹','对→对','错→对','对→错','错→错','对→错过→对','丢失次数','恢复次数'],
           [[BNAME[h],len(g),*[len(picked(g,initial=a,final=b))for a,b in [(1,1),(0,1),(1,0),(0,0)]],miss(picked(g,initial=1,final=1)),add(g,'drop'),add(g,'fix')] for h,g in local0.items()])]
    if phase=='all':
        examples=[]
        for h,s in [('main','1735072150'),('replica','1777384567')]:
            for r in picked(local0[h],seed=s):
                if r['index']in ['36','63']:
                    examples.append([BNAME[h],s,r['left']+'＋'+r['right'],r['steps'],r['steps_right'],r['drop'],r['fix'],r['first_lost'],r['last_flip'],'对'if int(r['final'])else'错'])
        p+=['### 交换两个加数',
            md(['批次','种子','题目','更新数','正确状态数','丢失','恢复','首次丢失','末次改变','终点'],examples),
            '主检验的 1735072150 在最后一步又把 06＋03 答错了。它在连续进借位 L 上全对，在额外长题 X 上错了 45 道，这 45 道第一次写错的位置都对应这个局部输入。另一个例子 1777384567 的两种次序经历了不同变化，[逐步回放](stability.html)保留了两端口的真实分值和输出。']
    p+=['## 四轮选择已经结束，此后还有多大收益',
        '本表按种子配对。首末两次用同样的整题测试，观察获得新能力与失分的人数。均值为百分数，变化为百分点。此阶段对历史材料继续训练，未再次比较候选，不能把这段进步计给选择器。']
    vals=[]
    for h in H:
        for t in TASKS:
            chart=picked(stream[h],task=t)
            a=picked(chart,frame=0);b=picked(chart,frame=8)
            assert [r['seed']for r in a]==[r['seed']for r in b]
            for k in (['L','X','R','CL']if t=='math'else['new_Mixed','old_L','R']):
                u=level(a,k);v=level(b,k)
                d=[float(y[k])-float(x[k])for x,y in zip(a,b)]
                vals.append([BNAME[h],TNAME[t],k,percent(u),percent(v),change(v-u),sum(x>0for x in d),d.count(0),sum(x<0for x in d)])
    p+=[md(['批次','课程','整题','末段开始','末段结束','变化','提高','相同','降低'],vals),
        '## 同一末段的九次观察',
        '每个个体按自己的末段更新总数 N，取下整的 jN/8 作为第 j 个观察点。均值按个体等权。首行损失取之后的前 32 次更新，其他行取截至该位置的末 32 次更新。损失来自学习反馈，考试准确率来自训练结束后的独立读出。']
    for t in TASKS:
        vals=[]
        metrics=['L','X','R','CL']if t=='math'else['new_Mixed','old_L','R']
        for h in H:
            for j in range(9):
                group=picked(stream[h],task=t,frame=j)
                assert len(group)==len(SEEDS[h])
                vals.append([BNAME[h],str(j)+'/8',pretty(level(group,'tick'),1),pretty(level(group,'loss_math'),5),
                             pretty(level(group,'loss_memory'),5),*[percent(level(group,k))for k in metrics]])
        p+=['### '+TNAME[t],md(['批次','进度','平均步','序列损失','记忆损失',*metrics],vals)]
    p+=['逐步全域检查和九次整卷考试有不同分辨率。不能在两个真实考试点之间插值声称知道每一次变化的长题得分。图和编码器的相容性另见[组件交换](COMPONENTS.md)。']
    writepage(dest,'TAIL',p)

def components(phase,dest):
    H=groups(phase)
    index={h:rows('parts',h,'summary.csv')for h in H}
    proof=[r for h in H for r in rows('parts',h,'proof.csv')]
    models={'CRA':'CRA','Tf':'TF 同图','TfPrior':'TF 写前键'}
    p=['# 关闭交互之后，重新校准能否恢复',
       '[研究结论](FINDINGS.md) · [干预定义](../review/COMPONENTS.md) · [只读构造器](../review/components/src/main.rs) · [逐次结果](../review/parts) · [训练对照](CONTRIBUTIONS.md)',
       f"把类别中心与其他组件分开检查。冻结 K 下三种采用相同延迟选择器的模型，原生构造 {add(proof,'probes'):,} 个部署快照，按原始盲测入口预测。分支两端、训练末态与原件核对，原 plain 干预直接用当时的封存输出。{add(proof,'checks'):,} 项评分交叉核对通过。以下是事后敏感性分析，实验者没有把测试信息交给学习器，也没有将混合权重作为新的参赛模型。",
       '## 只关掉交互和重新校准的区别',
       '训练完毕后，保留原权重，先关掉两处二阶消息交互并沿用原中心，再在相同训练前缀上重新拟合读出中心。关闭与校准均不作梯度更新。每个百分数都是全批均值，包含原结构已经关掉相应路线的个体。校准后差为完整版减去重新校准，单位百分点。']
    ls=[]
    for t,k in [*QUESTS,('switch','old_L'),('late','old_L')]:
        for m in models:
            for h in H:
                r=eq(picked(index[h],section='plain',kind=m,task=t,metric=k))
                assert abs(float(r['full'])-float(r['recalibrated'])-float(r['remaining']))<1.e-12
                ls.append([query(t,k),models[m],BNAME[h],*[percent(r[q])for q in ('full','cut','recalibrated')],change(r['remaining'])])
    p.append(md(['课程及终点','核心','批次','原完整 %','关交互 %','再校准 %','校准后差'],ls))
    if phase=='all':
        p+=['两种新任务安排下，关闭后即使重新匹配读出中心，三种模型的新课成绩都在 0.11% 以下。中心错位不足以单独解释能力消失。三种核心都能利用这条路径，单靠这一干预不能把能力归给 CRA，也不能证明从头训练一定需要它。固定图重训和同目标不同策略的结果见[贡献分解](CONTRIBUTIONS.md)。']
    p+=['## 末段复习中谁发生了变化',
        '同一个体在第四轮刚结算与全部预算耗尽时，已有反馈和选定路由不变，分别记下共享编码器 E 与图上参数 G。用四种组合重建读出中心。只换 E、只换 G 都表示用末态组件配合另一个起点组件。两者都换得到最终模型。相同数据上的性能下降表示组件需要相互适配。不能把混用两个时刻的效果当成冻结其中之一重新训练的结果。',
        '两项分配按先更新 E 再更新 G，以及先更新 G 再更新 E 两种次序的边际变化取均值。分配之和等于末态减起点，单位百分点。']
    ls=[]
    for t,k in [*QUESTS,('switch','old_L'),('late','old_L')]:
        for m in models:
            for h in H:
                r=eq(picked(index[h],section='suffix',kind=m,task=t,metric=k))
                assert abs(float(r['share_E'])+float(r['share_G'])-float(r['delta']))<1.e-12
                ls.append([query(t,k),models[m],BNAME[h],*[percent(r[q])for q in ('start','encoder','graph','end')],
                          *[change(r[q])for q in ('share_E','share_G')]])
    p+=[md(['课程及终点','核心','批次','起点 %','只换 E %','只换 G %','末态 %','E 分配','G 分配'],ls)]
    if phase=='all':
        p+=['以 CRA 主检验的连续进借位为例，起点 89.58%，末态 100%。只换编码器降至 38.51%，只换图权重降至 34.90%。把一份曾经成功的计算图参数接到另一个时间点的编码器上，可能立即失去原来具备的能力。两个坐标系同时变化，分配值本身没有唯一解释。']
    p+=['## 同一轮的两条候选路径',
        '两条路径都已经训练 376 次，都尚未接触 B 的答案。固定个体和决策前缀，分别交换编码器 E、图参数 G、消息路由 I。八组读出都在该轮已揭示的相同前缀上校准。前三项差值按六种替换次序平均分配，方向为改动分支减原分支。候选有时打开交互，有时关闭，原分支可能早已学过类似结构。',
        '后两列把 I 统一到打开减关闭的方向，分别使用两套共同训练出的权重。双运算纳入所有轮次，换课只看确实修改新上下文的轮次。每轮权重按个体等分。详细表保留较早只见旧任务的轮次。']
    ls=[]
    for t,k in QUESTS:
        for m in models:
            for h in H:
                r=eq(picked(index[h],section='siblings',kind=m,task=t,metric=k,course='math'if t=='math'else'new'))
                assert abs(sum(float(r['share_'+j])for j in 'EGI')-float(r['delta']))<1.e-12
                ls.append([query(t,k),models[m],BNAME[h],r['per_person'],percent(r['original']),percent(r['edited']),
                           *[change(r[q])for q in ('share_E','share_G','share_I','route_old_weights','route_edited_weights')]])
    p+=[md(['课程及终点','核心','批次','每人次数','原 %','改 %','E 分配','G 分配','I 分配','原权重开关差','改权重开关差'],ls),
        '这些对照测量的是给定权重、给定证据下的敏感性。选图后的独立贡献仍由对照训练、后继反馈和单点反转判断。没有用组件间的事后组合代替真实的学习过程。']
    writepage(dest,'COMPONENTS',p)

def domain(phase,dest):
    H=groups(phase)
    pre={k:{h:rows('domain/'+k,h,'profiles.csv') for h in H} for k in ['original','meter']}
    cells={k:{h:blocks(pre[k][h],['budget','method','domain'])for h in H}for k in pre}
    cores={k:{h:rows('domain/'+k,h,'by_seed.csv')for h in H}for k in pre}
    def score(k,h,b,m,dom):
        v=cells[k][h][b,label('math',m),dom]
        split=blocks(v,['width'])
        assert len(v)==64*len(SEEDS[h])and len(split)==64
        def f(n):
            a=split[str(n),];low=level(a,'lo');hi=level(a,'hi')
            if add(a,'unknown')==0:
                assert low==hi
                return percent(low)
            return f"{percent(low,4)}–{percent(hi,4)}"
        return [sum(add(a,'perfect')==64 for a in blocks(v,['seed']).values()),f(8),f(32),f(64)]
    primary_name=primary('math')
    p=['# 给定编码和读出接口，哪些长度可以完全算对',
       '[研究结论](FINDINGS.md) · [全域计数方法](../review/UNIVERSE.md) · [直接逐题核对](../review/DIRECT.md) · [训练内变化](TAIL.md) · [额外状态](RANGE.md) · [逐宽整数](../review/domain) · [逐题输出](../review/direct)',
       '这是事后对固定模型的数学检查。给定编码、低位先行、位对齐、初态 0，答案必须在指定宽度内完整写出，允许前导零。计算范围是 1 到 64 位的无溢出加法与非负减法。全部指每位从 100 个有序对中取。留出指只取该个体训练中从未出现的 22 对。给定运算和宽度后，对合法输入等概率计分。先分别算加减得分，再等权平均，个体等权。全部正确的人数要求两种运算的每种长度都全对。这里没有检验口语、符号变化、乘除或任意数学表达式。',
       '每一步对齐参照状态和模型发出的实际状态码，从两个初态 0 起传播仍然整题正确的前缀个数，读出错误立即剔除。最后参照态为 0 才有合法的定宽答案。模型最终状态不参与整题判分。所有输入的每种运算分母应为 10ⁿ(10ⁿ+1)/2。用 Rust 整数计数器和 Python 无界整数交叉验证。长度 1 到 64 由计数得到，另有部分长度逐题真实运行。',
       '第一套计数只用原始 736 道的转移。部署时没有调用这种计数或转移表。缺边后把未决前缀单列，给出上下界，不猜答案。原数学终局实际记录使用状态码 0、1，第一套计数只在这些已见边上归纳。换课和中途模型可能输出更多状态，见[逐前缀核查](RANGE.md)。']
    for b,H0 in sections(phase):
        ls=[]
        for m in MODELS:
            for h in H0:
                ls.append([compact(m),BNAME[h],*score('original',h,b,m,'all'),*score('original',h,b,m,'held')])
        p+=['## '+b+'　原始部署',
            md(['方法','批次','全部全对人数','8 位 %','32 位 %','64 位 %','留出全对人数','留出 8 位 %','留出 32 位 %','留出 64 位 %'],ls)]
    a=0;u=0;missing=[]
    for h in H:
        record=rows('domain/original',h,'integers.csv.gz')
        a+=len(record);g=[r for r in record if int(r['unresolved'])]
        u+=len(g)
        for (s,m,b),v in blocks(g,['seed','method','budget']).items():
            missing.append(f'{BNAME[h]} {s} 的 {b} {compact(m)} 有 {len(v)} 组')
    miss='。'+'，'.join(missing)+'。'if missing else '。'
    p+=[f'共复核 {a:,} 组「个体、方法、预算、范围、运算、长度」的整数计数，{u:,} 组保留上下界'+miss+'展示四位小数时两端可能相同。缺边模型的完整响应见[后续核查](RANGE.md)，第一套计数仍原样保留。']
    actual=[q for h in H for q in rows('direct',h,'by_seed.csv')]
    proof=[q for h in H for q in rows('direct',h,'proof.csv')]
    g=picked(actual,domain='all')
    un=sum(x['lower']!=x['upper'] for x in actual)
    assert all(int(x['lower'])<=int(x['observed'])<=int(x['upper']) for x in actual)
    p+=['## 不依赖状态归纳的逐题运行',
        f"独立的 Rust 输入程序枚举匿名输入，把两个上下文的完整定宽输入交给原生 assess。所有模型按同一原始输入顺序运行，甚至包含可能越界的输入，评分时才由另一独立 Rust 程序解码和判断是否合法。1 和 2 位覆盖两种预算全部 11 个模型。3 位覆盖 K 下使用相同延迟选择的三种核心。总计 {add(proof,'count'):,} 次整题前向，其中 {add(g,'total'):,} 次合法，不把留出子集再加一次。{len(actual):,} 组直接计数全部落入既有界限，其中 {un} 组原来有未决边。额外执行 {add(proof,'inst'):,} 条计量指令，未用于参赛者。输入数量不增加独立样本量。",
        '三位题的逐个体平均如下。正式实验以预登记的抽题分数为准。']
    ls=[]
    for m in [k+MAIN for k in BASES]:
        for h in H:
            v=picked(actual,method=label('math',m),batch=h,budget='K',width=3)
            assert len(v)==4*len(SEEDS[h])
            a=picked(v,domain='all');b=picked(v,domain='held')
            assert all(int(x['total'])==500500 for x in a)
            ls.append([compact(m),BNAME[h],f"{add(a,'observed'):,}",f"{add(a,'total'):,}",*[percent(mean(int(k['observed'])/int(k['total'])for k in q),3)for q in (a,b)]])
    p.append(md(['方法','批次','全部答对数','全部合法数','全部 %','留出 %'],ls))
    p+=['## 同一成本上限再次训练',
        '主 CRA 原始长题的首错集中于 0 和 9。在查看重新计费的逐项结果之前，已单列这一可反驳的观察。这里核对同一个体在同一机器上依照新的计数停止时是否重现。按 K 的新部署重新分析原测试题，不给任何模型新反馈，也不重复直接逐题的三位核验。两批独立个体不能与自己的重跑结果合并。',
        '[计费重跑](METER.md)列出全部 12 个条件的资源和原检验变化。此处只列其中满足离散前向前提的 11 个。']
    meter=[]
    err=[]
    for h in H:
        before=None
        for k,cap in [('original','原始'),('meter','重计费')]:
            a=picked(cores[k][h],method=primary_name,budget='K')
            people={x['seed']for x in a if int(x['wrong'])}
            if before is None:before=people
            meter.append([BNAME[h],cap,*[add(picked(a,test=t),'wrong') for t in ('L','X')],add(a,'edge09'),add(a,'wrong')-add(a,'edge09'),len(people),len(people-before),len(before-people)])
            if k=='meter':
                err.extend([x for x in rows('domain/meter',h,'first.csv') if x['method']==primary_name and x['edge09']=='0'])
    p.append(md(['批次','记录','L 错','X 错','首错 0↔9','其余首错','失分人数','新增','不再失分'],meter))
    if err:p+=['在重计费中观察到其他类型的首错。请缩小解释范围。逐例保留在各批 first.csv，下面按个体和局部条件合并。',
        md(['批次','种子','题组','运算','输入','前态','真值','所写','次数'],[[BNAME[h],s,t,o,a+','+b,x,y,z,len(q)]for (h,s,t,o,a,b,x,y,z),q in blocks(err,['batch','seed','test','op','a','b','actual_state','gold','observed']).items()])]
    else:p+=['此次重计费没有出现其他类型的首错。两次计费共用同一组训练种子和题目，不能推出新种子或其他预算也会满足这一性质。']
    ls=[]
    for m in MODELS:
        for h in H:
            a=picked(cores['meter'][h],method=label('math',m),budget='K')
            ls.append([compact(m),BNAME[h],add(a,'wrong'),add(a,'edge09'),*score('meter',h,'K',m,'all'),*score('meter',h,'K',m,'held')])
    p.append(md(['方法','批次','L+X 错','0↔9','全部全对','8 位 %','32 位 %','64 位 %','留出全对','留出 8 位 %','留出 32 位 %','留出 64 位 %'],ls))
    p+=['统计结论仍按[原验收表](GENERALIZATION.md)。这里扩展的是给定算术定义下的输入覆盖，不能证明模型从任何表述出发都能自主学会数学。']
    writepage(dest,'DOMAIN',p)

def range_report(phase,dest):
    from rangeview import PANEL,OBS,SLOTS
    from fractions import Fraction
    H=groups(phase)
    source={h:rows('ranges',h,'observed.csv')for h in H}
    tests={h:rows('ranges',h,'pairs.csv')for h in H}
    meta=[r for h in H for r in rows('ranges',h,'proof.csv')]
    labs={h:blocks(source[h],['kind','task','method','budget','domain','context'])for h in H}
    def choose(h,t,u,domain,ctx,b='K',kind='final'):
        return labs[h][kind,t,label(t,u),b,domain,ctx]
    def order(k):
        return sorted(k,key=lambda r:(r['seed'],int(r['round']),int(r['step']),int(r['arm'])))
    def signed(v):
        return sum(x>0 for x in v),sum(x==0 for x in v),sum(x<0 for x in v)
    def prob(q):return Fraction(int(q['good64']),int(q['total64']))
    intro=[r for h in H for r in tests[h]if r['phase']=='first'and r['method']==primary(r['task'])]
    a=picked(intro,step=8);m=picked(intro,step=88)
    assert len(a)==len(m)==2*sum(len(SEEDS[h]) for h in H)
    p=['# 同分时，两个候选究竟会不会给出不同答案',
       '[研究结论](FINDINGS.md) · [问题与更正](../review/RANGE.md) · [真实前向](../scripts/rangeview.py) · [状态可达性](../review/range/src/main.rs) · [读出掩码](../review/range/src/bin/readmask.rs) · [计数](../review/word-count.rs) · [逐状态记录](../review/ranges)',
       f"初次换课共有 {len(a)} 次 CRA 结构比较。第 8 步五项反馈全同分 {add(a,'tie_all')} 次，两路在整个新上下文生成完全相同的符号序列 {add(a,'same_answer')} 次。{add(a,'default_both')} 次查到两路的符号端和状态端都还没有开放任何类别，{add(a,'raw_zeros')} 次两路无论收到什么输入都只发出原始编号 0。到第 88 步，已经有 {len(m)-add(m,'same_answer')} 次能在某个新任务输入上区分它们。两种换课是同一批种子分别重新起步，比较次数不能当成独立个体数。",
       '看过正式结果后做的检查。每个快照只按题面从初态运行，所有分数与机理说明均在预测封存后形成。沿用原课程的匿名编码、人工机器和实际学习过程，不增加新个体。新任务是另一套二状态非加性关系，已知有独立上下文。64 位的覆盖描述只对这一任务族有意义。',
       '## 第一次接触新任务',
       '第 8 步只接触新输入，此时还没用新任务的答案更新。新上下文的类别中心和可选类别来自已有支持证据。[原生读出](../vendor/cra-general/src/train/native/discover/network.rs)先排除尚未见过的类别，若没有任何可选项就输出原始码 0。随机编码后的编号 0 并不总是数学里的数字零。两个分支的输出完全相同，也不代表内部权重或以后的学习能力相同。',
       '第 88 步已经得到该轮的支持反馈，232 步又经过联合训练，376 步还学过 A 的反馈。每一行覆盖一个批次中每个个体的第一次新课比较。全同分看 A 的五项，内部同答在前三次比较 A 的 32 个序列答案，在最后一次比较 B。原卷同答逐条比较新任务的整张盲卷。全域同答看所有可达输入的输出符号，状态同码另外计算。默认指两路的两个端口均无开放类别。']
    ls=[]
    for t in ['switch','late']:
        for method in [x+MAIN for x in BASES]:
            for h in H:
                for j in SLOTS:
                    g=picked(tests[h],phase='first',task=t,step=j,method=label(t,method))
                    assert len(g)==len(SEEDS[h])
                    ls.append([TNAME[t],compact(method),BNAME[h],j,len(g),add(g,'tie_all')if j!=376 else'—',
                           *[add(g,key) for key in ['same_internal','same_exam','same_answer','same_state','default_both']]])
    p.append(md(['课程','核心','批次','步','个体','全同分','内部同答','原卷同答','全域同答','状态同码','默认'],ls))
    p+=['对这个具体的首次换课时点，短判的输入还受读出掩码限制。因此它和长试训的差距还包含能否看到第一批真正区分两路的结果。比较 232 步的 Post 和延迟学习，才能把个人经验的额外作用从这个差别中分开。[单次改票](VOTES.md)保留了当时各个时点的实际后果。',
        '## 最终没学会，是没启用还是启用后仍然失败',
        '每种方法与每粒种子单独计算。开表示最终对新任务启用了二阶交互。开且全对、未开且全对分开统计。全对均要求 1–64 位所有输入，包括训练留出的组合。新旧均全对要求同一换课个体通过两种关系。最后三列是 64 位整题准确率，百分数。旧任务只含此前学习的加法或减法。新留出只允许每一位取自 22 个留出对，旧与新全部允许 100 个输入对。人工固定在旧侧、新侧或双侧开启的三个方法只作条件对照，不计入独立发现或排名。']
    for b,H0 in sections(phase):
        for t in ('switch','late'):
            ls=[]
            for method in [*PANEL,*OBS]:
                for h in H0:
                    old=order(choose(h,t,method,'all','old',b));new=order(choose(h,t,method,'all','new',b))
                    hold=order(choose(h,t,method,'held','new',b))
                    assert [r['seed'] for r in old]==[r['seed']for r in new]==[r['seed']for r in hold]==sorted(map(str,SEEDS[h]))
                    on=picked(new,route=1);off=picked(new,route=0)
                    both=sum(a['perfect']==v['perfect']=='1'for a,v in zip(new,old))
                    ls.append([compact(method),BNAME[h],len(on),add(on,'perfect'),add(off,'perfect'),
                               add(old,'perfect'),both,*[percent(level(group,'p64'))for group in (new,hold,old)]])
            p+=['### '+b+'　'+TNAME[t],md(['方法','批次','开','开且全对','未开且全对','旧全对','新旧均全对','新全部','新留出','旧全部'],ls)]
    p+=['## 个人历史改判后，整个输入空间的终局如何变化',
        '实际选择与第 232 步的直接投票不同的决定，每次只反转这一决定并完整训练。按各自预算的最终部署比较 64 位精确计数。只计算同一课程、同一个体和同一输入分布。双运算按加减等权，换课分开看。正、平、负表示整题数相对反转路径的准确率方向。一次决定涉及多项指标，不能把各行相加。完整登记终点仍看[选择实验](SELECTION.md)。']
    ls=[]
    for h in H:
        decisions=rows('dissection',h,'contrasts.csv')
        for t in TASKS:
            changes=[(r['seed'],int(r['round']))for r in decisions if r['method']==primary(t)and r['chosen']!=r['post']]
            for pairs,name in ([(['add','sub'],'加减均值')]if t=='math'else[(['new'],'新任务'),(['old'],'旧任务')]):
                for dom in ('all','held'):
                    delta={k:Fraction()for k in changes}
                    for ctx in pairs:
                        actual={r['seed']:prob(r)for r in choose(h,t,MAIN,dom,ctx)}
                        inversions={}
                        for j in range(4):
                            method=MAIN.replace('Scope','ScopeFlip'+str(j))
                            for r in choose(h,t,method,dom,ctx,kind='flip'):
                                assert int(r['round'])==j
                                inversions[r['seed'],j]=prob(r)
                        for k in changes:delta[k]+=(actual[k[0]]-inversions[k])/len(pairs)
                    ls.append([BNAME[h],TNAME[t],name,'全部'if dom=='all'else'留出',len(delta),*signed(delta.values()),
                               change(mean(delta.values()),4)if delta else'—'])
    p.append(md(['批次','课程','比较','范围','改判','正','平','负','平均差百分点'],ls))
    p+=['## 临时状态码会变多吗',
        '第一版开发检查误以为所有中间部署都只会使用 0 与 1。断言在开发组失败，附加读出暂停，保留[原稿](../review/range-dev0/RANGE.md)和[记录](../logs/range-dev.log)。神经网络的状态端可以输出 0 至 9。修订检查按每一份部署的真实可达状态递推。下面每个时点都按同一模型、同一步、两个上下文合起来只计一份。最大状态数按单个上下文计，包含初态，即使码值很大也不代表可达的状态就一定多。',
        '从每个上下文的 0 状态开始，对匿名两侧全部输入枚举长度 1 和 2 的题面，记录传递的原始码。遇到尚无后继的码，按已经产生它的最短前缀再接一位，把所有局部输入都从起点重新交给冻结部署。任何相同前缀响应变化都会导致核对失败。全部可达后，把两份读出的状态配对，从共同初态逐边核对。只要出现符号不同就保留可区分输入前缀，算术若溢出另接高位。找不到差异且所有可达状态都检查过，才判全域同答。两个端口都按检查点中的目标编号读取类别掩码。']
    ls=[]
    for h in H:
        v=picked(source[h],domain='all')
        for k,word in [('branch','分支'),('final','正常终局'),('flip','反转终局')]:
            q=picked(v,kind=k)
            for t in TASKS:
                g=picked(q,task=t);ids=blocks(g,['seed','key'])
                many=lambda j:any(int(y['maxcode'])>1 for y in j)
                ls.append([BNAME[h],word,TNAME[t],len(ids),sum(many(a)for a in ids.values()),
                     sum(max(int(y['states'])for y in a)>2 for a in ids.values()),
                     max(int(y['states'])for y in g),max(int(y['maxcode'])for y in g)])
    p+=[md(['批次','位置','课程','部署数','码值超过 1','超过两态','最多状态','最大码值'],ls),
         f"共读取 {add(meta,'entries'):,} 份部署，运行 {add(meta,'words'):,} 道匿名定宽输入，另补 {add(meta,'extra'):,} 道前缀延长题。覆盖原始试卷 {add(meta,'registered_steps'):,} 个实际位置，每处历史码、输出符号及新状态均与原记录吻合。交叉检查 {add(meta,'integers'):,} 组 Rust 与 Python 的精确整数结果。额外前向指令 {add(meta,'inst'):,}，另有判分和遍历开销。没有对候选结构追加任何训练。",
         '两套计数程序分别使用任务生成定义和原试卷逐位真值。人工机器允许两种终态，算术限制为无溢出。每一个长度的整数分子、分母均保存在压缩文件中。原始数学终局的 64 位结果与[第一套计数](DOMAIN.md)全部逐一核对上下界。对于原始题目未覆盖的输入，本表只报告另外实测后的覆盖，第一套缺失记录仍保留。']
    writepage(dest,'RANGE',p)
def generate(phase,dest):
    for emit in [local,tail,components,domain,range_report]:
        emit(phase,dest)
        print(emit.__name__,phase,flush=True)
if __name__=='__main__':generate(sys.argv[1],Path(sys.argv[2]))
