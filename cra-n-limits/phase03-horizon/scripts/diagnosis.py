from publication import *
from accounting import suite,marks,SLICE
def report(phase,out):
    d=Paper(phase,out)
    p=['# 把整套算法的变化逐项拆开',
       '[总报告](REPORT.md) · [口径](../review/ACCOUNTING.md) · [决定的影响](SELECTION.md) · [个人历史](INFLUENCE.md)',
       '这是对已测对照的补充解释。下列分解只用相同种子、相同任务和相同预算下的真实训练结果，没有按终局分数选择部署模型。后面的路径依赖前面的训练条件，所以这种分解次序会影响每段的含义。',
       '## 每个变化对应多少终点差',
       '表中为百分点。双运算从 006 固定 Trace 出发，换课从本轮原目标固定图出发。斜线分开的两项分别是 '+d.head()+'。',
       '1. 日程等变化为本轮原目标固定图减 006 固定 Trace。包含引擎、联合学习、样本复用和训练时钟等差异，无法归因给单一机制。\n2. 分离目标为 Free 减去相同预算和结构下使用原目标的 Free。\n3. 支付分支成本为 Hold 减 Free。两者都不切换，前者也要训练竞争者。\n4. 看长试训为 Post 减 Hold。两者都支付比较成本，Post 直接用第 232 步表现选择。\n5. 个人历史为主 CRA 减 Post。只有这一行差异直接涉及用过去的 B 预测偏差修正当前评价。动态成本、尾段步数与后来面对的分支可能随之变化。']
    data={h:load(ROOT/'review/account'/h/'terms.csv')for h in d.batches}
    def term(h,b,t,k,key):
        return next((x for x in data[h]if (x['budget'],x['task'],x['metric'],x['term'])==(b,t,k,key)),None)
    for b in C['budgets']:
        a=[];comp=[]
        for t in TASKS:
            for k in marks(t):
                out0=[]
                for v in [*SLICE,'change']:
                    out0.append(' / '.join(change(x['mean'],2)if x else '—'for x in [term(h,b,t,k,v)for h in d.batches]))
                a.append([query(t,k),*out0])
                for h in d.batches:
                    view=lambda row:change(row['mean'])+' ['+change(row['lo'])+', '+change(row['hi'])+']'
                    comp.append([query(t,k),BNAME[h],*[view(term(h,b,t,k,z))for z in ('loss_fixed','loss_delayed','interaction')]])
        p+=['### '+b+'　相邻对照','每行前五段相加等于总差，显示时有舍入。换课首段没有与原 006 相同的试验，留空。',
            md(['能力','日程等','分离目标','支付分支','看长试训','个人历史','总差'],a),
            '### '+b+'　目标函数与结构是否相互依赖',
            '下表比较启用分离项的效应。末列是动态减固定，附逐种子配对重采样描述性区间。正式检验只用登记表。',md(['能力','批','固定图差 [95%]','动态选择差 [95%]','差的差 [95%]'],comp)]
    people=[];signals=[];saved=[];times=[]
    names={'B':'B 后果','later':'376 步盲测','end':'反转终局'}
    for t in TASKS:
        for h in d.batches:
            get=lambda key:[v for v in load(ROOT/'review/account'/h/(key+'.csv'))if v['task']==t]
            a=get('opportunities');b=get('question_changes')
            count=lambda k:sum(int(x[k])for x in a)
            people.append([TNAME[t],BNAME[h],len(a),count('could_improve'),count('could_harm'),count('flat'),sum(int(r['revisions'])>0 for r in a),count('revisions')])
            for key,name in names.items():
                visits=sum(int(r[key+'_conflicts'])>0 for r in a)
                n=count(key+'_conflicts');c=count(key+'_correct')
                signals.append([TNAME[t],BNAME[h],name,visits,n,c,n-c,count(key+'_ties'),len(b)])
            r=[x for x in b if int(x['conflict_later'])]
            times.append([TNAME[t],BNAME[h],len(r),*[sum(int(v['first_contrary'])==j for v in r)for j in (8,88,232,376)]])
            for k in suite(t):
                diff=[r for r in b if int(r['revised'])]
                z=lambda key:sum(int(x[k+'_'+key])for x in diff)
                saved.append([TNAME[t],BNAME[h],k,len(diff),z('saved'),z('lost'),sum(float(r[k+'_delta'])>0 for r in diff),sum(float(r[k+'_delta'])<0 for r in diff)])
    p+=['## 同一个体有没有机会依靠选择获益',
        '每列为 K 中个体数，改判次数除外。可提高表示至少一次反转令主要终点上升，可受损表示至少一次反转使它下降。一个个体可能同时具备两种情况。四次都相同只表示主要终点不变，其他能力仍可能变化。',
        md(['任务','批','个体','可提高','可受损','四次都相同','有历史改判','改判次数'],people),
        '### 短期明显领先，后来却落后',
        '早期看第 8 步 A 的逐位差，平票看整题。两者都同票没有方向。后果也必须非同票且方向相反。下面同时保留决定次数和实际涉及的独立个体数。样本很少时不能主张能稳定区分这两种情况。',
        md(['任务','批','后果','遇到反向的个体','反向决定','其中选对','其中选错','后果同票','全部决定'],signals),
        '在第 376 步独立整题盲测和第 8 步 A 的偏好严格相反的决定中，下表找出四次盲测中首次出现反向的位置。若从第 8 步盲测就已相反，任务差异、样本差异或逐位和整题的口径差异也能造成这种现象。不能把每个反向都解释成慢热。',
        md(['任务','批','反向决定','第 8 步','第 88 步','第 232 步','第 376 步'],times),
        '## 改判对已经会做的题产生了什么影响',
        '只统计本轮历史修正与长试训发生分歧的决定。比较原路径和单点反转后的最终盲测。保住指原路径正确、反转路径错误，丢失反之。同一题在不同反转中可以多次出现。与切换前后相同个体的自然遗忘分开统计，后者见[保持报告](RETENTION.md)。',
        md(['任务','批','指标','改判决定','保住题次','丢失题次','整组更好次数','整组更差次数'],saved),
        '## 同时保护多项能力的个体',
        '双运算要求 L、X、R、CL 均完全正确。换课要求旧 L、新混合、R 均完全正确。这是这个有限试卷的联合满分人数，不能代替泛化均值、对照检验和可达状态检查。']
    for b in C['budgets']:
        entries=[]
        for h in d.batches:
            a=load(ROOT/'review/account'/h/'paired.csv')
            for t in TASKS:
                for m in ([MAIN,*MIRROR,*PEERS,*CASUAL]+(['Locked-Trace','E-Trace','Inherited-Trace','Adaptive007']if t=='math'else [])):
                    entry=next(x for x in a if x['budget']==b and x['method']==label(t,m))
                    entries.append([TNAME[t],BNAME[h],compact(m),*[entry[k]for k in ('n','own','both','primary_only','other_only','neither')]])
        p+=['### '+b,md(['任务','批','对照','总数','对照全对','双方全对','只有主法','只有对照','双方均有错'],entries)]
    p+=[' · '.join(f'[{BNAME[h]}每次反转救回与丢失的题号](../review/account/{h}/question_changes.csv)'for h in d.batches)]
    d.send('CONTRIBUTIONS.md','\n\n'.join(p))
if __name__=='__main__':report(sys.argv[1],sys.argv[2])

