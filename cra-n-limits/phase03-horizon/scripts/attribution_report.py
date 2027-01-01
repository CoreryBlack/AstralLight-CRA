"""Describe fixed-offer interventions; no ranking or endpoint substitutions."""
from publication import *
def influence_report(phase,target):
    d=Paper(phase,target)
    extra={k:{h:load(ROOT/'review/history'/h/(k+'.csv'))for h in d.batches}for k in ('summary','sources','rank','observations')}
    names={'none':'清空全部历史','old':'去掉旧题保持修正','new':'去掉新题表现修正','freeze':'冻结前两条','negate':'反转历史后果','rotate':'错配后果','toggle_accept':'只反转历史采纳标志','drop0':'剔除经历 1','drop1':'剔除经历 2','drop2':'剔除经历 3'}
    rows=[];ranks=[];clips=[];peers=[]
    order=['none','old','new','negate','rotate','freeze','toggle_accept','drop0','drop1','drop2']
    for t in TASKS:
        for h in d.batches:
            def items(k,student=MAIN):
                return [r for r in extra[k][h] if r['method']==label(t,student)]
            for r in items('rank'):
                j=int(r['position'])
                candidates=[v for v in items('observations')if v['position']==str(j)]
                vals=[]
                for i in range(3):
                    # The coefficients multiply x2, x2-x1 and x2-x0 respectively.
                    # Integers here are baseline loadings before any experience.
                    vals.append(mean(sum(abs(float(x['coefficient_'+str(5*i+z)])-int(not i and z!=1)) for z in range(5))for x in candidates))
                ranks.append([TNAME[t],BNAME[h],j+1,j,pretty(r['rank']),percent(r['outside']),percent(r['abs_bias'],3),*[pretty(q,3)for q in vals]])
            def trips(r,k):
                return '/'.join(r[k+'_'+j]for j in ('better','same','worse'))
            for name in order:
                l=next(x for x in items('summary')if x['control']==name and x['history_at_least']=='1')
                rows.append([TNAME[t],BNAME[h],names[name],l['cases'],l['people'],l['changed'],percent(l['score_change'],3),trips(l,'B_gain'),trips(l,'net_effect'),change(l['net_effect'],3)])
            for model in [MAIN,'Tf'+MAIN,'TfPrior'+MAIN]:
                for j in ('none','old','new'):
                    a=next(x for x in items('summary',model)if x['control']==j and x['history_at_least']=='1')
                    f=next(x for x in items('summary',model)if x['control']==j and x['history_at_least']=='2')
                    peers.append([TNAME[t],BNAME[h],compact(model),names[j],a['changed']+'/'+a['cases'],f['changed']+'/'+f['cases'],trips(a,'B_gain'),change(a['B_gain'],3)])
            entries=items('sources')
            for j in (1,2,3):
                for i in range(j):
                    curr=[x for x in entries if int(x['source'])==i and int(x['position'])==j]
                    assert len(curr)==len(SEEDS[h])
                    ma=lambda k:percent(mean(abs(float(r[k]))for r in curr),3)
                    clips.append([TNAME[t],BNAME[h],i+1,j+1,ma('impact'),*[ma(k)for k in ('new_seq','new_memory','old_seq','old_memory')]])
    d.send('INFLUENCE.md',f"""# 历史反馈怎样改动下一次判断

[总报告](REPORT.md) · [预先说明](../review/influence/PLAN.md) · [原生历史接口](../vendor/cra-general/src/train/native/discover/horizon/policy.rs) · [复查程序](../review/influence/src/main.rs)

Rust 复查程序按时间重建 {d.n*9} 条个体历史。每条有四个决定。它逐项重算原始系数、预测和判断，先写完当前所有判断才把本轮 B 加入历史。对同一时刻的已结算经历做临时干预，下一轮回到原始历史。这个补充检查只解释决定机制，最终验收采用登记时的训练对照。

## 评价标准实际改变了多少

观察坐标有 15 项。它们包含长试训表现、长试训相对中段的变化、长试训相对早期的变化。第 1 轮只取最新的四项正确率差，各权重为 1，逐位差和两种变化的权重为 0。后三列是每组五个权重相对这一初值的绝对改变量之和。秩表示历史观察向量张成空间的维度。空间外是当前向量在该空间正交补中的平方范数占比，单位为百分数。零向量的占比记为零。修正幅度是四维平均预测的绝对修正，单位百分点。

{md(['课程','批','轮','先例','平均秩','空间外','修正幅度','最新项','中段差','早期差'],ranks)}

每次历史的修正只依赖当前观察投到历史张成空间的部分。即使四次经历都留存，第 4 次决定前也至多有三个先例。因此，对大部分未被历史约束的方向，系统依然依赖预先设定的先验。这里的秩不直接等于做对题的能力。

## 对同一对候选暂时改变历史

首轮没有先例，表中只统计第 2–4 轮；剔除一条经历只计算当时已有这条记录的机会。改判人数是至少一次改变选择的个体数。预测列是四维平均分变化的绝对值，单位百分点。胜/平/负仅计确实改变选择的轮次，从原来使用真实历史的方向观察。最后一列把所有适用轮次都算在分母中，不改判贡献零。终局只使用预先独立训练的那次反转，随后仍按真实经历自行学习。

{md(['课程','批','干预','机会','改判个体','改判次数','预测变化','B 胜/平/负','终局胜/平/负','平均终局差'],rows)}

去掉某一类修正时，只把该类曾经观测到的 B 替换成同一轮真实 A 末次差。因此对应残差变为零，其他系数与当前的两条路径都不变。剔除一条经历会重新求解。只反转已经存下来的采纳标志必然不影响这个估计器，因为它使用两个分支的实测差，未读取采纳标志。不能把标志本身记作已学会的策略。

## 过去哪一轮的后果影响了现在

每个单元格对核系数乘以当时 B 与 A 末次差的残差取绝对值，再跨种子平均。合计列先作四项有符号平均再取绝对值，各维可以抵消。各列均为百分点。

{md(['课程','批','来源轮','作用轮','合计','新序列','新记忆','旧序列','旧记忆'],clips)}

## 共享同一评价器的 Transformer

斜线分隔次数和机会数，末列为原来选择相对扰动后的平均 B 差，单位百分点。各神经核心的训练轨迹和候选表现可以不同。此处只在各自内部固定候选。Transformer 没有单点终局反转试验，因此不从这些数值外推其终局因果效果。

{md(['课程','批','方法','干预','第 2–4 轮改判','第 3–4 轮改判','B 胜/平/负','平均 B 差'],peers)}

{ ' · '.join(f'[{BNAME[h]}逐次历史](../review/history/{h}/interventions.csv)' for h in d.batches) }
""".replace('；剔除','。剔除'))
if __name__=='__main__':influence_report(sys.argv[1],sys.argv[2])

