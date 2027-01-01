"""Compare an exact repeat to a fresh count. Never pool repeated seeds."""
from publication import *
from remeter import METHODS,METRICS,families

def report(phase,target):
    cohort=groups(phase)
    def read(h,key):return load(ROOT/'review/remeter'/h/(key+'.csv'))
    lines=['# 重新计量同一预算，会得到同样的结论吗',
        '[主报告](REPORT.md) · [补充方案](../review/METER.md) · [原程序复训包](../delivery/CRA-008-rust.zip) · [执行脚本](../scripts/remeter.py) · [固定步数复现](REPRODUCTION.md)',
        '这是算力计费的复现审计，使用原来的种子和训练程序。第一遍正式结果保留。下面没有新种子，没有改动参数和验收口径。原始计分已启动，但两批统计表尚未生成时，开发种子重新计量出现尾部步数差，于是追加并锁定了这项检查。它用于暴露结果波动，不能补救主检验未通过的条件。',
        '复现有两种。按原步数重训可以检查学习过程是否确定。重新使用计数器决定何时训练结束，则检验同一成本上限能否给出完全相同的模型。后一种由精简复训包独立完成。每套课程重新训练 12 个条件，再将所有预测交给独立 Rust 评分器。每条 K 仍只使用自身 480 亿条指令的预算。']
    summary=[];account=[];comparison=[];delta=[];status=[];uncertain=[];counts=[];paired={}
    for h in cohort:
        which=BNAME[h]
        indiv=read(h,'individual');tests=read(h,'comparisons');values=read(h,'estimates')
        assert len(indiv)==len(SEEDS[h])*36 and len(tests)==72
        n=len(indiv)
        count=lambda name:sum(int(x[name])for x in indiv)
        summary.append([which,n,*[count(name)for name in ('earlier','decisions','same_tail','same_model','same_prediction','same_complete')]])
        g=[int(r['gap'])for r in indiv]
        account.append([which,pretty(min(int(r['cost']) for r in indiv)/1e9,5),
          pretty(max(int(r['cost']) for r in indiv)/1e9,5),min(g),max(g),pretty(mean(map(abs,g)),2),
          sum(int(r['same_tail'])and not int(r['same_complete'])for r in indiv),sum(int(r['gap'])!=0 and not int(r['same_prediction'])for r in indiv)])
        primary_pairs={(r['task'],r['metric']):r for r in values if r['method']==primary(r['task'])}
        for t,keys in [('math',['L','X','H3','R','CL','XR']),('switch',['new_Mixed','old_L','R']),('late',['new_Mixed','old_L','R'])]:
            for k in keys:
                a=primary_pairs[t,k]
                delta.append([which,query(t,k),percent(a['first'],3),percent(a['second'],3),change(a['difference'],3),
                    a['higher']+'/'+a['identical']+'/'+a['lower'],percent(a['max_abs'],3)])
        paired[h]={(r['group'],r['task'],r['metric'],r['baseline']):r for r in tests}
        for method in METHODS:
            data=[x for x in indiv if x['method']==label(x['task'],method)]
            assert len(data)==3*len(SEEDS[h])
            measure=[]
            for t,k in QUESTS:
                r=next(x for x in values if x['method']==label(t,method)and x['metric']==k)
                measure.append(change(r['difference'],3))
            comparison.append([which,compact(method),len(data),sum(int(r['gap'])!=0 for r in data),
                sum(int(r['same_prediction'])==0 for r in data),*measure])
        for group in families:
            a=[r for r in tests if r['group']==group]
            status.append([which,group,sum(x['first_decision']=='pass'for x in a),sum(x['decision']=='pass'for x in a),sum(int(x['changed'])for x in a),len(a)])
            for r in a:
                if not int(r['changed']):continue
                uncertain.append([which,group,query(r['task'],r['metric']),compact(r['baseline']),
                    change(r['first'],3),change(r['difference'],3),decision(dict(decision=r['first_decision'])),decision(r)])
    for g in families:
        gs=[k for k in paired[cohort[0]] if k[0]==g]
        old={k for k in gs if all(paired[h][k]['first_decision']=='pass'for h in cohort)}
        new={k for k in gs if all(paired[h][k]['decision']=='pass'for h in cohort)}
        counts.append([g,len(gs),len(old),len(new),len(old&new),len(old-new),len(new-old)])
    lines+=['## 从时间顺序定位首次变化',
        '每列均为与第一次记录完全相同的训练次数。尾段前核对初值、热身、四轮部署快照和历史记录。承诺与后果逐轮比较，含测量、决定和改图候选。全部相同另要求尾段结束的状态、曲线和所有末次预测一致。预测相同只表示整份输出字节相同。',
        md(['批','拟合','尾段前','承诺与后果','尾段步数','部署字节','预测字节','全部相同'],summary),
        '尾段步数之差采用复测减原始的方向，训练开销单位为十亿条退役指令。末两列分别是尾段同长却未逐字节复现、尾段长度不同且预测也不同的次数。计费波动的精确系统原因没有在本实验中分离。',
        md(['批','最低','最高','最少步差','最多步差','平均绝对步差','同长仍不同','不同长且答案流变'],account),
        '## 主要模型的终点是否变化','前两列成绩为百分数，差为百分点。人数按同一种子配对。没有把相同个体的重复训练计作更多独立观察。',
        md(['批','指标','原始','复测','差','上升/不变/下降','最大绝对差'],delta),
        '以下按方法合计三个课程的拟合次数。末四列是对应终点的整题正确率均差，单位百分点。预测变动可能发生在其他测试、内部状态字节或评分不变的题上。',
        md(['批','方法','拟合','尾步变化','预测流变化','L','X','早换课新任务','晚换课新任务'],comparison),
        '## 比较结论是否稳定',
        '只复算参与者齐全的三个原检验族，各有 24 项。parity 是同图 Transformer 非劣，superiority 是同组严格胜出，shared_memory 为记忆及组合严格胜出。区间、符号交换和族内 Holm 校正采用初版实现。主表仍以第一次为准。这些数不能和主表相加。',
        md(['批','检验族','原通过数','复测通过数','判断变化','全部'],status),
        md(['检验族','条件','原双批通过','复测双批通过','两次均过','仅原过','仅复测过'],counts)]
    if uncertain:
        lines+=['判断发生变化的行完整列在下表。单位为百分点。',md(['批','族','任务','对照','原差','复测差','原判断','复测判断'],uncertain)]
    else:lines+=['三个检验族的逐项判断全部一致。']
    lines+=[' · '.join(f'[{BNAME[h]}{name}](../review/remeter/{h}/{f}.csv)'for h in cohort for name,f in [('逐人','individual'),('终点','estimates'),('配对','comparisons')])]
    textfile(target/'METER.md','\n\n'.join(lines))
if __name__=='__main__':report(sys.argv[1],Path(sys.argv[2]))
