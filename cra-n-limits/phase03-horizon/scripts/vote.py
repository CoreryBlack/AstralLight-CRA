"""Read five votes actually stored by the native Journal. No models are fitted or invoked."""
from publication import *
from crossover import read_records
TAGS={'short':'8 步逐位','start':'8 步四项','support':'88 步四项','joint':'232 步四项','history':'加入历史'}
SLOTS=[0,4,1,2,3]
def parse(h):
    full=read_records(h)
    tracked={(r['seed'],r['task'],r['round']-1):r for r in full if r['student']==MAIN}
    assert len(tracked)==len(SEEDS[h])*12
    values=[]
    for _,s,archive in list_seeds(h):
        z,index,read=read_track(archive)
        with z:
            for t in TASKS:
                pref='jobs/K-'+primary(t)+'/'
                f=json.loads(read(pref+'fit.json'))
                assert f['policy']=='Delayed'
                for j,part in enumerate(f['rounds']):
                    trial=tracked[str(s),t,j]
                    p=read(pref+f'r{j}/commit.json')
                    assert sha(p)==part['commit']
                    signed=json.loads(p)
                    a=signed['decision']
                    obs=a['observed']
                    assert a['history']==j
                    assert int(a['change'])==part['chosen']==trial['chosen']
                    assert a['votes'][0]==trial['quick'] and a['votes'][2]==trial['post']
                    assert a['votes']==[x>0 for x in a['scores']]
                    added=f['timeline'][j+1]-f['timeline'][j]-64
                    first={'math':-1,'switch':0,'late':2}[t]
                    where='math'if t=='math'else 'before'if j<first else 'first'if j==first else 'after'
                    assert added in [64,192]
                    for tag,slot in zip(TAGS,SLOTS):
                        signal=obs[{0:0,4:0,1:1,2:2,3:2}[slot]]
                        choice=a['votes'][slot];score=a['scores'][slot]
                        if slot==0:assert score==(signal[1]or signal[0])
                        elif slot!=3:assert abs(sum(signal[k]for k in [0,2,3,4])-score)<1e-12
                        else:assert choice==a['change']and abs(sum(a['forecast'])-score)<1e-12
                        chosen=choice==a['change']
                        last=trial['end_actual' if chosen else 'end_inverted']
                        sign=(2*choice-1)*trial['gap_end']
                        delta=(last-trial['end_actual'])/trial['n']
                        assert last-(trial['end_inverted'if chosen else'end_actual'])==sign
                        fields=dict(batch=h,seed=s,task=t,round=j+1,phase=where,commit=sha(p),voter=tag,slot=slot,
                            trained_support=added if slot in (1,2,3)else 0,score=score,zero=int(score==0),
                            all_clear=int(not any(signal)),new_same=int(not any(signal[:2])),
                            **{'x'+str(i):x for i,x in enumerate(signal)},edit=int(choice),different=int(not chosen),
                            final_won=int(sign>0),final_lost=int(sign<0),final_tie=int(sign==0),
                            n=trial['n'],correct=last,primary=trial['end_actual'],effect=delta)
                        for u in (['L','X','R','CL']if t=='math'else['old_L','new_Mixed','R']):
                            value=0. if chosen else -float(trial['effect_'+u])
                            fields['effect_'+u]=value
                            if u==base(t):assert abs(delta-value)<1e-12
                        values.append(fields)
    return values
def totals(rows):
    summary=[]
    for (h,t,v),items in blocks(rows,['batch','task','voter']).items():
        subsets={'all':items}
        subsets.update({k[0]:z for k,z in blocks(items,['phase']).items()})
        for kind,g in subsets.items():
            calc=dict(batch=h,task=t,voter=v,phase=kind,n=len(g),seeds=len({r['seed']for r in g}))
            assert calc['seeds']==len(SEEDS[h])
            if kind=='first':assert len(g)==calc['seeds']
            for name in ['zero','all_clear','new_same','edit','different','final_won','final_lost','final_tie']:
                calc[name]=sum(x[name]for x in g)
            assert calc['n']==calc['final_won']+calc['final_lost']+calc['final_tie']
            for k in g[0]:
                if k.startswith('effect'):calc[k]=mean(x[k] for x in g)
            calc['right']=mean(x['correct']/x['n']for x in g)
            summary.append(calc)
    return summary
def run(phase,folder):
    for h in groups(phase):
        cases=parse(h);s=totals(cases)
        table(folder/h/'votes.csv',cases)
        table(folder/h/'metrics.csv',s)
        print(h,len(cases)//5,'signed decisions',len(cases),'existing votes',len(s),'subgroups')
def report(phase,folder):
    hs=groups(phase);out=Path(folder)
    full=[r for h in hs for r in load(ROOT/'review/votes'/h/'metrics.csv')]
    rows=[];later=[]
    for r in full:
        hist=r['voter']=='history'
        rate=lambda k:change(r['effect_'+k])
        if r['phase']=='first':
            rows.append([BNAME[r['batch']],TNAME[r['task']],TAGS[r['voter']],r['n'],r['new_same'],r['all_clear'],r['zero'],r['edit'],
               '/'.join(r[k]for k in ['final_won','final_tie','final_lost']),percent(r['right']),rate('new_Mixed'),rate('old_L'),rate('R')])
        if r['phase']=='all':
            later.append([BNAME[r['batch']],TNAME[r['task']],TAGS[r['voter']],r['n'],r['different'],r['zero'],r['edit'],
             '/'.join(r[k]for k in ['final_won','final_tie','final_lost']),change(r['effect']),rate('X'if r['task']=='math'else'old_L'),rate('R')])
    header=['批次','课程','采用哪一票','次数']
    readme=['# 短期判别第一次看到了什么',
     '[研究结论](FINDINGS.md) · [训练时序](ARCHITECTURE.md) · [诊断口径](../review/VOTE.md) · [按次投票](../review/votes)',
     '这是看过结果后的诊断。Rust 在当时已经存了五个投票。这里只问一件事，假如从同一位置出发，把那一次选择换成当时另一票，整段学习完成后会怎样。若选项相同则读原结局，若不同则读那一次单点反转实验的真实结局。后续轮次仍然由各分支继续选择。不能把沿途不同位置的收益加起来，也不能把它视为从头到尾都只看 88 步的成绩。',
     '## 首次面对另一种计算关系',
     '每行每人一次。早换课在第 1 轮，晚换课在第 3 轮。8 步时分支已收到新输入，尚未用新课的结果更新。88 步时已用 64 条或 192 条新课支持反馈。232 步前又用同一序列支持集和记忆流进行联合训练。三次都在学习器拿到 A 标签前预测。只在承诺选择时才一起揭示 A。即使第 8 步打平，也不能推出短训练方法一般无效。',
     '逐位先比新序列的逐位差，平局再看整题。四项是新序列、新记忆和两项旧题保持的差值之和。加入历史采用主方法。后三列是换票相对主路径的最终变化，单位为百分点。胜平负按新课成绩相对未选路径计，不含其他能力。新题同分要求逐位和整题均为零差，全同分要求当前时点五个观察均为零差，投票平还可能来自正负抵消。平票时保持原路。',
     md(header+['新题同分','全同分','投票平','换图','最终胜/平/负','新课整题 %','新课 Δ','旧课 Δ','记忆 Δ'],rows),
     '## 所有决策位置',
     '每人四次。下表只报告各次影响的平均，分母中的决定彼此相关。双运算主项为 L，第二项为 X。换课主项为新课混合，第二项为旧课 L。投票平包括抵消。为避免冒充新策略，本表不对投票结果作正式检验。主路径全程训练对照见[原报告](REPORT.md)。',
     md(header+['改判','投票平','换图','最终胜/平/负','主项 Δ','第二项 Δ','记忆 Δ'],later)]
    textfile(out/'VOTES.md','\n\n'.join(readme))
if __name__=='__main__':
    mode,phase,dest=sys.argv[1:4]
    if mode=='run':run(phase,Path(dest))
    elif mode=='report':report(phase,dest)
    else:raise ValueError(mode)
