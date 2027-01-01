"""Paired, same-paper change in branch ordering. Observation only."""
from publication import *

PIVOTS=(8,88,232,376)
STUDENTS=[MAIN,'Tf'+MAIN,'TfPrior'+MAIN]
COURSES=(('math',range(4),'加减'),('switch',range(4),'早换课'),('late',range(2),'晚换课前'),('late',range(2,4),'晚换课后'))
VOTES=['quick','post','chosen']
TRADE=['gain','same','loss','mixed']

def integer(f,count):
    value=float(f)*count
    assert abs(value-round(value))<1e-8
    return int(round(value))

def classify(x,y):
    if not x and not y:return 'both_zero'
    if not x:return 'early_zero'
    if not y:return 'late_zero'
    if x*y<0:return 'flip'
    return 'agree'

def read_records(batch):
    folder=ROOT/'review/dissection'/batch
    timeline=load(folder/'timeline.csv')
    times={(r['method'],r['seed'],r['round'],int(r['updates'])):r for r in timeline if r['metric']==base(r['task'])}
    assert len(times)==len(SEEDS[batch])*3*len(STUDENTS)*4*len(PIVOTS)
    out=[]
    for v in load(folder/'contrasts.csv'):
        m,t,s,j=v['method'],v['task'],v['seed'],v['round']
        assert v['endpoint']==base(t)
        n=144 if t=='math'else 48
        who=next(u for u in STUDENTS if label(t,u)==m)
        course=next(d for name,js,d in COURSES if t==name and int(j) in js)
        rec=dict(batch=batch,task=t,course=course,method=m,student=who,seed=s,round=int(j)+1,
            **{k:int(v[k])for k in VOTES},revised=int(v['chosen']!=v['post']),n=n)
        for point in PIVOTS:
            a=times[m,s,j,point]
            lo,hi=integer(a['base'],n),integer(a['edit'],n)
            assert 0<=lo<=n and 0<=hi<=n and hi-lo==integer(v['gap_'+str(point)],n)
            for choice in VOTES:assert integer(a[choice],n)==(lo,hi)[rec[choice]]
            rec.update({f'base_{point}':lo,f'edit_{point}':hi,f'gap_{point}':hi-lo})
        if who==MAIN:
            own=integer(v['terminal_value'],n)
            alt=integer(v['terminal_flipped'],n)
            g=(own-alt)*(2*rec['chosen']-1)
            assert g==integer(v['terminal_gap'],n)
            rec.update(gap_end=g,end_actual=own,end_inverted=alt)
            keys=['L','X','R','CL'] if t=='math'else ['new_Mixed','old_L','R']
            vals=[float(v['chosen_minus_flip_'+k]) for k in keys]
            assert integer(vals[0],n)==own-alt
            rec.update({'effect_'+k:z for k,z in zip(keys,vals)})
            rec['outcome']=('mixed'if min(vals)<0<max(vals) else 'loss' if min(vals)<0 else 'gain' if max(vals)>0 else 'same')
        for a,b in [(8,376),(88,376),(232,376)]+([(8,'end'),(232,'end'),(376,'end')] if who==MAIN else []):
            rec[f'order_{a}_{b}']=classify(rec['gap_'+str(a)],rec['gap_'+str(b)])
        out.append(rec)
    return out

def statistics(rows):
    counts=[];impacts=[]
    people=lambda seq:len({r['seed'] for r in seq})
    for batch in dict.fromkeys(r['batch']for r in rows):
        for _,js,c in COURSES:
            for u in STUDENTS:
                sub=[r for r in rows if (batch,c,u)==(r['batch'],r['course'],r['student'])]
                assert len(sub)==len(js)*len(SEEDS[batch])
                for a,b in [(8,376),(88,376),(232,376)]+([(8,'end'),(232,'end'),(376,'end')] if u==MAIN else []):
                    k=f'order_{a}_{b}'
                    ct=Counter(r[k] for r in sub)
                    event=[r for r in sub if r[k]=='flip']
                    record=dict(batch=batch,course=c,student=u,start=a,end=b,decisions=len(sub),participants=people(event))
                    for mode in ('flip','agree','both_zero','early_zero','late_zero'):record[mode]=ct[mode]
                    assert sum(record[k]for k in ('flip','agree','both_zero','early_zero','late_zero'))==len(sub)
                    for choice in VOTES:
                        record[choice+'_right']=sum((2*r[choice]-1)*r['gap_'+str(b)]>0 for r in event)
                    record['revised']=sum(r['revised']for r in event)
                    if u==MAIN and b==376:
                        record['end_kept']=sum(r['order_376_end']=='agree'for r in event)
                        record['end_lost']=sum(r['order_376_end']=='flip'for r in event)
                        record['end_tie']=sum(r['gap_end']==0 for r in event)
                        assert record['end_kept']+record['end_lost']+record['end_tie']==len(event)
                    counts.append(record)
                if u!=MAIN:continue
                for name,q in [('all',sub),('revised',[r for r in sub if r['revised']]),('cross',[r for r in sub if r['order_8_376']=='flip'])]:
                    ct=Counter(r['outcome'] for r in q)
                    summary=dict(batch=batch,course=c,subset=name,decisions=len(q),people=people(q))
                    for mode in TRADE:
                        summary[mode]=ct[mode]
                        summary[mode+'_people']=people(r for r in q if r['outcome']==mode)
                    assert sum(summary[k]for k in TRADE)==len(q)
                    impacts.append(summary)
    return counts,impacts

def output(phase,path):
    rows=[r for h in groups(phase)for r in read_records(h)]
    counts,impacts=statistics(rows)
    for tag,items in [('records',rows),('frequency',counts),('impact',impacts)]:
        table(path/(tag+'.csv'),items)
    print(phase,len(rows),'branch comparisons, same examination. Identical denominators checked.')

def report(phase,path):
    folder=ROOT/'review/crossover'/phase
    rows=load(folder/'records.csv')
    assert len(rows)==sum(len(SEEDS[h]) for h in groups(phase))*36
    counts=load(folder/'frequency.csv')
    impacts=load(folder/'impact.csv')
    def heading(r):return [BNAME[r['batch']],r['course']]
    def reversal(r):
        return [r['decisions'],r['early_zero'],r['late_zero'],r['both_zero'],r['agree'],r['flip'],r['participants'],*[r[k+'_right']for k in VOTES]]
    cols=['决定','只早平','只后平','都平','同向','反向','反向个体','短判中','长判中','历史中']
    doc=['# 固定题目与指标后，领先的路径会不会被反超',
       '[总报告](REPORT.md) · [统计口径](../review/CROSSOVER.md) · [分支明细](../review/crossover/'+phase+'/records.csv)',
       '第 8 步的短判看训练内部 A 的逐位结果。若拿它和第 376 步的盲测整题比较，差异也可能来自试卷或计分。这里把两条分支在同一份盲测卷上的整题正确数互相比较。双运算用 L，换课用新任务的混合长题。考卷全程不给模型，决策按当时实际可用的观测作出。晚换课前两轮尚未学习新任务，因此单列。',
       '整题数相同记为平。只早平、只后平、都平、同向、反向互斥。严格反向要求先前落后的一路后来领先。后三列只在这些严格反向中统计当时短判、长试训和加入个人历史的选择命中数。用反向次数作分母，零次表示没有机会判断。数的是选择次数，每个体最多贡献四次。它们不能当作独立样本。',
       '## 同一对分支学习到第 376 步',
       '下表均为主 CRA。末列看这些反向案例在继承该选择并自然训练完毕后的方向。保留表示第 376 步领先的一路在最终仍领先。平表示最终差消失。再反表示原本落后的一路到最后又落后了。',
       md(['批','课程','从第几步',*cols,'终局保留/平/再反'],[
           [*heading(r),r['start'],*reversal(r),'/'.join(r[k]for k in ('end_kept','end_tie','end_lost'))] for r in counts if r['end']=='376'and r['student']==MAIN]),
       '## 同一次改图到整段训练结束',
       '把主 CRA 的早期顺序与同一决定的两条终局作比较。一个终局来自原始学习，另一个只反转那次选择并继续训练。两条路径都可以做后面的决定，剩余可用更新次数可能改变。这里估计的是回到当时改选一路的完整后果。',
       md(['批','课程','从第几步',*cols],[[*heading(r),r['start'],*reversal(r)] for r in counts if r['end']=='end']),
       '## 其他能力有没有被牺牲',
       '逐次比较原路径相对反转路径。双运算看 L、X、R、CL，换课看新混合、旧 L 和 R。严格改善表示至少一项提高且各项不下降。严格受损反之。历史改判表示主方法与只看第 232 步的规则给出不同选择。每格为决定数 / 涉及的个体数，一个人不同轮可能分属不同结果。第三个子集只看同卷第 8 到第 376 步严格反向。',
       md(['批','课程','范围','决定','个体','严格改善','全平','严格受损','有得有失'],[
          [*heading(r),{'all':'全部','revised':'历史改判','cross':'同卷反向'}[r['subset']],r['decisions'],r['people'],*[r[k]+'/'+r[k+'_people']for k in TRADE]] for r in impacts]),
       '## 两个同图 Transformer',
       '两者也按照本人经历给出选择。这里展示各自分支从 8 步到 376 步的反转。同一训练个体的候选来自同一起点，跨架构没有假设特征或梯度相同。Transformer 没有终局单点反转。全部三个时点的对照见[完整记录](../review/crossover/'+phase+'/frequency.csv)。',
       md(['批','课程','模型',*cols],[[*heading(r),compact(r['student']),*reversal(r)] for r in counts if r['end']=='376' and r['start']=='8' and r['student']!=MAIN]),
       '这些表是补充描述。分母较小时，少数成功案例不足以说明稳定区分短期速度与长期潜力。正式结论只按[预登记](../cfg/PREREGISTRATION.md)的种子级检验判断。']
    textfile(path/'CROSSOVER.md','\n\n'.join(doc))

if __name__=='__main__':
    {'count':output,'report':report}[sys.argv[1]](sys.argv[2],Path(sys.argv[3]))
