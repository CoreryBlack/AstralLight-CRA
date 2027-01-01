"""Paired seed-level statistics. No resampling of individual tasks or cognitive units."""
from endpoints import *
from legacy import load,table
from collections import defaultdict
from statistics import mean
def summarize(vectors,tests=False):
    lines=[' '.join([str(int(tests))]+list(map(str,x)))for x in vectors]
    if not lines:return []
    result=sp.run([ENGINE/'paired',str(C['stats_seed']),str(C['bootstrap'])],input='\n'.join(lines)+'\n',text=True,capture_output=True,check=True)
    rows=[list(map(float,x.split(',')))for x in result.stdout.splitlines()]
    assert len(rows)==len(vectors)
    return rows
def holm(p):
    ans=[0.]*len(p);top=0.
    for i,k in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        top=max(top,min(1.,(len(p)-i)*p[k]));ans[k]=top
    return ans

def numbers(d):
    n={}
    for k,v in d.items():
        if v and k not in ('seed','method','task','budget','mode'):
            try:n[k]=float(v)
            except ValueError:pass
    return n
def empirical(seed,folder):
    def data(name):
        rows=load(folder/(name+'.csv'))
        assert all(int(r['seed'])==seed for r in rows)
        return rows
    scores={(r['budget'],r['method'],r['mode']):numbers(r)for r in data('scores')}
    resources={(r['budget'],r['method']):numbers(r)for r in data('resources')}
    usage={(r['budget'],r['method']):numbers(r)for r in data('inference') if r['mode']=='final'}
    trials=defaultdict(list);effects=defaultdict(list)
    retention=defaultdict(dict)
    for r in data('retention'):
        n=numbers(r);m=n['n']
        retention[r['budget'],r['method']].update({k+'_'+r['metric']:n[k]/m for k in ('lost','gained','solved','still')})
    for r in data('choices'):trials[r['budget'],r['method']].append(numbers(r))
    for r in data('inversions'):effects[r['task']].append(numbers(r))
    records={};trajectory=[]
    assert set(resources)==set(usage)==set(jobs())
    for b,m in jobs():
        t=task(m);key=b,m;final=scores[b,m,'final'];r=resources[key]
        vals=dict(final,**r,**retention[key])
        for k in ('inst','seconds','rss','cache','features'):vals['infer_'+k]=usage[key][k]
        for k in ('L','X','R','CL','new_Mixed'):
            if k in final:vals[k+'_per_G']=final[k]*1e9/r['instructions']
        if (b,m,'seen')in scores:vals.update(scores[b,m,'seen'])
        for probe in interventions(b,m):
            alt=scores[b,m,probe]
            for k in ('H3','L','Mixed','X','CL','R','XR','old_L','old_H3','new_H3','new_Mixed'):
                if k in alt:
                    vals[probe+'_'+k]=alt[k];vals['gain_vs_'+probe+'_'+k]=final[k]-alt[k]
        z=trials[key]
        if z:
            assert len(z)==4
            vals.update(B_regret=mean(a['regret']for a in z),B_mse=mean(a['mse']for a in z),
                fast_regret=mean(a['regret_fast']for a in z),post_regret=mean(a['regret_post']for a in z),post_mse=mean(a['mse_post']for a in z),
                post_diff=mean(a['changes']!=a['post']for a in z),quick_diff=mean(a['changes']!=a['fast']for a in z),
                reversals=sum(a['reversal']for a in z),correct_reversals=sum(a['reversal']*(a['changes']==a['B']) for a in z),
                signed_cases=sum(a['B_sum']!=0 for a in z),signed_right=sum(a['B_sum']!=0 and a['changes']==a['B']for a in z),
                agreeing=sum(a['B_sum']*a['immediate']>0 for a in z),
                forecast_shifts=sum(a['policy_change']>1e-10 for a in z),
                positive_decisions=sum(a['changes']for a in z),any_edit=float(any(a['changes']for a in z)),
                mean_forecast_change=mean(a['policy_change']for a in z[1:]),
                before_last=mean(a['regret']for a in z[:2]),after_last=mean(a['regret']for a in z[2:]))
        if m==primary(t) and b=='K':
            flips=effects[t]
            assert len(flips)==4
            for k in (['H3','L','R','X','CL']if t=='math'else['old_H3','old_L','R','new_H3','new_Mixed']):
                for how in ('flip-each','single-Quick','single-Post'):
                    rule={'single-Quick':'fast','single-Post':'post'}.get(how)
                    gain=mean(a[k]*int(not rule or a['actual']!=a[rule])for a in flips)
                    vals[how+'_'+k]=final[k]-gain
                    vals['benefit_'+how+'_'+k]=gain
        main='L'if t=='math'else'new_Mixed'
        grid=['warm','point0','point1','point2','point3','final']
        if not m in C['reference']:
            perf=[scores[b,m,p][main]for p in grid]
            labels=[512,640,768,896,1024,1024] if t!='late'else [256,384,512,768,1024,1024]
            trained=[0,128,256,384,512,512]if t=='math'else[128,224,320,416,512,512]
            # Snapshot-level learning. The repeated last x denotes extra computation,
            # not new observations. No interpolation of a feedback threshold.
            seen=[y+x for x,y in zip(labels,trained)]
            vals['pre_tail_score']=perf[-2]
            vals['prefix_mean']=mean(perf[:5])
            vals['threshold90']=int(max(perf)>=.90)
            vals['threshold90_feedback_or_censored']=next((n for n,a in zip(seen,perf)if a>=.90),1536)
            if vals['threshold90']:
                vals['threshold90_feedback_if_hit']=next(n for n,a in zip(seen,perf)if a>=.90)
            if z:
                for i,record in enumerate(z):
                    vals['regret_at_'+str(i+1)]=record['regret']
            for i,p in enumerate(grid):
                dynamic={k:v for k,v in scores[b,m,p].items()if k in ('L','H3','R','Near','Mixed','old_H3','old_L','new_Mixed','new_H3','new_Legal3')}
                paid=r['instructions']if p=='final'else None if not z else (z[0]['start']if i==0 else z[i-1]['end'])
                trajectory.append(dict(seed=seed,budget=b,method=m,task=t,point=p,math=labels[i],wm=trained[i],seen=seen[i],paid=paid,**dynamic))
                if p=='point3':
                    for k,val in dynamic.items():
                        vals['before_tail_'+k]=val;vals['tail_gain_'+k]=final[k]-val
        if m.endswith('007')or m.endswith('-Trace'):
            for k in ('H3','L','R'):vals['mid_'+k]=scores[b,m,'mid'][k]
        records[b,m]=vals
    return records,trajectory

def estimate(rows):
    assert len(rows)>1
    maps=[v for _,v in rows]
    panels=[];vectors=[]
    for b,m in jobs():
        keys=sorted(set.union(*(set(r[b,m])for r in maps)))
        for k in keys:
            v=[r[b,m][k]for r in maps if k in r[b,m]]
            if not v:continue
            row=dict(budget=b,task=task(m),method=m,metric=k,n=len(v),minimum=min(v),maximum=max(v))
            if len(v)==1:row.update(mean=v[0])
            elif min(v)==max(v):row.update(mean=v[0],sd=0.,lo=v[0],hi=v[0])
            else:vectors.append(v)
            panels.append(row)
    values=iter(summarize(vectors))
    for r in panels:
        if 'mean'not in r:
            avg,sd,lo,hi,_=next(values);r.update(mean=avg,sd=sd,lo=lo,hi=hi)
    assert next(values,None)is None
    return panels

def comparisons(rows):
    seeds,maps=zip(*rows)
    assert len(set(seeds))==len(seeds)
    assert dump(hypotheses())==(ROOT/'cfg/tests.json').read_bytes()
    flat=[];case=[];alltests=[];buckets=defaultdict(list)
    for b in C['budgets']:
        for group,t,k,other,margin,direction in hypotheses():
            if group=='terminal' and b!='K':continue
            m=primary(t)
            left=[];right=[]
            for dataset in maps:
                r=dataset[b,m];left.append(r[k])
                if group=='forecast':
                    val=r[{'vote-Quick':'fast_','vote-Post':'post_'}[other]+k[2:]]
                elif group=='terminal':
                    val=r[other+'_'+k]
                else:val=dataset[b,other][k]
                right.append(val)
            delta=[direction*(a-v)for a,v in zip(left,right)]
            x=dict(budget=b,group=group,task=t,metric=k,baseline=other,direction=direction,margin=margin)
            case.extend(dict(x,seed=seed,primary=a,comparison=v,difference=d)for seed,a,v,d in zip(seeds,left,right,delta))
            alltests.append([v+margin for v in delta])
            buckets[b,group].append(len(flat))
            flat.append(dict(x,n=len(delta),primary=mean(left),comparison=mean(right),
                win=sum(d>1e-12 for d in delta),tie=sum(abs(d)<=1e-12 for d in delta),loss=sum(d< -1e-12 for d in delta)))
    for r,(av,std,lo,hi,p)in zip(flat,summarize(alltests,True)):
        v=r['margin']
        r.update(difference=av-v,sd=std,lo=lo-v,hi=hi-v,p=p)
    for ids in buckets.values():
        for i,q in zip(ids,holm([flat[k]['p'] for k in ids])):
            r=flat[i];h=-r['margin']
            r.update(holm=q,decision='pass'if q<.05 and r['lo']>h else'below'if q<.05 and r['hi']<h else'open')
    return flat,case
def summarize_batch(source,dest,phase):
    dest.mkdir(parents=True)
    lines=[];obs=[]
    for s in SEEDS[phase]:
        vals,run=empirical(s,source/phase/str(s))
        lines.append((s,vals));obs.extend(run)
    table(dest/'trajectories.csv',obs)
    table(dest/'by_seed.csv',[dict(seed=s,budget=b,task=task(m),method=m,**r)for s,vals in lines for (b,m),r in vals.items()])
    estimates=estimate(lines)
    table(dest/'estimates.csv',estimates)
    paired,samples=comparisons(lines)
    table(dest/'comparisons.csv',paired);table(dest/'paired.csv',samples)
    print(phase,'individuals',len(lines),'cells',len(estimates),'paired',len(paired),flush=True)
if __name__=='__main__':
    phase=sys.argv[1];source=Path(sys.argv[2]);dest=Path(sys.argv[3])
    if phase!='dev':verify_sources()
    for h in BATCHES if phase=='all'else [phase]:
        summarize_batch(source,dest/h,h)
