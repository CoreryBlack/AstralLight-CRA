"""Fixed-offer interventions. Results never enter any training call or the ranked analysis."""
from publication import *
from itertools import chain
EXE=ROOT/'review/influence/cra-history-audit'
def batch_records(batch,root):
    lines=[];contributions=[];observations=[];summary=[];subsets=[]
    for _,s,path in list_seeds(batch):
        z,mapping,read=read_track(path)
        queue=[];meta=[]
        with z:
            for t in TASKS:
                for m in [v+primary(t)for v in BASES]:
                    prefix='jobs/K-'+m+'/'
                    item=lambda f:json.loads(read(prefix+f))
                    steps=[]
                    for j in range(4):
                        commit=item('r'+str(j)+'/commit.json')
                        b=item('r'+str(j)+'/feedback.json')
                        assert commit['policy']=='Delayed' and b['chosen']==commit['decision']['change']
                        steps.append(dict(decision=commit['decision'],effect=b['effect']))
                    queue.append(dict(steps=steps,history=item('history.json')))
                    meta.append((t,m))
        response=sp.run([EXE],input=b''.join(dump(x)+b'\n'for x in queue),capture_output=True)
        if response.returncode:raise RuntimeError(response.stderr[:2000])
        predictions=list(map(json.loads,response.stdout.splitlines()))
        assert len(predictions)==len(queue)==9
        flips={(r['method'],int(r['position'])):r for r in load(ROOT/'evidence'/batch/str(s)/'inversions.csv')}
        for (t,m),rec,acts in zip(meta,queue,predictions):
            for j,(raw,a) in enumerate(zip(rec['steps'],acts)):
                real=raw['decision'];actual=int(a['chosen']);point=sum(raw['effect'])/4
                post=real['scores'][2]/4
                assert len(a['parts'])==len(a['coef'])==j==a['prior']
                assert actual==int(real['change'])and post==a['controls'][0]['score']
                cost=float(flips[m,j][base(t)])if m==primary(t)else None
                prim=dict(seed=s,method=m,task=t,position=j,rank=a['rank'],outside=a['outside'],
                    post=post,forecast=a['score'],B=point,actual=actual,actual_minus_inverted=cost)
                observations.append(dict(**prim,bias=a['score']-post,correct=int((actual*2-1)*point>0),
                    total_adjustment=sum(abs(sum(q)/4) for q in a['parts']),**{'coefficient_'+str(k):v for k,v in enumerate(chain.from_iterable(real['loadings']))}))
                for n,(w,inc) in enumerate(zip(a['coef'],a['parts'])):
                    contributions.append(dict(**prim,source=n,weight=w,impact=sum(inc)/4,
                        new_seq=inc[0],new_memory=inc[1],old_seq=inc[2],old_memory=inc[3]))
                assert abs(post+sum(sum(q)/4 for q in a['parts'])-a['score'])<1e-12
                for control in a['controls']:
                    alt=int(control['change']);diff=actual!=alt
                    bars=dict(**prim,control=control['edit'],alt=alt,alt_score=control['score'],changed=int(diff),
                        B_gain=point*(actual-alt),net_effect=cost*diff if cost is not None else None)
                    lines.append(bars)
    for t in TASKS:
        for m in [v+primary(t) for v in BASES]:
            pick=[v for v in lines if v['method']==m]
            assert len(pick)==len(SEEDS[batch])*34
            for j in range(4):
                xs=[y for y in observations if y['method']==m and y['position']==j]
                assert len(xs)==len(SEEDS[batch])
                subsets.append(dict(task=t,method=m,position=j,n=len(xs),rank=mean(y['rank']for y in xs),
                        outside=mean(y['outside']for y in xs),zero=sum(y['outside']==0. for y in xs),
                        abs_bias=mean(abs(y['bias'])for y in xs),magnitude=mean(y['total_adjustment']for y in xs)))
            for l in range(3):
                for (edit,),part in blocks([v for v in pick if v['position']>=l],['control']).items():
                    flips=[v for v in part if v['changed']]
                    x=dict(task=t,method=m,history_at_least=l,control=edit,n=len(set(v['seed']for v in part)),
                        cases=len(part),people=len(set(v['seed']for v in flips)),changed=len(flips),
                        score_change=mean(abs(v['forecast']-v['alt_score'])for v in part))
                    for k in (['B_gain','net_effect']if m==primary(t)else['B_gain']):
                        positive=sum(v[k]>0 for v in flips);negative=sum(v[k]<0 for v in flips)
                        x.update({k:mean(v[k]for v in part),k+'_better':positive,k+'_worse':negative,k+'_same':len(flips)-positive-negative})
                    if edit=='toggle_accept':assert not flips and not x['score_change']
                    if edit=='none':
                        comp=next(v for v in load(ROOT/'review/dissection'/batch/'summary.csv')if v['method']==m and v['target']=='b_actual' and v['subset']=='all')
                        if not l:assert int(comp['revisions'])==len(flips)
                    summary.append(x)
    for key,values in [('interventions',lines),('sources',contributions),('observations',observations),('summary',summary),('rank',subsets)]:
        table(root/batch/(key+'.csv'),values)
    print(batch,len(observations),'decisions',len(lines),'temporary interventions',len(contributions),'historical effects',flush=True)
if __name__=='__main__':
    verify_sources()
    for batch in groups(sys.argv[1]):batch_records(batch,Path(sys.argv[2]))

