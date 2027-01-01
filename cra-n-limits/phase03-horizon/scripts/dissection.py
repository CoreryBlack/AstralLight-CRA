"""Descriptive post-lock analyses, quarantined from any training or selection.
Inputs are sealed archives and independent scores. No test or ranking changes."""
from panel import TASKS,primary
from common import ROOT,C,SEEDS,BATCHES,sha,sys,json,Path
from legacy import table,load
from collections import defaultdict
from statistics import mean

TIMES=(8,88,232,376)
VOTES=('quick','post','chosen')
STUDENTS=('', 'Tf', 'TfPrior')
def rows(path):
    return load(path)
def terminal(t):return 'L' if t=='math' else 'new_Mixed'
def outcome_fields(t):return (['H3','L','X']if t=='math'else['old_L','old_H3','new_Mixed','new_H3'])+['R','XR']
def sg(n):return (n>0)-(n<0)
def add_stratum(base,criteria):
    clusters=defaultdict(list)
    for r in base:clusters[tuple(r[k]for k in criteria)].append(r)
    return [(dict(zip(criteria,k)),v)for k,v in clusters.items()]
def mark(v):
    return dict(wins=sum(d>0 for d in v),ties=sum(d==0 for d in v),losses=sum(d<0 for d in v),gain=mean(v))
def study(batch,where,main,samples):
    decisions=[];records=[];profiles=[];counts=[];classes=[];routes=[];pairings=[]
    for s in SEEDS[batch]:
        root=samples/batch/str(s)
        p=json.loads((root/'proof.json').read_bytes())
        assert p['predictions']==288 and p['derived']['checked']==2208
        comparisons=rows(root/'contrasts.csv')
        arms={(x['method'],int(x['round']),int(x['updates']),int(x['arm'])):x for x in rows(root/'branches.csv')}
        assert len(arms)==288 and len(comparisons)==36
        files=main/batch/str(s)
        inv={(x['method'],int(x['position'])):x for x in rows(files/'inversions.csv')}
        choices={(x['method'],int(x['round'])):x for x in rows(files/'choices.csv')if x['budget']=='K'}
        results={(x['method'],x['mode']):x for x in rows(files/'scores.csv')if x['budget']=='K'}
        weights={(x['method'],x['mode']):x for x in rows(files/'inference.csv')if x['budget']=='K'}
        states={(x['method'],int(x['point'])):x for x in rows(files/'structures.csv')if x['budget']=='K'}
        cost={x['method']:x for x in rows(files/'resources.csv')if x['budget']=='K'}
        for r in comparisons:
            t,m,j=r['task'],r['method'],int(r['round'])
            assert m in [pre+primary(t)for pre in STUDENTS] and int(r['seed'])==s
            h=choices[m,j]
            for k,key in zip(VOTES,('fast','post','changes')):
                assert r[k]==h[key]
            assert abs(float(r['b_actual'])*4-float(h['B_sum']))<1.e-12
            assert int(h['prior'])==j
            for key,var in zip(('immediate','direct','forecast'),('fast_score','late_score','forecast')):
                assert abs(float(r[var])-float(h[key]))<1.e-12
            pick=int(r['chosen']);direction=2*pick-1
            assert int(r['route'])==int(h['address'])
            a=arms[m,j,8,0];b=arms[m,j,8,1]
            before=[int(a['route'+str(k)]) for k in (0,1)]
            after=[int(b['route'+str(k)]) for k in (0,1)]
            changed=int(r['route']);assert sum(i!=k for i,k in zip(before,after))==1
            assert before[changed]!=after[changed]
            detail=dict(seed=s,task=t,method=m,round=j,endpoint=terminal(t),context=changed,
                before=''.join(map(str,before)),alternative=''.join(map(str,after)),
                selected=''.join(map(str,[before,after][pick])),prior=j,
                **{k:int(r[k])for k in VOTES},**{k:float(r[k])for k in
                    ('fast_score','late_score','forecast','b_actual','b_new','b_old','b_wm','b_wm_old')})
            for clock in TIMES:
                x,y=[arms[m,j,clock,k] for k in (0,1)]
                for key in outcome_fields(t):
                    gap=float(y[key])-float(x[key]);assert gap==float(r[key+'_'+str(clock)])
                    if key==terminal(t):detail['gap_'+str(clock)]=gap
                    records.append(dict(seed=s,task=t,method=m,round=j,updates=clock,metric=key,
                        base=float(x[key]),edit=float(y[key]),chosen=float((x,y)[pick][key]),
                        quick=float((x,y)[int(r['quick'])][key]),post=float((x,y)[int(r['post'])][key]),gap=gap,
                        selected_minus_rejected=direction*gap))
            if m==primary(t):
                flip=inv[m,j]
                for k,key in zip(VOTES,('fast','post','actual')):assert r[k]==flip[key]
                assert abs(float(flip['effect'])-4*detail['b_actual'])<1.e-12
                for key in (['H3','L','X','R','CL'] if t=='math' else['old_H3','old_L','new_H3','new_Mixed','R']):
                    assert float(flip['actual_'+key])==float(results[m,'final'][key])
                    detail['chosen_minus_flip_'+key]=float(flip[key])
                detail['terminal_gap']=direction*float(flip[terminal(t)])
                detail['terminal_value']=float(flip['actual_'+terminal(t)])
                detail['terminal_flipped']=float(flip['inverted_'+terminal(t)])
            decisions.append(detail)
        for t in TASKS:
            for pre in STUDENTS:
                m=pre+primary(t);sample=[r for r in decisions if r['seed']==s and r['method']==m]
                assert [r['round']for r in sample]==[0,1,2,3]
                for j,trial in enumerate(sample):
                    for point,expected in [(j,trial['before']),(j+1,trial['selected'])]:
                        y=states[m,point]
                        assert y['left']+y['right']==expected
                assert states[m,5]['left']+states[m,5]['right']==sample[-1]['selected']
                v=results[m,'final'];u=results[m,'plain']
                route=dict(seed=s,task=t,method=m,endpoint=terminal(t),accepted=sum(r['chosen']for r in sample),
                    spent=cost[m]['decision_window'],tail=cost[m]['tail'],visits=sum(r['selected']!='00' for r in sample),
                    path='/'.join(['00']+[r['selected']for r in sample]),active_final=sum(map(int,sample[-1]['selected'])))
                for key in outcome_fields(t)+['CL']:
                    if u.get(key):route['vs_plain_'+key]=float(v[key])-float(u[key])
                routes.append(route)
                for alt in (['Post'] if pre else ['Post','Quick','Hold','DelayFrozen','DelayShuffled','DelayNegated']):
                    target=m.removesuffix('Delayed')+alt
                    z=results[target,'final']
                    plan=[int(choices[target,j]['changes'])for j in range(4)]
                    same=all(x['chosen']==v for x,v in zip(sample,plan))
                    if same:assert all(choices[m,j]['address']==choices[target,j]['address']for j in range(4))
                    pair=dict(seed=s,task=t,method=m,control=alt,same_plan=int(same),plan=''.join(map(str,plan)),
                        same_last_graph=int(all(states[m,5][k]==states[target,5][k]for k in ('graph','left','right'))),
                        same_pre_tail=int(weights[m,'point3']['checkpoint']==weights[target,'point3']['checkpoint']),
                        tail_gap=int(cost[m]['tail'])-int(cost[target]['tail']),
                        same_final=int(weights[m,'final']['checkpoint']==weights[target,'final']['checkpoint']))
                    for key in outcome_fields(t)+['CL']:
                        if z.get(key):pair[key]=float(v[key])-float(z[key])
                    pair['difference']=pair[terminal(t)]
                    if same:
                        assert pair['same_pre_tail'] and pair['same_last_graph'],(s,m,alt,pair)
                        if not pair['tail_gap']:assert pair['same_final']
                    if pair['same_final']:assert not pair['difference']
                    pairings.append(pair)
    n=len(SEEDS[batch])
    for group,entries in add_stratum(records,['task','method','updates','metric']):
        assert len(entries)==4*n
        for j in [-1,0,1,2,3]:
            a=[r for r in entries if j<0 or r['round']==j]
            profiles.append(dict(**group,round=j,n=n,decisions=len(a),**{
                k:mean(x[k]for x in a)for k in ('base','edit','quick','post','chosen','gap','selected_minus_rejected')}))
    examples=[]
    for g,line in add_stratum(decisions,['task','method']):
        assert len(line)==4*n
        outcomes=['b_actual','gap_376']
        if g['method']==primary(g['task']):outcomes+=['terminal_gap']
        for out in outcomes:
            for a in line:
                x=a['fast_score'];y=a[out]
                entry=dict(**g,seed=a['seed'],round=a['round'],target=out,
                    difference=y,fast_score=x,B=a['b_actual'],gap_376=a['gap_376'],
                    strict_reversal=int(x*y<0),no_early_signal=int(x==0),no_effect=int(y==0),
                    revision=int(a['chosen']!=a['post']),**{k:a[k]for k in VOTES})
                for k in VOTES:
                    entry[k+'_gain']=(2*a[k]-1)*y
                    entry[k+'_best']=int(entry[k+'_gain']>0)
                    entry[k+'_regret']=max(0.,-entry[k+'_gain'])
                classes.append(entry)
            sub=[r for r in classes if r['method']==g['method']and r['target']==out]
            for tag,group in [('all',sub),('reversal',[r for r in sub if r['strict_reversal']]),
                ('revision',[r for r in sub if r['revision']]),
                ('later',[r for r in sub if r['round']>=2]),('B_conflict',[r for r in sub if r['B']*r['difference']<0])]:
                info=dict(**g,target=out,subset=tag,n=len(set(r['seed']for r in group)),decisions=len(group),
                    early_tie=sum(r['no_early_signal']for r in group),reversals=sum(r['strict_reversal']for r in group),
                    ties=sum(r['no_effect']for r in group),revisions=sum(r['revision']for r in group),
                    tiny_nonzero=sum(0<abs(r['difference'])<1.e-12 for r in group))
                for k in VOTES:
                    info[k+'_better']=sum(r[k+'_best']for r in group)
                    info[k+'_mistakes']=sum(r[k+'_gain']<0 for r in group)
                    if group:info[k+'_mean_regret']=mean(r[k+'_regret']for r in group)
                counts.append(info)
                if tag in ('all','revision'):
                    for sign in [1,-1,0]:
                        first=next((r for r in group if sg(r['chosen_gain'])==sign),None)
                        if first:examples.append(dict(**first,subset=tag,sign=sign))
    for key,entries in (('timeline',records),('averages',profiles),('routes',routes),('contrasts',decisions),
            ('choices',classes),('summary',counts),('path_pairs',pairings),('earliest',examples)):
        table(where/batch/(key+'.csv'),entries)
    print(batch,len(decisions),'comparisons',len(records),'timepoints',len(pairings),'path controls',len(examples),'examples')
if __name__=='__main__':
    for batch in (BATCHES if sys.argv[1]=='all' else [sys.argv[1]]):
        study(batch,Path(sys.argv[2]),ROOT/'evidence',ROOT/'review/paired')

