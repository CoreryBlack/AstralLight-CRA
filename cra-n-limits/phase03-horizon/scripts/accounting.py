"""Secondary identity and opportunity diagnostics. No new accuracy test, classification or deployment."""
from publication import *
from guard import World
from stats import summarize
from itertools import chain

BASIS=['Long@Free','LongContrast@Free','LongContrast@ScopeHold','LongContrast@ScopePost',MAIN]
SLICE=['initial','objective','branch','later','residual']
def suite(t):return ['L','X','R','CL']if t=='math'else['old_L','new_Mixed','R']
def marks(t):return suite(t)+(['H3'] if t=='math'else['old_H3','new_H3'])
def deltas(d,h,root):
    rows=[];est=[]
    for b in C['budgets']:
        for t in TASKS:
            names=(['Locked-Trace']if t=='math'else [])+BASIS
            cols=SLICE if t=='math'else SLICE[1:]
            for k in marks(t):
                fields=[d.indiv(h,t,k,m,b) for m in names+['Long@ScopeDelayed']]
                for s,seq in zip(SEEDS[h],zip(*fields)):
                    *v,off=seq
                    out=dict(budget=b,task=t,metric=k,seed=s)
                    total=v[-1]-v[0]
                    terms=dict(zip(cols,[a-z for z,a in zip(v,v[1:])]))
                    assert abs(sum(terms.values())-total)<1.e-12
                    q=v[-4]-v[-5];z=v[-1]-off
                    rows.append(dict(out,**terms,prior=v[0],final=v[-1],change=total,
                        loss_fixed=q,loss_delayed=z,interaction=z-q))
    keys=[];arr=[]
    for (b,t,k),group in blocks(rows,['budget','task','metric']).items():
        for f in ['prior','final','change',*SLICE,'loss_fixed','loss_delayed','interaction']:
            if f not in group[0]:continue
            v=[r[f]for r in group]
            assert len(v)==len(SEEDS[h])
            keys.append(dict(budget=b,task=t,metric=k,term=f,n=len(v),positive=sum(x>0 for x in v),negative=sum(x<0 for x in v)))
            arr.append(v)
    for key,summary in zip(keys,summarize(arr)):
        a,b,c,e,_=summary;est.append(dict(key,mean=a,sd=b,lo=c,hi=e))
    table(root/h/'decomposition.csv',rows);table(root/h/'terms.csv',est)
def diagnostic(d,h,root):
    rows=[];combined=[]
    for b in C['budgets']:
        for t in TASKS:
            subjects=[MAIN,*MIRROR,*PEERS,*CASUAL,'Long@Free','Long@ScopeDelayed']
            if t=='math':subjects+=SHORT
            for m in subjects:
                for s,v in zip(SEEDS[h],d.by[h][b,label(t,m)]):
                    items={k:int(float(v[k])==1.) for k in suite(t)}
                    rec=dict(seed=s,task=t,budget=b,method=label(t,m),all_correct=int(all(items.values())),
                        **{'full_'+k:z for k,z in items.items()})
                    rows.append(rec)
    for (t,b,m),v in blocks(rows,['task','budget','method']).items():
        x=[r for r in rows if r['task']==t and r['budget']==b and r['method']==primary(t)]
        assert len(x)==len(v)==len(SEEDS[h])
        total=Counter()
        for a,z in zip(x,v):
            assert a['seed']==z['seed']
            total[a['all_correct'],z['all_correct']]+=1
        combined.append(dict(task=t,budget=b,method=m,n=len(x),own=sum(r['all_correct']for r in v),
            both=total[1,1],primary_only=total[1,0],other_only=total[0,1],neither=total[0,0]))
    table(root/h/'joint.csv',rows);table(root/h/'paired.csv',combined)
def errors(h,s):
    path=RAW/h/f'{s}.zip';z,idx,read=read_track(path)
    with z:first,other=[World(s,n,lambda k:read('data/'+k))for n in ('first','machine')]
    names={}
    for t in TASKS:
        m=primary(t);names[m]=t
        for j in range(4):names[m.replace('Scope','ScopeFlip'+str(j))]=t
    seen=defaultdict(set)
    with gzip.open(ROOT/'evidence'/h/str(s)/'errors.csv.gz','rt')as f:
        for r in csv.DictReader(f):
            if r['budget']!='K'or r['mode']!='final'or r['method']not in names:continue
            typ=int(r['kind']);n=int(r['question']);metric=None
            if typ==1 and n>=64:metric='R'
            if typ==3:metric='X'
            if typ in (0,2,5,6):
                v=(other if typ==6 else first).truth[n][0]
                metric={(0,2):'L',(2,2):'CL',(5,2):'old_L',(6,3):'new_Mixed'}.get((typ,v))
            if metric:seen[r['method'],metric].add(n)
    return seen
def chances(d,h,root):
    evidence=[];records=[]
    sizes={'L':144,'R':160,'X':160,'CL':144,'old_L':72,'new_Mixed':48}
    for s in SEEDS[h]:
        misses=errors(h,s)
        for t in TASKS:
            m=primary(t)
            sample=[r for r in d.addon(h,t,'contrasts')if int(r['seed'])==s]
            assert len(sample)==4
            cases=[]
            for r in sample:
                i=int(r['round']);f=m.replace('Scope','ScopeFlip'+str(i))
                cs=dict(seed=s,task=t,position=i,quick=int(r['quick']),post=int(r['post']),actual=int(r['chosen']),
                    revised=int(r['post']!=r['chosen']))
                score=float(r['fast_score'])
                for name,key in [('B','b_actual'),('later','gap_376'),('end','terminal_gap')]:
                    cs['conflict_'+name]=int(score*float(r[key])<0)
                    cs['decided_'+name]=int(float(r[key])!=0)
                    cs['right_'+name]=int((2*cs['actual']-1)*float(r[key])>0)
                cs['early_silent']=int(score==0)
                cs['first_contrary']=next((j for j in (8,88,232,376) if score*float(r['gap_'+str(j)])<0),0)
                for k in suite(t):
                    kept=misses[f,k]-misses[m,k];lost=misses[m,k]-misses[f,k]
                    diff=(len(kept)-len(lost))/sizes[k]
                    assert abs(diff-float(r['chosen_minus_flip_'+k]))<1e-12
                    cs.update({k+'_saved':len(kept),k+'_lost':len(lost),k+'_delta':diff,
                               k+'_saved_ids':' '.join(map(str,sorted(kept))),k+'_lost_ids':' '.join(map(str,sorted(lost)))})
                cases.append(cs);evidence.append(cs)
            net=[v[base(t)+'_delta']for v in cases]
            acc=dict(seed=s,task=t,could_improve=int(min(net)<0),could_harm=int(max(net)>0),flat=int(min(net)==max(net)==0),
                revisions=sum(z['revised']for z in cases))
            for target in ('B','later','end'):
                conflicts=[r for r in cases if r['conflict_'+target]]
                acc[target+'_conflicts']=len(conflicts)
                acc[target+'_correct']=sum(r['right_'+target]for r in conflicts)
                acc[target+'_ties']=sum(1-r['decided_'+target]for r in cases)
            for key in suite(t):
                for op in ('saved','lost'):
                    raw=key+'_'+op
                    acc['revised_'+raw]=sum(r[raw]for r in cases if r['revised'])
            records.append(acc)
    table(root/h/'question_changes.csv',evidence)
    table(root/h/'opportunities.csv',records)

def run(phase,dest):
    d=Paper(phase,ROOT/'reports')
    for h in d.batches:
        deltas(d,h,dest);diagnostic(d,h,dest);chances(d,h,dest)
        print(h,'contributions, paired full-success counts, and corrected per-item inversion losses verified',flush=True)
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))

