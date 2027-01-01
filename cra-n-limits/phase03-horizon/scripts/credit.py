"""Independent audit of a chronology. No Rust coefficients, decisions or feedback scores are trusted.
The linear problem is re-solved using a Cholesky factorization and independent loadings.
"""
from panel import *
from math import sqrt, isfinite
def delta(a,b):return [x-y for x,y in zip(a,b)]
def out(x):return [x[j] for j in (0,2,3,4)]
def dot(a,b):return sum(i*j for i,j in zip(a,b))
def vec(v):return [x for row in v for x in row]
def lag(v,k):return [v[k],delta(v[k],v[max(k-1,0)]),delta(v[k],v[0])]
def solve(X,y):
    n=len(X);L=[[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            v=dot(X[i],X[j])+(i==j)-dot(L[i],L[j])
            L[i][j]=sqrt(v)if i==j else v/L[j][j]
    beta=[0.]*n
    for i in range(n):
        beta[i]=(y[i]-dot(L[i],beta))/L[i][i]
    for i in reversed(range(n)):
        beta[i]=(beta[i]-sum(L[k][i]*beta[k]for k in range(i+1,n)))/L[i][i]
    return beta
def near(a,b):
    if type(a) in (int,float,bool):
        assert abs(a-b)<1e-10,(a,b)
    else:
        assert len(a)==len(b),(len(a),len(b))
        for v,w in zip(a,b):near(v,w)
def forecast(history,obs,p):
    slow=p in ('Delayed','DelayFrozen','DelayNegated','DelayShuffled')
    use=slow or p in ('Temporal','FixedAfterTwo','NoLater','Reversed','Calibrated')
    q=vec(lag(obs,2)if use else obs)
    training=[(e['signals'],e['delayed'])for e in history]
    records=[]
    if use:
        for v,b in training+[(obs,None)]:
            if not slow:
                records += [(lag(v,k),out(v[k+1])) for k in range(2)]
            if b is None or p=='NoLater':continue
            if p in ('DelayNegated','Reversed'):b=[-a for a in b]
            records.append((lag(v,2),b))
        if p=='DelayShuffled'and len(records)>1:
            records=[(x,z[1])for (x,_),z in zip(records,records[1:]+records[:1])]
    else:records=training
    prior=0 if slow or p=='Calibrated'else 2 if p=='Residual'else None
    X=[vec(x)for x,y in records]
    y=[delta(v,out(x[prior])) if prior is not None else v for x,v in records]
    z=solve(X,[dot(x,q)for x in X])
    alpha=solve(X,[sum(v)for v in y])
    gain=[int(prior is not None and i//5==prior and i%5!=1)+sum(a*t[i]for a,t in zip(alpha,X)) for i in range(15)]
    pred=[x+sum(k*v[i]for k,v in zip(z,y)) for i,x in enumerate(out(obs[2])if prior is not None else [0.]*4)]
    near(sum(pred),dot(gain,q))
    return pred,z,gain
def hits(actual,truth):
    s,y=truth
    assert len(s)==len(actual['sequences'])==32
    assert all(len(x)==4 and all(0<=a<10 for a in x)for x in actual['sequences'])
    assert len(y)==len(actual['tasks'])and all(0<=i<15 for i in actual['tasks'])
    return {'sequences':[x==z for x,z in zip(s,actual['sequences'])],
        'positions':[i==j for i,j in zip(vec(s),vec(actual['sequences']))],
        'tasks':[x==z for x,z in zip(y,actual['tasks'])]}
def fraction(x,valid=None):
    kept=x if valid is None else [t for t,u in zip(x,valid)if u]
    return sum(kept)/max(len(kept),1)
def mark(raw,novel,prior,mask):
    u=hits(raw['novel'],novel);v=hits(raw['old'],prior)
    return [fraction(u[k])for k in ('sequences','positions','tasks')]+[fraction(v[k],mask[k])for k in ('sequences','tasks')]
def classify(m,f):
    t=task(m);off='Flip'in m
    p=f['policy']
    assert (m.endswith(p) or m.endswith('Direct')and p=='Free')
    assert f['method']==m and f['mixing']==('Scope'in m) and f['joint_start']==(t!='math')
    assert f['tape']==m.startswith('Tape')and f['decay']==('Flat'not in m)
    assert f['arena']==('Away'if'Away'in m else'Home'if'Home'in m else'New')
    assert f['fixed']==('All'if'BothOn'in m else'First'if'SeenOn'in m else'Second'if'OtherOn'in m else'None')
    assert f['flip']==(int(m[m.index('Flip')+4])if off else None)
    assert f['timeline']==([256,384,512,768,1024]if t=='late'else[512,640,768,896,1024])
    assert f['times']==([0,8,16,24,32]if t=='math'else[8,14,20,26,32])
    costs=C['long'if'Long'in m else'medium'if'Mid'in m else'brief']
    assert f['schedule']==[320 if t!='math'else 192,*costs,32]
    assert f['extra_updates']==(4*sum(costs) if p!='Free'else 0)
    assert len(f['checkpoints'])==6 and len(f['rounds'])==4
    return p
def check_branch(s,b,m,f,get,d):
    pname=classify(m,f);fork=pname!='Free';joint=task(m)!='math'
    y=[list(x)for x in chunks(d(lesson(m)+'/feedback'),4)]
    qs=list(records(d(lesson(m)+'/pool')))
    memory=list(d('course/y'))
    windows=Counter(qs)
    def window(i,j):return y[i-32:i],memory[max(j-2,0)*16:j*16]
    def checkfile(key,h):assert sha(get(key))==h,(key,b,m)
    for key,h in [('initial.state','initial'),('final.state','final_state'),('final.life','last_life'),('loss.json','loss'),('history.json','history')]:checkfile(key,f[h])
    assert f['bytes']['history']==8+153*(0 if not fork else 2 if pname in ('FixedAfterTwo','DelayFrozen')else 4)
    sizes=f['bytes']
    expected=4*sizes['max_optimizer']+sum(v for k,v in sizes.items()if k!='max_optimizer')
    expected+=sum(len(d(k))for k in [lesson(m)+'/pool',lesson(m)+'/feedback','course/x','course/y'])
    assert expected==f['peak_train_state']<=C['state']
    def check(k,ck):
        checkfile(k+'.ckpt',ck['hash'])
        assert ck['bytes']==len(get(k+'.ckpt'))<=C['deployment']
        a,g,c=ck['sizes']
        assert a+g<=2407 and 0<=g<=232
        if 'Direct' in m:
            assert (g,c)==(0,0) and ck['graph']is None
        else:
            assert a<=2175 and (m.startswith('Tf')or a==2175) and ck['graph']['memory']
            assert ck['graph']['rule'][0]==('Contrast'if 'Contrast'in m else'Local'if'Local'in m else'Cohesion')
    reports=[];hist=[];learning=[];curr={'math':0,'events':0,'joint':0}
    def segment(z,pos,seen,n,name,idx=-1,arm=-1):
        n0,n1=seen
        assert z['before']==pos and z['seen']==[n0,n1] and len(z['losses'])==n
        for j in range(2):
            assert all(len(w)==2 and isfinite(w[j]) and (w[j]==-1 if not seen[j]else w[j]>=-1e-7)for w in z['losses']),(m,idx,name,j)
        ck={k:pos[k]+n*int(on>0)for k,on in zip(['math','events','joint'],[n0,n1,min(n0,n1)])}
        assert z['after']==ck
        for l in range(0,n,128):
            block=z['losses'][l:l+128]
            learning.append(dict(round=idx,arm=arm,stage=name,offset=l,steps=len(block),math_seen=n0,wm_seen=n1,
                loss_math=sum(v[0]for v in block)/len(block),loss_wm=sum(v[1]for v in block)/len(block)))
        return ck
    def clocks(c):return [c['math'],c['math']+c['events']-c['joint']]
    def graph(x):return (x['graph'],x['interaction'])
    main=json.loads(get('loss.json'))
    assert len(main)==(2 if b=='K'else 3)
    curr=segment(main[0],curr,(f['timeline'][0],f['times'][0]*16),f['schedule'][0],'warm')
    check('warm',f['checkpoints'][0]);assert f['checkpoints'][0]['clock']==clocks(curr)
    first=qs[0][0]
    base_graph,base_mix=graph(f['checkpoints'][0])
    assert base_mix==[f['fixed']=='All' or f['fixed']=='First'and n==first or f['fixed']=='Second'and n!=first for n in range(2)]
    previous_load=None
    for i,r in enumerate(f['rounds']):
        pre=f'r{i}/'
        read=lambda key:json.loads(get(pre+key))
        assert r['index']==i
        for k,n in [('anchor.json','pre'),('a.json','sealed_a'),('b.json','sealed_b'),('before.state','base'),('life.bin','life'),('commit.json','commit'),('feedback.json','receipt')]:
            checkfile(pre+k,r[n])
        if i:assert r['base']==f['rounds'][i-1]['after']and r['clock'][0]==f['rounds'][i-1]['clock'][-1]
        assert len(r['clock'])==5 and all(x<z for x,z in zip(r['clock'],r['clock'][1:]))
        left,end=f['timeline'][i:i+2];j,l=f['times'][i:i+2]
        assert all(windows[q]==1 for q in qs[end-64:end])
        old=window(f['timeline'][0]-32*i if joint else left,8-2*i if joint else j)
        a=window(end-32,l-2);b_truth=window(end,l)
        orig,mask=read('anchor.json');assert mask==hits(orig,old)
        preds=read('a.json')
        assert len(preds)==1+fork and all(len(p)==3 for p in preds)
        score=[[mark(q,a,old,mask)for q in p]for p in preds]
        h=read('commit.json');choice=h['decision'];edit=h['proposal']
        assert h['alternatives']==score and h['policy']==pname and choice['history']==len(hist)
        x=[delta(v,w)for v,w in zip(score[-1],score[0])]
        assert choice['observed']==x
        predictions,weights,loadings=forecast(hist,x,pname)
        near(predictions,choice['forecast']);near(weights,choice['weights']);near(loadings,vec(choice['loadings']))
        values=[x[0][1]or x[0][0],sum(out(x[1])),sum(out(x[2])),sum(predictions),sum(out(x[0]))]
        near(values,choice['scores'])
        for v,k in zip(values,choice['votes']):
            if abs(v)>1e-12 or v==0:assert (v>0)==k or abs(v)<1e-12
        # Exact signed tie convention as specified by the emitted Rust numbers.
        assert choice['votes']==[v>0 for v in choice['scores']]
        quick,_,post,policy,_=choice['votes']
        assert bool(edit)==fork
        if fork:
            assert edit['old']==base_graph
            g=stream(f['seed']^0x4f172033be25^((i+1)*0x8856ce71))
            next(g)
            assert edit['coin']==(next(g)%2==0)and edit['flip']==(next(g)%2==0)
            if f['mixing']:
                pool=qs[left:end-64]
                j0=next(stream(f['seed']^((i+29)*0x53cc72f32de01f)))%len(pool)
                assert edit['operation']=='Interaction'and edit['address']==pool[j0][0]and edit['options']==len(set(k for k,_ in pool))
                assert edit['old']==edit['next']and edit['inherited']==232
            else:assert edit['old']!=edit['next']and 0<=edit['address']<edit['options']
        called={'Free':False,'Hold':False,'First':i==0,'Quick':quick,'Post':post,'Coin':edit and edit['coin']}.get(pname,policy)
        assert choice['change']==(bool(called)^(f['flip']==i))
        # Only now consume B, after reconstructing the old commitment.
        observed=[mark(q,b_truth,old,mask)for q in read('b.json')]
        assert len(observed)==len(preds)
        actual=delta(out(observed[-1]),out(observed[0]))
        effect=sum(actual);vote=effect>0
        expected=int(vote if pname=='Hindsight'else choice['change'])
        assert read('feedback.json')==dict(effect=actual,chosen=expected,alternatives=observed,hindsight=vote)
        assert r['chosen']==expected
        branch,unified=read('loss.json')
        assert len(branch)==len(preds)
        for arm,z in enumerate(branch):
            assert len(z)==4
            p=curr
            for step,seen,n,lbl in zip(z,[(left,0),(end-64,0),(end-64,(l-4)*16),(end-32,(l-2)*16)],f['schedule'][1:5],['brief','warmup','joint','delayed']):
                p=segment(step,p,seen,n,lbl,i,arm)
            for cut in ('quick','post','later'):
                checkfile(pre+cut+str(arm)+'.state',r[cut][arm])
            assert r['quick'][arm]!=r['post'][arm]!=r['later'][arm]
            for col,(key,stage) in enumerate([('post',2),('later',3)]):
                ck=r['checkpoints'][arm+(1+fork)*col]
                check(pre+key+str(arm),ck)
                assert ck['clock']==clocks(z[stage]['after'])
                mix=base_mix.copy()
                if arm and f['mixing']:mix[edit['address']]=not mix[edit['address']]
                assert graph(ck)==(base_graph if not arm else edit['next'],mix)
            if arm==expected:
                selected=p
                active=r['checkpoints'][arm+len(branch)]
        curr=segment(unified,selected,(end,l*16),32,'settle',i,expected)
        assert curr==r['cursor']
        ck=f['checkpoints'][i+1];check('point'+str(i),ck)
        assert graph(ck)==graph(active)and ck['clock']==clocks(curr)
        base_graph,base_mix=graph(ck)
        if fork:
            if not(pname in ['FixedAfterTwo','DelayFrozen']and len(hist)>=2):
                hist.append(dict(signals=x,delayed=actual,accepted=bool(expected)))
            regret=lambda act:(max(0,effect)-act*effect)/4
            mse=lambda pred:sum(v*v for v in delta(pred,actual))/4
            item=dict(round=i,prior=choice['history'],edit=edit['operation'],address=edit['address'],options=edit['options'],inherited=edit['inherited'],
                changes=int(expected),fast=int(quick),post=int(post),B=int(vote),B_sum=effect,
                immediate=values[0],direct=values[2],forecast=sum(predictions),
                regret=regret(expected),regret_fast=regret(quick),regret_post=regret(post),
                mse=mse(predictions),mse_post=mse(out(x[2])),
                preserved_math=sum(mask['sequences']),preserved_wm=sum(mask['tasks']),
                reversal=int(values[0]*effect<0),prediction_shift=int(expected!=post),
                policy_change=0 if previous_load is None else sum(abs(v)for v in delta(loadings,previous_load)),
                start=r['clock'][0],brief_paid=r['clock'][1],commit_paid=r['clock'][2],follow_paid=r['clock'][3],end=r['clock'][4],
                before=r['base'],after=r['after'],commit=r['commit'],forecast_B=r['sealed_b'],outcome=r['receipt'])
            for key,row in [('x',vec(x)),('w',loadings),('forecast_',predictions),('B_',actual)]:
                item.update({key+str(k):v for k,v in enumerate(row)})
            reports.append(item);previous_load=loadings
    assert hist==json.loads(get('history.json'))['experiences']
    assert f['rounds'][-1]['clock'][-1] <= f['pre_tail'] < f['cost']['inst']
    if b=='F':curr=segment(main[1],curr,(0,512),curr['math']-curr['events'],'catchup')
    curr=segment(main[-1],curr,(1024,512),f['tail'],'end')
    assert f['cursor']==curr
    ck=f['checkpoints'][-1];check('final',ck)
    assert graph(ck)==(base_graph,base_mix) and ck['clock']==clocks(curr)
    return reports,learning
