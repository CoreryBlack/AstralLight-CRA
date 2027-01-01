"""Independent, integer-exact reconstruction of each prediction from the visible prefix.
No fit or inference program imports this code. Alternate votes use the *same* forks."""
from common import *
from math import isfinite
from collections import Counter
from statistics import mean
FIELDS='replace whole symbols confidence support loss_start loss_end loss_drop retained edges parameters nodes shared source_edit link_edit activation_edit share_edit width_edit'.split()
EDITS='Source Connection Activation Tie Width'.split()
def sign(x):return (x>0)-(x<0)
def comp(a,b):return (a>b)-(a<b)
def div(x,n):return sign(x)*(abs(x)//n)
def result(p,y):
    assert len(p)==len(y)and all(len(o)==len(t)==4 for o,t in zip(p,y))
    return {'whole':sum(a==b for a,b in zip(p,y)),'symbols':sum(c==d for a,b in zip(p,y) for c,d in zip(a,b))}
def value(r,fast=False):
    a,b=r
    def pair(d):return (d['symbols'],d['whole'])if fast else(d['whole'],d['symbols'])
    return comp(pair(b),pair(a))
def vote(e,m):
    if m=='EarlyOnly':return e['quick']
    if m=='FirstWindow':return e['late']
    if m in ('Speed','Stay','Coin'):return 0
    return value(e['total'])*(-1 if m=='Reversed' and e['flip']else 1)
def impact(e,m):
    y,n=(e['quick_total'],e['early_count'])if m=='EarlyOnly'else (e['initial'],e['window']) if m=='FirstWindow'else (e['total'],e['count'])
    delta=y[1]['whole']-y[0]['whole']
    return div(delta*(1<<15),n)*(-1 if m=='Reversed'and e['flip']else 1)
def model(x,events,m):
    default=dict(direction=0,split=0,old_error=0,null_error=0,unresolved=False,error=0,support=0,net=0,alternatives=0)
    if m in ('Stay','Plain','Speed','Coin','Hindsight'):return default
    y=[impact(e,m)for e in events]
    base=sum(t*t for t in y)
    samples=[e['cues'] for e in events]
    best=None;count=0
    for f in range(13):
        if f==8 or (f==0 and m not in ('Learned','Rate')) or (m=='Rate'and f)or(f and not any(z[f]for z in samples)):continue
        # Enumerate eligible observations independently of Rust cell accumulation.
        for g in range(18):
            if g==8 or (g and (f==g or m=='Rate')):continue
            def cell(a):return 0 if g==0 else a[g] if g>=13 else a[f]*a[g]
            keys=[cell(a)for a in samples]
            def estimate(a,i):
                if not a[f]:return 0
                u=keys[i]
                others=[row[f]*v for j,(row,v) in enumerate(zip(samples,y))if row[f] and j!=i and keys[j]==u]
                return div(a[f]*sum(others),len(others)) if others else 0
            err=sum((estimate(t,i)-y[i])**2 for i,t in enumerate(samples))
            if count==0:first=err
            count+=1
            if best is None or err<best['error']:
                past=[z[f]*v for z,v,k in zip(samples,y,keys)if z[f]and k==cell(x)]
                best=dict(direction=f,split=g,old_error=first,null_error=base,error=err,support=len(past),net=x[f]*sum(past))
    u=best or default
    u['unresolved']=count==0 or (m not in ('Learned','Blind','Rate') and u['error']>=base)
    if u['unresolved']:u['net']=0
    u['alternatives']=count
    return u
def descriptors(j):
    a,b=j['early'];p=j['proposal'];v=j['quick']
    loss=lambda t:t['trajectory']
    def reads(t,i):
        l=loss(t)
        return [v[i]['whole'],v[i]['symbols'],t['mean_confidence'],t['support_hits'],l[0],l[-1],l[0]-l[-1],
             t['parameters']if i==0 else p['inherited'],t['edges'],t['parameters'],t['nodes'],p['next' if i else 'old']['shared']]
    return [1]+[comp(z,x) for x,z in zip(reads(a,0),reads(b,1))]+[int(k==p['operation'])for k in EDITS]
def check_life(seed,b,m,f,get,feedback):
    def read(path):return json.loads(get(path))
    y=[list(h)for h in chunks(feedback,4)]
    journal=read('journal.json')
    full=read('history.json')['events']
    arena,_,method=m.rpartition('_')
    arena=arena or 'Free'
    assert (arena,method)==(f['arena'],f['method'])
    assert len(full)==len(journal)==(0 if method=='Plain'else 8)
    results=[];previous=[];tapes=[];frozen=[];age=clock=recalls=0;changed=0;histories=[]
    current=f['pair'][int(arena=='Away')]
    for i,t in enumerate(f['rounds']):
        idx=384+80*i
        pre=f'e{i:02}/';snap=t['snap']
        assert t['seen']==idx+80 and t['rejected_steps']==(i+1)*(88 if journal else 0)
        if journal:
            j=journal[i];p=j['proposal'];v=j['decision'];call=v['called']
            assert j['round']==i and j['prefix']==idx and j['age']==age and j['clock']==clock
            assert j['joint_locked']==(i>=5)
            assert j['resulting_age']==age+88 and j['resulting_clock']==clock+88*(i<5)
            assert p['old']==current and current!=p['next'] and p['address']<p['options']
            if arena!='Free':
                assert p['options']==1 and current in f['pair'][:2]and p['next']in f['pair'][:2]
            assert read(pre+'commit.json')==v and read(pre+'forecast.json')==j['future']
            for step in ('early','late'):
                keys=read(pre+step+'.sha')
                assert len(keys)==2 and all(len(h)==64 for h in keys)
                if m=='Adaptive' and b=='K' and step=='late':
                    assert keys==[sha(get(pre+f'late{arm}.bin'))for arm in (0,1)]
            for name,target,answers,n in [('early','quick',y[idx:idx+16],8),('future','later',y[idx+16:idx+80],80)]:
                assert len(j[name])==2
                assert [result(o['predictions'],answers) for o in j[name]]==j[target]
                assert all(o['parameters']<=232 and o['support_hits']<=o['support_count']==24 and
                    len(o['trajectory'])==n and all(map(isfinite,o['trajectory'])) for o in j[name])
            fast=value(j['quick'],True);late=value(j['later'])
            assert fast==v['fast'] and late==j['preference'] and p['coin']==v['coin']
            x=descriptors(j);assert j['descriptors']==x
            past=frozen if method=='Frozen'and i>=4 else previous
            assert len(past)==v['prior']
            prediction=model(x,past,method)
            assert prediction==v['model'],(b,m,i,prediction,v['model'])
            assert v['margin']==prediction['net'] and v['estimate']==sign(v['margin'])
            expected={'Coin':p['coin'],'Speed':fast>0,'Stay':False}.get(method,v['margin']>0)
            assert call==expected and j['adopt']==(late>0 if method=='Hindsight'else expected)
            if j['adopt']:current=p['next'];changed+=1
            # The estimates above have had NO access to the following outcomes.
            events=read(pre+'opinions.json')['events'];revised=read(pre+'revisions.json')
            assert len(events)==i+1 and len(revised)==i
            for k in range(i):
                old,e=previous[k],events[k];start=(i-k-1)*80
                marks=[result(a[start:start+80],y[idx:idx+80]) for a in tapes[k]]
                total=[{key:z[key]+w[key]for key in ('whole','symbols')}for z,w in zip(old['total'],marks)]
                assert e==dict(old,total=total,count=old['count']+80,vote=vote(e,method))
                assert revised[k]==dict(index=k,before=old['vote'],after=e['vote'],hits=marks,cumulative=total)
            e=events[-1];chosen=int(j['adopt'])
            assert e==dict(cues=x,flip=p['flip'],total=j['later'],initial=j['later'],quick_total=j['quick'],early_count=16,window=64,count=64,
                        quick=fast,late=late,vote=vote(e,method),pick=bool(chosen),selected_whole=j['later'][chosen]['whole'],other_whole=j['later'][1-chosen]['whole'])
            escrow=read(pre+'escrow.json')
            assert len(escrow)==2 and all(len(z)==1024-idx-80 for z in escrow)
            tapes.append(escrow)
            if i==3:frozen=events
            row=dict(round=i,edit=p['operation'],kept=p['inherited'],choices=p['options'],old_params=j['early'][0]['parameters'],
                new_params=j['early'][1]['parameters'],fast=fast,late=late,chosen=chosen,revotes=sum(r['after']!=r['before']for r in revised),
                evidence=v['prior'],cue=FIELDS[prediction['direction']],context=FIELDS[prediction['split']]if prediction['split']else 'all',
                sign=v['estimate'],null=int(prediction['unresolved']),risk=prediction['error'],risk0=prediction['null_error'],support=prediction['support'],
                quick0=j['quick'][0]['whole'],quick1=j['quick'][1]['whole'],late0=j['later'][0]['whole'],late1=j['later'][1]['whole'],
                future0=full[i]['total'][0]['whole'],future1=full[i]['total'][1]['whole'],future_n=full[i]['count'])
            if m=='Adaptive':
                for mode in ['Blind','Learned','EarlyOnly','FirstWindow','Frozen','Reversed','Rate']:
                    ev=frozen if mode=='Frozen' and i>=4 else previous
                    row['vote_'+mode]=int(model(x,ev,mode)['net']>0)
                row['vote_Speed']=int(fast>0)
                row['vote_Stay']=0
                row['vote_Coin']=int(p['coin'])
                row['vote_Hindsight']=int(late>0)
                row['vote_Adaptive']=chosen
                row['earlier']=int(model(x,histories[-2]if i>=2 else [],method)['net']>0)
            histories.append(events)
            results.append(row)
            previous=events
            age+=88;clock+=88*(i<5)
            assert j['future'][chosen]['parameters']==snap['sizes'][1]
        ng,nr=f['steps'][i];age+=ng;recalls+=nr;clock+=ng*(i<5)+nr
        assert (snap['age'],snap['clock'],t['event_steps'])==(age,clock,recalls)
        assert snap['shape']==current
    assert previous==full
    assert age==f['age'] and recalls==f['stream_steps']
    if journal:assert get('lifetime.bin')==get('e07/lifetime.bin')
    return results
