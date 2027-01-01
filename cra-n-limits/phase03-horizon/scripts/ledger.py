"""Audit chronological acquisition, the complete support/validation tape,
question rankings, induced labels, frozen subunits and instruction cuts.
Only reads sealed data. Does not share learner code.
"""
from guard import *
import math
from collections import defaultdict,Counter
def facts(v,n):
    # Reconstruct a connectivity partition, independently of Rust union-find.
    # For equal current observations join all their predecessor events.
    histories=[];immediate=set();profiles=defaultdict(set);aligned=defaultdict(set)
    lost=clash=0
    for cue in range(2):
        seq=[];prior=defaultdict(set)
        for h,((c,arr),response)in enumerate(zip(v.pool[:n],v.responses)):
            if c!=cue:continue
            seq.append([(x,y,z)for(x,y),z in zip(arr,response)])
            old=None
            for i,step in enumerate(seq[-1]):
                a,b,y=step
                profiles[c,a,b].add(y)
                immediate.add(bytes([c,a,b,0,y,0]))
                prior[step].add(old);old=step
                if i<3:
                    r=v.observed[h][i]
                    aligned[c,a,b,y].add((r[2],r[4]))
        ids={};gid=0
        graph=defaultdict(set)
        for group in prior.values():
            j=next(iter(group))
            for elem in group:graph[elem].add(j);graph[j].add(elem)
        for event in [None]+[x for row in seq for x in row[:3]]:
            if event in ids:continue
            stack=[event];code=min(254,gid);gid+=1
            while stack:
                j=stack.pop()
                if j in ids:continue
                ids[j]=code;stack.extend(k for k in graph[j]if k not in ids)
        data=defaultdict(set)
        for row in seq:
            old=0
            for key in row[:3]:
                a,b,y=key
                data[a,b,old].add((y,ids[key]));old=ids[key]
        for(a,b,s),o in sorted(data.items()):
            if len(o)>1:clash+=1;continue
            y,t=next(iter(o))
            if max(s,t)>=10:lost+=1;continue
            histories.append(bytes((cue,a,b,s,y,t)))
    assert not any((a,b)in v.hold_wire for _,a,b in profiles)
    return dict(immediate=b''.join(sorted(immediate)),history=b''.join(histories),available=len(profiles),conflicts=sum(len(ys)>1 for ys in profiles.values()),incomplete=[clash,lost],aligned=aligned)
def canonical(v,table,edges):
    lookup=defaultdict(set)
    for edge in chunks(edges,6):
        c,a,b,s,y,t=edge
        assert (a,b)not in v.hold_wire and s<10 and t<10
        assert (c,a,b,y)in table['aligned']
        for start,stop in table['aligned'][c,a,b,y]:
            ctx=v.k['cue'].index(c)
            lookup[ctx,s].add(start);lookup[ctx,t].add(stop)
    return bytes(next(iter(lookup[c,j]))if len(lookup[c,j])==1 else 254 for c in range(2)for j in range(10))
def trace(buf,n):
    remain=io.BytesIO(buf)
    def u32():return struct.unpack('<I',remain.read(4))[0]
    def vec():
        n=u32();out=remain.read(n);assert n==len(out)
        return out
    order=list(struct.unpack(f'<{n}H',remain.read(2*n)))
    assert sorted(order)==list(range(n)) and order[:n//2]==list(range(n//2))
    pre,his,final,before=[vec()for _ in range(4)]
    votes,sealed,check=[[vec()for _ in range(u32())]for _ in range(3)]
    assert remain.read()==b''
    return order,pre,his,final,before,votes,sealed,check
def grade(q,ans,ids):
    return {'symbols':sum(q[4*i+j]==ans[4*i+j] for i in ids for j in range(4)),
            'exact':sum(q[4*i:4*i+4]==ans[4*i:4*i+4] for i in ids)}
def pair(d):return d['symbols'],d['exact']
def best(rows):return max(range(len(rows)),key=lambda j:pair(rows[j]))

def inspect_search(v,read,a,m,tables,yraw):
    n=1024;w='first';q=json.loads(read('trace.json'));tr=q['trials'];nm=len(tr)
    assert q['arm']==a and q['seed']==m['seed']
    assert sha(read('search'))==m['search']
    order,i,h,final,before,votes,sealed,checks=trace(read('ledger'),n)
    assert not before
    r,p,t=n//2,n//8,n//32
    expected=[*range(r),*range(r+2*p,r+2*p+8),*range(r,r+2*t),*range(r+p,r+2*p),*range(r+2*t,r+p),*range(r+2*p+8,n)]
    assert order==expected
    assert not any((e[1],e[2])in v.hold_wire for block in [i,h,final]for e in chunks(block,6))
    if a!='Raw':
        table=tables[r]
        assert i==table['immediate'] and h==table['history']
        for k,d in [('conflicts','conflicts'),('support_pairs','available'),('incomplete','incomplete')]:
            assert q[k]==table[d]
        assert nm==len(votes)==len(sealed)==(21 if q['triggered']else 1)
        assert all(len(b)==4*p for b in votes) and all(len(b)==4*(p+8) for b in sealed)
        assert len(checks)==3 and checks[0]==sealed[0][4*p:]
        y=yraw[:4*n]
        assert q['triggered']==(a not in ('A','B','Static','Locked','Transfer') and (tr[0]['train']['exact']!=r or checks[0]!=y[(r+2*p)*4:(r+2*p+8)*4]))
        select=y[4*r:4*(r+p)]
        verify=y[4*(r+p):4*(r+2*p)]
        for z,row in enumerate(tr):
            assert not row['reuse'] and row['probe_steps']==48
            if z<17:
                assert row['first']==grade(votes[z],select,range(t))
            else:
                assert row['first'] is None
                parents=sorted(range(17),key=lambda k:pair(tr[k]['first']),reverse=True)
                assert row['parent']==(None if a=='F' else parents[(z-17)%2])
            assert row['second']==grade(votes[z],select,range(t,2*t))
            if a=='OnlyCe':assert row['spec']['rule']==['Category']*2
            if a=='NoState':assert not row['spec']['memory']
            assert row['step_visits']==48*len(h if row['spec'] is None or row['spec']['memory'] else i)//6
        pref=best([row['second']for row in tr])
        assert pref==q['preferred']
        for u,z in enumerate([0,pref]):
            assert checks[1+u]==sealed[z][:4*p]
            assert tr[z]['confirm']==grade(checks[1+u],verify,range(p))
        chosen=pref if pair(tr[pref]['confirm'])>pair(tr[0]['confirm'])else 0
        if a=='Lottery' and q['triggered']:
            chosen=1+next(stream(q['seed']^0xa1d599))%20
        assert chosen==q['chosen']

    assert len(final)==6*q['final_visits']
    assert q['gradient_steps']==m['pre_steps']==48*(nm+int(chosen!=0))
    assert tr[chosen]['spec']==m['shape']
    assert final==tables[n]['history' if m['shape']['memory'] else 'immediate']
    return q,canonical(v,tables[n],final)
