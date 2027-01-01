"""Independent audit of the generator and evidence. No import by either model binary."""
from common import *
MATH={'first','again','same'}
def mask(seed):
    anchors={(2,2),(7,7),(1,8),(3,6),(2,5),(6,8)}
    result=anchors|{(y,x) for x,y in anchors}
    pool=[(x,y)for x in range(10)for y in range(x+1,10)if(x,y)not in result]
    assert len(pool)==41
    r=stream(seed^51931)
    for i in range(40,0,-1):
        j=next(r)%(i+1);pool[i],pool[j]=pool[j],pool[i]
    for a,b in pool:
        if len(result)==22:break
        if all(sum(x==t for x,_ in result)<5 for t in(a,b)):result|={(a,b),(b,a)}
    assert len(result)==22 and (0,0)not in result
    return result
def records(blob):
    i=0
    while i<len(blob):
        n,c=blob[i:i+2]
        assert n in (1,3,4,8,16,32)and c in (0,1)
        v=blob[i+2:i+2+n*2]
        assert len(v)==n*2 and max(v)<10
        yield c,tuple(struct.iter_unpack('2B',v))
        i+=2+2*n
    assert i==len(blob)
def word(x,j):return sum(10**i*r[j]for i,r in enumerate(x))
def transform(world,k,c,a,b,s):
    if world in MATH:
        v=a+b+s if not c else a-b-s
        return v%10,int(not 0<=v<=9)
    if world=='product':return (a*b+s)%10,(a*b+s)//10
    v,u=k['u'][a],k['v'][b]
    if world=='machine':
        t,new=(v,u) if not c else (u,v)
        return new^s,(s+int(t<5))%2
    if world=='logic':return int((v<5)!=(u<5)),0
    if world=='pixels':return int(any(((a>>i)%2)*((b>>i)%2)for i in range(3))),0
    assert world=='noise'
    return k['map'][10*a+b],0
def real(world,k,task):
    context,ports=task;c=k['cue'].index(context)
    assert c==0 or world in MATH or world=='machine'
    x=[(k['left'].index(a),k['right'].index(b))for a,b in ports]
    if world=='pixels':assert all(max(p)<8 for p in x)
    if world=='product':assert x[1:]==[(0,0)]*3
    s=0;steps=[]
    for a,b in x:
        y,t=transform(world,k,c,a,b,s)
        steps.append((a,b,s,y,t));s=t
    if world in MATH or world=='product':
        a=word(steps,0);b=word(steps,1)
        target=a*b if world=='product'else a-b if c else a+b
        assert 0<=target<10**len(x) and s==0 and target==word(steps,3)
    return c,steps
class World:
 def __init__(self,seed,w,get):
    read=lambda p:get(w+'/'+p)
    self.w=w;k=self.k=json.loads(read('private.json'))
    self.ban=mask(seed);self.hold_wire={(k['left'][a],k['right'][b])for a,b in self.ban}
    assert self.ban==set(map(tuple,k['held'])) and k['seed']==seed
    for f in ('left','right','glyph','cue','u','v'):assert sorted(k[f])==list(range(2 if f=='cue'else 10))
    assert len(k['map'])==100 and max(k['map'])<10
    self.pool=list(records(read('pool')));self.responses=list(chunks(read('feedback'),4))
    assert len(self.pool)==len(self.responses)==1024
    sets=[set() for _ in range(4)];self.observed=[]
    for i,(q,r)in enumerate(zip(self.pool,self.responses)):
        c,x=real(w,k,q)
        assert len(x)==4 and bytes(k['glyph'][u[3]]for u in x)==r
        assert not self.hold_wire.intersection(q[1])
        for a,b,*_ in x:sets[0 if i<512 else 1 if i<640 else 2 if i<768 else 0 if i<776 else 3].add((a,b))
        self.observed.append(x)
    delayed=set(map(tuple,k['delayed']))
    assert len(delayed)==12 and not delayed.intersection(sets[0])
    assert not set.union(*sets).intersection(self.ban)
    assert not (sets[1]&sets[2]&delayed)
    assert len(sets[1]&delayed)<=6 and len(sets[2]&delayed)<=6
    self.delayed=[len(d&delayed)for d in sets]
    self.allpairs=set.union(*sets)
    self.questions=list(records(read('challenge')))
    assert len(set(self.questions))==len(self.questions)
    raw=read('oracle');self.truth=[];i=0;probes=set();runs=set();supported=set()
    for q in self.questions:
        c,x=real(w,k,q);g,op,n=raw[i:i+3];i+=3
        assert n==len(x) and c==op and bytes(p for step in x for p in step)==raw[i:i+5*n];i+=5*n
        self.truth.append((g,c,x))
        holes=[z[:2]in self.ban for z in x]
        if g<=1:
            z=1 if n==3 else 0
            assert holes[z]==(g==0)and sum(holes)==(1-g)
            bucket=probes if g==0 else supported
            key=(c,*x[z][:3])
            assert key not in bucket
            bucket.add(key)
        elif g==2:
            assert w in MATH and all(holes) and n in (8,16,32)
            assert [z[4]for z in x]==[1]*(n-1)+[0]
            assert all(transform(w,k,c,a,b,0)[1]==0 for a,b,*_ in x[1:-1])
            runs.add((c,n))
        else:assert g in (3,4) and any(holes)==(g==3)
    assert i==len(raw)
    n=8 if w=='pixels'else 10
    need={(c,a,b,s)for a in range(n)for b in range(n)for c in range(2 if w in MATH or w=='machine'else 1)for s in range(2 if w in MATH or w=='machine'else 1)}
    assert probes|supported==need
    if w in MATH:
        assert len(probes)==88 and len(runs)==6
        assert all(sum(g==2 and d==c and len(x)==n for g,d,x in self.truth)==24 for c,n in runs)
    assert len(self.questions)==(736 if w in MATH else 592 if w=='machine'else n*n)
    self.holes=len(probes);self.steps=sum(len(t[2])for t in self.truth)
def guard(seed,get):
    views={w:World(seed,w,get)for w in WORLDS}
    assert all(x.hold_wire==views['first'].hold_wire for x in views.values())
    assert all(views['first'].k[n]==views[w].k[n]for w in ('machine',)for n in ('left','right','glyph','cue'))
    return views
