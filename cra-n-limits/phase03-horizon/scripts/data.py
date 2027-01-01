"""Evaluation environment. No imports from the learner."""
from common import *
from guard import World,records
DELAY=(0,1,2,4,8,16,32)
def data(s,aligned=True):
    g=stream(s^0x17dd892211)
    def permute(a):
        a=list(a)
        for i in range(len(a)-1,0,-1):
            j=next(g)%(i+1);a[i],a[j]=a[j],a[i]
        return a
    pairs=permute((a,b) for a in range(10) for b in range(a+1,10))
    symbols=permute(range(15))
    if aligned:
        # A common opaque event alphabet, with both operand slots still
        # independently randomized by the original generator.
        digits=permute(range(10))
        symbols=digits+permute(range(10,15))
        matching=[tuple(sorted(p)) for p in zip(digits[::2],digits[1::2])]
        pairs=[v for v in pairs if v not in matching]+matching
    def build(sample,delays,train):
        x=bytearray();y=bytearray()
        for delay in delays:
            rows=[]
            for pair in sample:
                for values in (pair,pair[::-1]):
                    for order in [(0,1),(1,0)]:
                        prefix=[token for k in order for token in (10+k,values[k])]
                        prefix.extend(12+next(g)%3 for _ in range(delay))
                        for k in range(2):
                            seq=bytes(symbols[i] for i in prefix+[10+k])
                            target=symbols[values[k]]
                            assert seq[seq.index(seq[-1])+1]==target
                            rows.append((seq,target))
            if train:rows=permute(rows)
            for i,(seq,t) in enumerate(rows):
                if i%16==0:x.append(len(seq))
                x.extend(seq);y.append(t)
        return bytes(x),bytes(y)
    assert not set(pairs[:32])&set(pairs[-8:])
    x,y=build(pairs[:32],DELAY[:2],True)
    u,v=build(pairs[-8:],DELAY,False)
    assert len(y)==512 and len(v)==448 and all(a!=b for a,b in chunks(v,2))
    return dict(x=x,y=y,challenge=u,answer=v,design=dump(dict(code=symbols,train=pairs[:32],exam=pairs[-8:])))

def composed(s,world,bindings):
    # Only the unlabelled query and the public event protocol cross the interface.
    design=json.loads(bindings['design']);v=design['code']
    assert sorted(v[:10])==list(range(10))
    pair=[tuple(v[i] for i in p) for p in design['exam']]
    choices={i:[b if i==a else a for a,b in pair if i in (a,b)] for i in range(10)}
    assert all(choices.values())
    r=stream(s^0xb84a71d92c)
    def one(token,n):
        other=choices[token][next(r)%len(choices[token])]
        k=next(r)%2
        value=[None,None];value[k]=token;value[1-k]=other
        first=next(r)%2
        q=bytes(t for j in (first,1-first) for t in (v[10+j],value[j]))
        q+=bytes(v[12+next(r)%3] for _ in range(n))+bytes([v[10+k]])
        assert q[q.index(q[-1])+1]==token
        return q
    buf=bytearray();key=[]
    for i,((g,op,truth),(cue,x)) in enumerate(zip(world.truth,world.questions)):
        if g not in (0,2):continue
        n=len(x)
        delay=32
        buf.extend((cue,n,5+delay))
        for frame in x:
            for token in frame:
                buf.extend(one(token,delay))
        key.append(i)
    assert len(key)==232
    return bytes(buf),dump(key)
def prepare(seed,base,exe=ENGINE):
    command(exe/'prepare',seed,base)
    get=lambda k:(base/k).read_bytes()
    world=World(seed,'first',get)
    for aligned,name in [(True,'bound'),(False,'shuffled')]:
        ds=data(seed,aligned)
        for f,b in ds.items():write(base/name/f,b)
        if aligned:
            x,z=composed(seed,world,ds)
            write(base/name/'compose',x);write(base/name/'index',z)
    return hashes(base)
if __name__=='__main__':
    s=int(sys.argv[1])
    p=Path(sys.argv[2])
    prepare(s,p,Path(os.environ['BIN']))
    print(initialization(s,'first'))

