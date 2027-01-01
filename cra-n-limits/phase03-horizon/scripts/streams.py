"""Paired, label-isolated tasks. These helpers are not linked by the Rust binaries."""
from metrics import *
from collections import Counter
import shutil
REF=ROOT/'reproduce/arm64/reference'
V7=ROOT/'reproduce/arm64/current'
STUDY=ROOT/'reproduce/arm64/horizon'

def stage(seed):
    raw=data(seed)
    private=json.loads(raw['design'])
    seq=list(event_rows(raw['x']))
    symbol=private['code']
    rank={tuple(sorted(symbol[i] for i in key)):j//2
          for j,key in enumerate(private['train'])}
    blocks=[[] for _ in range(16)]
    for x,y in zip(seq,raw['y']):
        blocks[rank[tuple(sorted((x[1],x[3])))]].append((x,y))
    a=bytearray();b=bytearray();identities=set()
    for group in blocks:
        assert len(group)==32
        new={tuple(sorted((x[1],x[3])))for x,y in group}
        assert len(new)==2 and not identities&new
        identities|=new
        for n in (5,6):
            rows=[(t,v)for t,v in group if len(t)==n]
            assert len(rows)==16
            a.append(n)
            for t,v in rows:a.extend(t);b.append(v)
    assert Counter(zip(seq,raw['y']))==Counter(zip(event_rows(bytes(a)),b))
    return bytes(a),bytes(b)

def far(s,world):
    # Whole-integer oracle with an independently seeded length grid.
    rng=stream(s^0x40408569843)
    wire=world.k
    pairs=sorted(world.ban)
    q=bytearray();truth=bytearray();seen=set()
    for n in (6,12,24,48,64):
        for op in (0,1):
            count=0
            while count<16:
                x=tuple(pairs[next(rng)%len(pairs)] for _ in range(n))
                a,b=map(lambda i:word(x,i),(0,1))
                result=a+b if op==0 else a-b
                if not (0<=result<10**n)or (op,x)in seen:continue
                seen.add((op,x))
                q.extend((n,wire['cue'][op]))
                for v,w in x:q.extend((wire['left'][v],wire['right'][w]))
                truth.extend(wire['glyph'][int(i)]for i in f'{result:0{n}d}'[::-1])
                count+=1
    assert len(seen)==160
    return bytes(q),bytes(truth)

def extra_memory(s,d):
    spec=json.loads(d['design'])
    rng=stream(s^0x9832231)
    code=spec['code']
    out=bytearray();truth=bytearray()
    for delta in (40,58):
        for j,pair in enumerate(spec['exam']):
            for vals in [pair,pair[::-1]]:
                for order in [(0,1),(1,0)]:
                    seq=[code[i]for k in order for i in (10+k,vals[k])]
                    seq.extend(code[12+next(rng)%3] for _ in range(delta))
                    for i in range(2):
                        if len(truth)%16==0:out.append(len(seq)+1)
                        out.extend(seq+[code[10+i]]);truth.append(code[vals[i]])
    assert len(truth)==128
    return bytes(out),bytes(truth)

def study_order(world):
    # Preserve every feedback item and the original task boundaries. Keep
    # repeated prompts out of both blind blocks in a round, by swapping
    # with unique support examples of the same context in that round.
    seen=Counter(world.pool)
    order=list(range(len(world.pool)))
    for i in range(512,1024,128):
        for j in range(i+64,i+128):
            if seen[world.pool[j]]==1:continue
            k=next(k for k in range(i,i+64) if seen[world.pool[order[k]]]==1 and
                   world.pool[order[k]][0]==world.pool[j][0])
            order[j],order[k]=order[k],order[j]
    assert sorted(order)==list(range(1024))
    pool=bytearray();answers=bytearray()
    for j,k in enumerate(order):
        q,p=world.pool[k]
        if j>=512 and j%128>=64:assert seen[world.pool[k]]==1
        pool.extend([len(p),q]);pool.extend(chain.from_iterable(p))
        answers.extend(world.responses[k])
    return bytes(pool),bytes(answers),order

def create(seed,root):
    root.parent.mkdir(parents=True,exist_ok=True)
    prepare(seed,root,REF)
    get=lambda k:(root/k).read_bytes()
    w,keys=check_data(seed,get)
    pool,feedback,order=study_order(w)
    write(root/"course/pool",pool);write(root/"course/feedback",feedback);write(root/"course/order",dump(order))
    x,y=stage(seed)
    write(root/'course/x',x);write(root/'course/y',y)
    q,t=far(seed,w);write(root/'extension/q',q);write(root/'extension/target',t)
    q,t=extra_memory(seed,data(seed));write(root/'extension/x',q);write(root/'extension/y',t)
    return hashes(root)

def teach(d,t):
    for k in ('first/pool','first/feedback','course/x','course/y'):
        write(t/k,(d/'course'/Path(k).name).read_bytes())
    assert len(hashes(t))==4

def field_check(s,get):
    w,idx=check_data(s,get)
    pool,feedback,order=study_order(w)
    assert (pool,feedback,dump(order))==(get('course/pool'),get('course/feedback'),get('course/order'))
    assert stage(s)==(get('course/x'),get('course/y'))
    assert far(s,w)==(get('extension/q'),get('extension/target'))
    assert extra_memory(s,data(s))==(get('extension/x'),get('extension/y'))
    return w,idx

def extra_scores(data,ans,pred,memory,wm,gold_wm,errors=None):
    total,correct,add=counts()
    if pred is None:data=ans=pred=b''
    a=b=t=0
    while a<len(data):
        n=data[a];a+=2+2*n
        x=pred[2*b:2*(b+n):2]
        y=ans[b:b+n];mask=mask_bits(x,y)
        add('X',not mask);add(f'X{n}',not mask)
        if n>=48:add('X48+',not mask)
        add('X_symbols',n-bits(mask),n)
        if mask and errors is not None:errors.append((3,t,mask,0))
        t+=1;b+=n
    assert a==len(data) and 2*b==len(pred) and b==len(ans) and t==(160 if data else 0)
    assert max(pred[::2],default=0)<10
    if wm is None:return stats(total,correct)
    assert max(wm)<15 and len(wm)==len(gold_wm)==128
    for j,(x,y) in enumerate(zip(chunks(wm,2),chunks(gold_wm,2))):
        add('XR',x==y);add('XR40' if j<32 else 'XR58',x==y)
        if x!=y and errors is not None:errors.append((4,j,mask_bits(x,y),0))
    return stats(total,correct)

def taskbook():
    book={}
    for batch in ('dev',*BATCHES):
        for i,s in enumerate(SEEDS[batch]):
            with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
                loc=Path(tmp)/'sealed'
                book[str(s)]=create(s,loc)
                print(batch,i,s,len(book[str(s)]),flush=True)
    write(ROOT/'cfg/tasks.json',dump(book))

if __name__=='__main__':
    if sys.argv[1]=='lock':taskbook()
    elif sys.argv[1]=='dev':
        for s in SEEDS['dev']:
            root=ROOT/'tmp'/str(s)
            if not (root/'data/course/pool').exists():
                create(s,root/'data');teach(root/'data',root/'learn')
            print(s,initialization(s,'first'))

