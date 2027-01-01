"""A supplemental transfer control from two already sealed environments.
The training program still sees only the two unlabelled input streams and their
feedback bytes. IDs 0/1 are the same randomized context symbols in both worlds.
"""
from streams import *

def initial_cue(seed):
    # Counterbalance the old activity. Both within-phase intervals are even.
    return next(seeds.index(seed)%2 for seeds in SEEDS.values()
                if isinstance(seeds,list) and seed in seeds)

def subset(seed,get):
    w=World(seed,'first',get);m=World(seed,'machine',get)
    assert m.k['cue']==w.k['cue'] and m.hold_wire==w.hold_wire
    c=initial_cue(seed);left=w.k['cue'][c];right=m.k['cue'][1-c]
    keep=[(v,i)for v,k in [(w,left),(m,right)]for i,(u,_) in enumerate(v.pool)if u==k]
    assert len(keep)==1024
    class View:pass
    t=View();t.pool=[v.pool[i]for v,i in keep];t.responses=[v.responses[i]for v,i in keep]
    assert all(q[0]==(left if i<512 else right)for i,q in enumerate(t.pool))
    x,y,order=study_order(t)
    query=bytearray()
    for v,k in [(w,left),(m,right)]:
        for u,frames in v.questions:
            if u==k:
                query.extend((len(frames),k));query.extend(chain.from_iterable(frames))
    assert len(list(records(query)))==664
    return {'pool':x,'feedback':y,'order':dump(order),'challenge':bytes(query)}
def make_switch(seed,root,src):
    for k,x in subset(seed,lambda s:(src/s).read_bytes()).items():write(root/k,x)
    assert hashes(root)==json.loads((ROOT/'cfg/switch.json').read_bytes())[str(seed)]
def teach_switch(s,d,t):
    make_switch(s,d/'alternate',d)
    for k in ('alternate/pool','alternate/feedback','course/x','course/y'):
        write(t/('first' if 'alternate' in k else 'course')/Path(k).name,(d/k).read_bytes())
    assert len(hashes(t))==4
def score_switch(seed,get,raw,errors=None,views=None):
    c=initial_cue(seed)
    count,hits,add=counts()
    pos=0
    for name,op,tag in [('first',c,'old'),('machine',1-c,'new')]:
        v=views[name] if views is not None else World(seed,name,get)
        for i,(kind,k,x)in enumerate(v.truth):
            if k!=op:continue
            truth=gold(v,i);p=raw[pos:pos+2*len(x):2];pos+=2*len(x)
            assert len(p)==len(x) and max(p)<10
            miss=mask_bits(p,truth)
            key=tag+'_'+MATH[kind];add(key,not miss);add(key+'_digits',len(x)-bits(miss),len(x))
            if errors is not None and miss:errors.append((5 if tag=='old' else 6,i,miss,0))
    assert pos==len(raw) and count['old_L']==72 and count['new_H3']==44 and count['old_H3']==44
    return stats(count,hits)
if __name__=='__main__':
    if sys.argv[1]=='lock':
        book={};frozen=json.loads((ROOT/'cfg/tasks.json').read_bytes())
        for p in ['dev','main','replica']:
            for s in SEEDS[p]:
                with tempfile.TemporaryDirectory(dir=ROOT/'tmp')as tmp:
                    d=Path(tmp)/'data'
                    assert create(s,d)==frozen[str(s)]
                    files=subset(s,lambda f:(d/f).read_bytes())
                    book[str(s)]={n:[sha(data),len(data)]for n,data in files.items()}
                print(p,s,initial_cue(s),flush=True)
        write(ROOT/'cfg/switch.json',dump(book))
    if sys.argv[1]=='dev':
        for s in SEEDS['dev']:
            root=ROOT/'tmp'/str(s);teach_switch(s,root/'data',root/'alt')

