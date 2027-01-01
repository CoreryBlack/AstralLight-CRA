"""Delayed version of switch, preserving its training multiset and blind exams."""
from switch import *
def postpone(rows):
    seq=list(records(rows['pool']));vals=list(chunks(rows['feedback'],4))
    n=Counter(seq);order=list(range(1024))
    for a,b in [(256,384),(384,512),(512,768),(768,1024)]:
        for j in range(b-64,b):
            if n[seq[order[j]]]!=1:
                k=next(k for k in range(a,b-64) if n[seq[order[k]]]==1 and seq[order[k]][0]==seq[j][0])
                order[k],order[j]=order[j],order[k]
        assert all(n[seq[order[j]]]==1 for j in range(b-64,b))
    assert sorted(order)==list(range(1024))
    d={'pool':b''.join(rows['pool'][i*10:i*10+10] for i in order),
        'feedback':b''.join(vals[i]for i in order),'order':dump(order)}
    assert Counter(zip(records(d['pool']),chunks(d['feedback'],4)))==Counter(zip(seq,vals))
    return d
def a_hash(d):return {k:[sha(v),len(v)]for k,v in d.items()}
def teach_late(s,d,t):
    a={k:(d/'alternate'/k).read_bytes()for k in ('pool','feedback')}
    items=postpone(a)
    assert a_hash(items)==json.loads((ROOT/'cfg/later.json').read_bytes())[str(s)]
    for k,v in items.items():write(d/'later'/k,v)
    for k in ('later/pool','later/feedback','course/x','course/y'):
        write(t/('first' if 'later' in k else 'course')/Path(k).name,(d/k).read_bytes())
    assert len(hashes(t))==4
if __name__=='__main__':
    book={}
    frozen=json.loads((ROOT/'cfg/switch.json').read_bytes())
    for phase in ('dev','main','replica'):
        for s in SEEDS[phase]:
            with tempfile.TemporaryDirectory(dir=ROOT/'tmp')as tmp:
                d=Path(tmp)/'data';command(REF/'prepare',s,d)
                base=subset(s,lambda k:(d/k).read_bytes())
                assert a_hash(base)==frozen[str(s)]
                book[str(s)]=a_hash(postpone(base))
                print(phase,s,len(base['pool']),flush=True)
    write(ROOT/'cfg/later.json',dump(book))
    for s in SEEDS['dev']:
        loc=ROOT/'tmp'/str(s)
        teach_late(s,loc/'data',loc/'late')
