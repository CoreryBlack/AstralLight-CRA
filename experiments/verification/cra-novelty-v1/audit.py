"""Check episode isolation and count abstentions separately from false passes."""
import json
import sys
from pathlib import Path
from collections import defaultdict

root = Path(sys.argv[1])
def rows(file):
    with (root/file).open() as f:
        for line in f:
            yield json.loads(line)

train=list(rows('train.jsonl'))
assert len(train)==48
for seed in (101,211,307):
    history=[r for r in train if r['seed']==seed]
    assert [r['episode'] for r in history]==list(range(16))
    assert all(r['train']<4 for r in history)
    data=(root/'N'/f'archive-{seed}.json').read_bytes()
    methods=json.loads(data)['methods']
    assert history[-1]['methods']==len(methods)
    print('seed failures methods control bytes',seed,sum(r['failure'] for r in history),len(methods),history[-1]['shuffled'],len(data))
    for m in methods:
        assert len(m['gaps'])==4
        print('nodes', [len(g['nodes']) for g in m['gaps']])
        for g in m['gaps']:
            assert g['width']==3 and 0<=g['root']<3+len(g['nodes'])
            for j,(k,a,b) in enumerate(g['nodes']):
                assert 0<=k<4 and 0<=a<j+3 and 0<=b<j+3
paired=defaultdict(dict)
for r in rows('results.jsonl'):
    key=tuple(r[n] for n in ('seed','n','case','t'))
    assert r['arm'] not in paired[key]
    assert 0<=r['work']<=98304*(4 if r['arm'] in ('M','L') else 1)
    paired[key][r['arm']]=r
assert set(paired)=={(s,n,c,t) for s in (101,211,307) for n in (8,16,32) for c in range(6) for t in range(4,35)}
assert all(len(b)==10 for b in paired.values())
print('tasks arm total full issued_wrong abstain correct_points total_points')
for group,ts in [('all',range(4,35)),('composition',set(range(4,35))-{21,22}),('new',range(31,35)),('abs',[21]),('conditional',[22])]:
    for name in ('N','Direct','Mixed','NoCheck','Disjoint','Raw','Flat','Shuffled'):
        g=[v[name] for k,v in paired.items() if k[3] in ts]
        full=sum(r['hit']==64 for r in g)
        wrong=sum(r['nodes']>0 and r['hit']!=64 for r in g)
        print(group,name,len(g),full,wrong,len(g)-full-wrong,sum(r['hit'] for r in g),len(g)*64)
        if name=='N':
            print('challenge signed true_accept true_reject altered_reject altered_accept total_each',
                  *[sum(r['signed'][j] for r in g) for j in range(4)],(full+wrong)*64)
for tag in ('fresh8','fresh32'):
    files=sorted((root/'N/old').glob('scores-*.json'))
    assert len(files)==3
    data=[json.loads(f.read_text())[tag] for f in files]
    print(tag,sum(d['correct'] for d in data),sum(len(d['hits']) for d in data))
