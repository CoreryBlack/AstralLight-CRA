"""Score only after predictions have been written. Match canonical operand indices."""
import sys,json
from fractions import Fraction
from pathlib import Path
from collections import Counter,defaultdict
w=Path(sys.argv[1])
d=Path('experiments/verification/cra-school-v1/paired-v1')
def read(p):return json.loads(p.read_bytes())
def value(pair):
    if pair is None:return None
    n,b=pair
    assert int(n)==n and int(b)==b and b!=0
    return Fraction(int(n),int(b))
scores=defaultdict(Counter)
fail=[]
for seed,id in zip((101,211,307),(11,23,37)):
    q=read(d/f'later{id}/fresh-paper.json')
    gold=read(d/f'later{id}/fresh-predictions.json')['answers']
    rows=read(w/f'pred-{seed}.json')
    assert [i for i,r in rows]==[i for i,x in enumerate(q) if 'Expression' in x]
    for i,arms in rows:
        a=gold[i]
        target=value(a['value']['Quantity'])
        wanted=list(zip(a['order'],map(value,a['steps'])))
        x=q[i]['Expression']
        assert len(arms) in [5,7,8]
        for arm,r in zip(['full','serial','permute','no_wrap','no_contact','no_series','no_transition','identity'],arms):
            got=[(j,value(p)) for j,p in r['steps']]
            right=value(r['answer'])==target
            keys=[arm]
            if arm=='full':
                keys+=[str(seed),x['world'],'power' if '^' in x['text'] else 'other']
                if got!=wanted or not right:fail.append([seed,i,x,r,a])
            for k in keys:
                c=scores[k]
                c['n']+=1
                c['answered']+=r['answer'] is not None
                c['correct']+=right
                c['steps']+=len(wanted)
                c['hit']+=sum(u==v for u,v in zip(wanted,got))
                c['plan']+=[j for j,_ in got]==a['order']
                c['full']+=right and wanted==got
assert (scores['full']['n'],scores['full']['steps'])==(7341,40177)
print(json.dumps(scores,indent=2))
(w/'misses.json').write_text(json.dumps(fail))
