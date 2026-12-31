import json,sys
from collections import defaultdict
r=defaultdict(dict)
for line in open(sys.argv[1]):
 v=json.loads(line)
 key=tuple(v[x] for x in ('seed','n','case','t'))
 assert v['arm'] not in r[key]
 r[key][v['arm']]=v
def show(title,g):
 ok=lambda b:b['hit']==64
 z=[b['N'] for b in g]
 old=[b for b in g if not ok(b['M']) and not ok(b['L'])]
 print(title,len(g),*[sum(ok(b[a]) for b in g) for a in g[0]],len(old),sum(ok(b['N']) for b in old),sum(v['nodes']>0 for v in z),sum(v['log']['exhausted'] for v in z),sum(v['accept'] for v in z),sum(v['reject'] for v in z),sum(v['work'] for v in z),sum(v['calls'] for v in z))
print('group total',*next(iter(r.values())),'miss_both recovered issued exhausted accept reject work calls')
for t in sorted(set(k[3] for k in r)):show(t,[v for k,v in r.items() if k[3]==t])
for a,b in [(4,12),(12,18),(18,21),(4,21),(21,23),(23,27),(4,27),(27,31),(4,31),(31,35),(4,35)]:
 for seed in (0,101,211,307):
  show(f'{a}-{b-1}/{seed or "*"}',[v for k,v in r.items() if a<=k[3]<b and (not seed or k[0]==seed)])
