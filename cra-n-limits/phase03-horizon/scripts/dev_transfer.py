from judge import *
from switch import score_switch
def describe(path):
    groups=defaultdict(list)
    for sub in sorted(path.glob('*-K-*')):
        if not (sub/'final/run.json').exists():continue
        s,_,method=sub.name.split('-',2);s=int(s);assert s in SEEDS['dev']
        get=lambda k:(ROOT/'tmp'/str(s)/'data'/k).read_bytes()
        f=json.loads((sub/'fit.json').read_bytes());k='final'
        a=score_switch(s,get,(sub/k/'graph').read_bytes())
        a.update(memory_scores((sub/k/'events').read_bytes(),get('bound/answer')))
        a['n']=sum(x['chosen']for x in f['rounds'])
        a['spend']=f['pre_tail']/1e9;a['steps']=f['cursor']['math']
        a['end']=int(any(f['checkpoints'][-1].get('interaction',[False])))
        t=[json.loads((sub/f'r{i}'/'feedback.json').read_bytes())for i in range(4)]
        a['regret']=sum(max(0.,(1-2*j['chosen'])*sum(j['effect']))for j in t)/16
        groups[method].append(a)
    keys='old_L old_H3 new_H3 new_Mixed new_Legal3 R n end regret spend steps'.split()
    print(path.name,*keys)
    for method,rows in sorted(groups.items()):
        print(method,len(rows),*[format(mean(a[k]for a in rows)*(1 if k in ('n','end','spend','steps')else 100),'.2f')for k in keys])
for d in sys.argv[1:]:describe(Path(d))
