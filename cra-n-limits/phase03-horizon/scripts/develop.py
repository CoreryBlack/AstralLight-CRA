"""Read development-only results with the same scoring routines as the public replay."""
from judge import *
def measure(s,path):
    root=ROOT/'tmp'/str(s)/'data'; assert s in SEEDS['dev']
    data=lambda k:(root/k).read_bytes()
    v=World(s,'first',data)
    p=lambda k:(path/'test'/k).read_bytes()
    r=graph_scores(v,p('graph'))
    r.update(memory_scores(p('events'),data('bound/answer')))
    if (path/'test/compound').exists():r.update(composition_scores(v,json.loads(data('bound/index')),p('compound'),p('graph')))
    if (path/'test/far').exists():r.update(extra_scores(data('extension/q'),data('extension/target'),p('far'),data('extension/x'),p('distant'),data('extension/y')))
    info=json.loads((path/'fit.json').read_bytes())
    if 'cursor' in info:
        rows=[json.loads((path/f"r{i}/feedback.json").read_bytes()) for i in range(4)]
        r['n']=sum(t['chosen']for t in rows)
        r['lost']=sum(max(0.,(1-2*t['chosen'])*sum(t['effect'])) for t in rows)/16
        r['g']=info['cursor']['math']
        r['cost']=info['cost']['inst']/1e9
    return r
def describe(dir):
    summary=defaultdict(list)
    for path in sorted(Path(dir).glob("*-*-*")):
        if not (path/'test/run.json').exists():continue
        s,b,m=path.name.split('-',2)
        summary[m].append(measure(int(s),path))
    wanted='H3 L Mixed X X48+ R XR CL n lost g cost'.split()
    print('method count',*wanted)
    for method,rows in sorted(summary.items()):
        fmt=lambda k:format(mean([t[k]for t in rows])*(1 if k in ('g','n','cost')else 100),'.2f')if k in rows[0]else'-'
        print(method,len(rows),*[fmt(k)for k in wanted])
if __name__=='__main__':
    for x in sys.argv[1:]:describe(x)
