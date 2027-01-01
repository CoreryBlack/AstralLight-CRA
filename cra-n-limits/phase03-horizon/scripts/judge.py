"""Launch CPU models with a training directory that contains four files only."""
from streams import *
from concurrent.futures import ThreadPoolExecutor
JOBS=int(os.environ.get('JOBS','4'))

def parallel(tasks):
    with ThreadPoolExecutor(JOBS)as pool:return list(pool.map(lambda args:command(*args),tasks))

def launch(seed,method,budget,learn,path,forced=None,engine=STUDY):
    a=initialization(seed,'first')
    t=learn/'first';m=learn/'course'
    if method in ('Adaptive007','Speed007','Stay007'):
        return [V7/'evolve',path,a,method[:-3],budget,t,m,'-'if forced is None else dump(forced).decode()]
    if method in C['reference']:
        g,h=method.split('-')
        return [REF/'join',path,a,g,'Prior',h,budget,t if h!='Recall'else'-',m if h!='Graph'else'-',
                '-' if forced is None else ','.join(map(str,forced))]
    return [engine/'horizon',path,a,method,budget,t,m,'-'if forced is None else dump(forced).decode()]

def apply(method,ckpt,d,p,engine=STUDY,final=True,cut='normal',new_eval=True):
    graph=method!='Locked-Recall';mem=method!='Locked-Graph'
    args=[ckpt,d/'first/challenge'if graph else'-',d/'bound/challenge'if mem else'-',
        d/'bound/compose'if final and graph and mem else'-',cut,p]
    return ([engine/'assess',*args,d/'extension/q' if graph and final else '-',d/'extension/x' if mem and final else '-']
        if new_eval else [REF/'apply',*args])

def quick(seed,d,p):
    w=World(seed,'first',lambda k:(d/k).read_bytes())
    score={}
    if (p/'graph').is_file():score.update(graph_scores(w,(p/'graph').read_bytes()))
    if (p/'events').is_file():score.update(memory_scores((p/'events').read_bytes(),(d/'bound/answer').read_bytes()))
    if (p/'compound').is_file():score.update(composition_scores(w,json.loads((d/'bound/index').read_bytes()),(p/'compound').read_bytes(),(p/'graph').read_bytes()))
    return ' '.join(k+' '+format(score[k]*100,'.2f') for k in ['H3','L','Mixed','R','CL']if k in score)

def pilot(folder,names,budget='K',engine=STUDY,amount=3,full=True):
    path=Path(folder);path.mkdir(parents=True)
    seeds=SEEDS['dev'][:amount]
    run=[(s,m,ROOT/'tmp'/str(s),path/f'{s}-{budget}-{m}') for s in seeds for m in names]
    parallel([launch(s,m,budget,t/'learn',f,engine=engine)for s,m,t,f in run])
    parallel([apply(m,f/'final.ckpt',t/'data',f/'test',engine,full,new_eval=not m in C['reference'])for s,m,t,f in run])
    for s,m,t,f in run:
        print(s,m,quick(s,t/'data',f/'test'),flush=True)
    print('elapsed %.2f'%(time.monotonic()-started))

if __name__=='__main__':
    started=time.monotonic()
    pilot(sys.argv[1],sys.argv[2:],os.getenv("BUDGET","K"),Path(os.environ["BIN"]),int(os.getenv('N','3')),os.getenv('FULL','1')=='1')

def transfer_apply(ckpt,d,p,engine=STUDY):
    return [engine/'assess',ckpt,d/'alternate/challenge',d/'bound/challenge','-','normal',p,'-','-']
def alternate(folder,names,engine=STUDY):
    from switch import score_switch
    path=Path(folder);path.mkdir(parents=True)
    run=[(s,m,ROOT/'tmp'/str(s),path/f'{s}-K-{m}')for s in SEEDS['dev'] for m in names]
    parallel([launch(s,m,'K',t/('late' if 'JointLate' in m else 'alt'),p,engine=engine)for s,m,t,p in run])
    parallel([transfer_apply(p/(k+'.ckpt'),t/'data',p/k,engine)for s,m,t,p in run for k in ('warm','final')])
    for s,m,t,p in run:
        report=[]
        for k in ['warm','final']:
            get=lambda f:(t/'data'/f).read_bytes()
            r=score_switch(s,get,(p/k/'graph').read_bytes())
            r.update(memory_scores((p/k/'events').read_bytes(),get('bound/answer')))
            report.extend(f'{v}={r[v]*100:.2f}'for v in ['old_H3','old_L','new_H3','new_Mixed','R'])
        d=json.loads((p/'fit.json').read_bytes())
        print(s,m,round(d['pre_tail']/1e9,2),*[w['chosen']for w in d['rounds']],*report,flush=True)

