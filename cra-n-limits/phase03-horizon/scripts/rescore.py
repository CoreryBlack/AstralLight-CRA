"""Independent rescore entry point. The source of truth is archived predictions, not checkpoints.
Use a NEW output directory to keep both results. Restart with --resume only for the same source."""
from common import ROOT,Path,SEEDS,BATCHES,sha,hashes,command,sys,dump,write
import argparse,subprocess as sp,os,time,concurrent.futures as pool,json
def same(left,right):
    a=hashes(left);b=hashes(right)
    if a!=b:
        problems=[k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)]
        raise ValueError(f'different files {left} {right} {problems[:10]}')
    return dict(items=len(a),sha256=sha(dump(a)))
def start():
    assert __debug__ and Path.cwd()==ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['all',*SEEDS])
    p.add_argument('output',type=Path)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--compare',action='store_true')
    p.add_argument('--resume',action='store_true')
    opts=p.parse_args()
    if opts.jobs<1:raise ValueError('at least one worker')
    start=time.monotonic()
    sp.run([sys.executable,'scripts/lock.py','verify'],check=True)
    dest=opts.output.absolute();phase=opts.phase
    stamp=dump(dict(phase=phase,protocol=sha((ROOT/'cfg/freeze.sha256').read_bytes()),
        data=os.getenv('SEPARATE_REPRODUCTION','sealed')))
    if not opts.resume:
        dest.mkdir(parents=True,exist_ok=False);write(dest/'purpose.json',stamp)
    else:assert (dest/'purpose.json').read_bytes()==stamp
    cohorts=BATCHES if phase=='all'else (phase,)
    def score(x):
        h,s=x;sub=dest/'evidence'/h/str(s)
        if not (sub/'verified.json').exists():
            sp.run([sys.executable,'-u','scripts/score.py',h,str(dest/'evidence'),str(s)],check=True)
        assert json.loads((sub/'verified.json').read_text())['scores']==1491
    with pool.ThreadPoolExecutor(max_workers=opts.jobs)as workers:
        list(workers.map(score,[(h,s)for h in cohorts for s in SEEDS[h]]))
    result={}
    for h in cohorts:
        target=dest/'statistics'/h
        if not (target/'paired.csv').exists():
            sp.run([sys.executable,'-u','scripts/stats.py',h,str(dest/'evidence'),str(dest/'statistics')],check=True)
        if opts.compare:
            result[h]={'evidence':same(ROOT/'evidence'/h,dest/'evidence'/h),'statistics':same(ROOT/'reports/analysis'/h,target)}
            print('identical',h,result[h],flush=True)
    write(dest/'outcome.json',dump(dict(checked=result,seconds=time.monotonic()-start)))
    print('verified',phase,round(time.monotonic()-start,1),'s',flush=True)
if __name__=='__main__':start()
