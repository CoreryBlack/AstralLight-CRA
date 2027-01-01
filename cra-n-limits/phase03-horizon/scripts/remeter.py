"""Same machine, new hardware stop. This is a reproducibility check, not another cohort."""
from publication import *
from stats import summarize,holm,hypotheses
import concurrent.futures as cf
import shutil
METHODS=[MAIN,*MIRROR,*PEERS,*CASUAL]
families=('parity','superiority','shared_memory')
POINTS=['warm.ckpt',*[f'point{i}.ckpt'for i in range(4)],'history.json','initial.state']
METRICS={'math':['L','X','H3','R','CL','XR','Near','Mixed','CH'],
         'switch':['old_L','new_Mixed','old_H3','new_H3','R','Near','old_Mixed']}
METRICS['late']=METRICS['switch']
def fit(kit,output,h,s,t):
    target=output/h/str(s)/(t+'.zip')
    if target.exists():
        f,idx,get=read_track(target)
        with f:
            for k in idx:get(k)
        return
    work=Path(tempfile.mkdtemp(prefix='meter-',dir=ROOT/'tmp'))
    start=time.monotonic()
    rng=stream(s^0xec168)
    methods=[label(t,m)for m in sorted(METHODS,key=lambda m:next(rng))]
    cmd=[sys.executable,kit/'rerun.py',t,work/'jobs','--batch',h,'--seed',str(s),'--mode','meter','--methods',*methods]
    result=sp.run(cmd,stdout=sp.PIPE,stderr=sp.STDOUT)
    write(work/'process.log',result.stdout)
    if result.returncode:raise RuntimeError(f'Inspect {work} '+result.stdout[-1250:].decode())
    assert len(load(work/'jobs/results.csv'))==len(methods)
    target.parent.mkdir(exist_ok=True,parents=True)
    temp=target.with_suffix('.part')
    n=bundle(work,temp)
    os.link(temp,target);temp.unlink()
    print(h,s,t,round(time.monotonic()-start,1),n,sha(target.read_bytes()),flush=True)
    shutil.rmtree(work)
def collect(phase,kit,output):
    verify_sources()
    kit=kit.absolute()
    sp.run(['shasum','-a','256','--quiet','-c','SHA256SUMS'],check=True,cwd=kit)
    for name in ('horizon','assess','exact'):
        assert (kit/'arm64'/name).read_bytes()==(ENGINE/name).read_bytes()
    assert (kit/'rerun.py').read_bytes()==(ROOT/'scripts/kit/rerun.py').read_bytes()
    all_items=[(h,s,t)for h in groups(phase) for s in SEEDS[h]for t in TASKS]
    with cf.ThreadPoolExecutor(int(os.environ.get('JOBS','2')))as pool:
        list(pool.map(lambda x:fit(kit,output,*x),all_items))
    print('done',len(all_items)*len(METHODS),flush=True)

def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode())))
def check_runs(h,s,t,root,raw,base,first):
    pkg=root/h/str(s)/(t+'.zip')
    z,index,get=read_track(pkg)
    with z:
        for k in index:get(k)
        score=read_csv(get('jobs/results.csv'))
        assert {r['method']for r in score}=={label(t,m) for m in METHODS} and len(score)==12
        assert all(sha((ENGINE/name).read_bytes())==x for name,x in json.loads(get('jobs/run-info.json'))['engine'].items())
        rows=[]
        for r in score:
            m=r['method']
            assert r['batch']==h and r['seed']==str(s) and r['budget']=='K'and r['task']==t
            new=f'jobs/{s}/K-{m}/'
            orig=f'jobs/K-{m}/'
            fit=json.loads(get(new+'fit/fit.json'))
            old=json.loads(first(orig+'fit.json'))
            assert fit['forced'] is None and fit['resume']==0
            bill=fit['cost']['inst'];assert .98*C['limit']<=bill<=C['limit']
            assert fit['peak_train_state']<=C['state'] and fit['rss']<=C['peak_rss']
            for key in ['initial','peak_neural','policy','method','data','budget','seed']:
                assert fit[key]==old[key]
            snap=new+'prediction/'
            payment=json.loads(get(snap+'run.json'))
            assert payment['rss']<=C['peak_rss']
            ticks=payment['load']['inst']+sum(y['inst']for y in payment['cost'])
            assert ticks<=C['inference']
            match=lambda key:index[new+'fit/'+key]==base[orig+key]
            before=all(match(k) for k in POINTS)
            decisions=all(match(f'r{j}/{k}.json')for j in range(4)for k in ('commit','feedback'))
            pred=all(index[snap+k]==base[f'readout/K-{m}/final/{k}']for k in payment['output'])
            gap=fit['tail']-old['tail']
            stable=match('final.ckpt')
            assert not stable or pred
            past=raw[str(s),m]
            assert int(float(past['instructions']))==old['cost']['inst']
            assert int(r['instructions'])==bill and int(r['tail'])==fit['tail']
            record=dict(batch=h,seed=s,task=t,method=m,sha256=sha_key(pkg),
                earlier=int(before),decisions=int(decisions),same_tail=int(gap==0),same_model=int(stable),
                same_prediction=int(pred),same_complete=int(r['same']),old_cost=old['cost']['inst'],cost=bill,
                old_tail=old['tail'],tail=fit['tail'],gap=gap,read_cost=ticks,rss=fit['rss'],read_rss=payment['rss'])
            c=json.loads(get(new+'check.json'))['counts']
            assert set(c)==set(METRICS[t])
            for k in METRICS[t]:
                p=float(past[k]);q=float(r[k]);assert q==c[k][0]/c[k][1]
                assert not pred or p==q
                record['first_'+k]=p;record['second_'+k]=q;record['delta_'+k]=q-p
            rows.append(record)
    return rows
@lru_cache(None)
def sha_key(f):
    return sha(f.read_bytes())
def verify(phase,archives,out):
    for h in groups(phase):
        by={(a['seed'],a['method']):a for a in load(ROOT/'reports/analysis'/h/'by_seed.csv')if a['budget']=='K'}
        r=[]
        for _,s,path in list_seeds(h):
            file,idx,get=read_track(path)
            with file:
                for t in TASKS:r+=check_runs(h,s,t,archives,by,idx,get)
        d={(a['seed'],a['method']):a for a in r}
        assert len(r)==len(SEEDS[h])*36==len(d)
        results=[];comparisons=[]
        for t in TASKS:
            for name in METHODS:
                m=label(t,name)
                q=[d[s,m]for s in SEEDS[h]]
                for k in METRICS[t]:
                    delta=[a['delta_'+k]for a in q]
                    results.append(dict(batch=h,task=t,method=m,metric=k,n=len(q),
                        identical=sum(x==0 for x in delta),higher=sum(x>0 for x in delta),lower=sum(x<0 for x in delta),
                        first=mean(a['first_'+k]for a in q),second=mean(a['second_'+k]for a in q),
                        difference=mean(delta),max_abs=max(map(abs,delta))))
        registered={(v['group'],v['task'],v['metric'],v['baseline']):v for v in load(ROOT/'reports/analysis'/h/'comparisons.csv') if v['budget']=='K'}
        for g in families:
            items=[];raw=[]
            for group,t,k,m,margin,direction in hypotheses():
                if g!=group:continue
                prev=registered[g,t,k,m]
                x=[d[s,primary(t)]['second_'+k]for s in SEEDS[h]]
                y=[d[s,m]['second_'+k]for s in SEEDS[h]]
                assert direction==1 and float(prev['margin'])==margin
                raw.append([a-b+margin for a,b in zip(x,y)])
                items.append(dict(batch=h,group=g,task=t,metric=k,baseline=m,margin=margin,
                     first=float(prev['difference']),first_decision=prev['decision'],new_primary=mean(x),new_other=mean(y)))
            assert len(raw)==len(items)==24
            tests=summarize(raw,True)
            for row,values,hp in zip(items,tests,holm([v[-1] for v in tests])):
                a,std,lo,hi,p=values
                dec='pass'if hp<.05 and lo>0 else 'below'if hp<.05 and hi<0 else 'open'
                row.update(difference=a-row['margin'],sd=std,lo=lo-row['margin'],hi=hi-row['margin'],p=p,
                    holm=hp,decision=dec,changed=int(dec!=row['first_decision']))
            comparisons+=items
        for name,data in [('individual',r),('estimates',results),('comparisons',comparisons)]:
            table(out/h/(name+'.csv'),data)
        print('checked',h,len(d),'new measurements',len(comparisons),'identical comparisons',sum(x['changed']==0 for x in comparisons),flush=True)

if __name__=='__main__':
    assert __debug__
    op,phase,first,second=sys.argv[1:]
    dict(run=collect,verify=verify)[op](phase,Path(first),Path(second))
