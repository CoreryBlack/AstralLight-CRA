"""Audit final readouts by direct blind inference on anonymous words. No training."""
from publication import *
from concurrent.futures import ThreadPoolExecutor
from first_error import MODELS
from universe import header
from guard import World
BULK=ROOT/'review/direct/inputs'
SCORE=ROOT/'review/read-whole'
def plan():
    for b in C['budgets']:
        for m in MODELS:
            x=label('math',m)
            for n in (1,2,3):
                if n==3 and (b!='K' or m not in [k+MAIN for k in BASES]):continue
                yield b,x,n
def questions(n):
    paths=sorted(BULK.glob(f'p{n}-*'))
    assert len(paths)==(100 if n==3 else 1)
    for j,p in enumerate(paths):
        assert p.name==f'p{n}-{j:03}'
        yield p
def validate(x,q,n,answers,checkpoint):
    assert len(q)%(2+2*n)==0
    count=len(q)//(2+2*n)
    assert x['checkpoint']==sha(checkpoint) and x['probe']=='normal'
    assert x['inputs']==[sha(q)]+[sha(b'')]*4
    assert x['output']=={'graph':sha(answers)} and len(answers)==2*n*count
    return count,x['load']['inst']+sum(f['inst'] for f in x['cost'])
def target(root,h,s):
    return root/h/f'{s}.zip'
def execute(root,h,s,path):
    start=time.monotonic()
    dest=target(root,h,s)
    if dest.exists():
        print('already recorded',h,s,flush=True);return
    dest.parent.mkdir(parents=True,exist_ok=True)
    z,_,get=read_track(path)
    with z,tempfile.TemporaryDirectory(dir=ROOT/'tmp') as base:
        stage=Path(base);work=stage/'log';work.mkdir()
        reports=[]
        for b,m,n in plan():
            name=b+'-'+m
            ck=get('jobs/'+name+'/final.ckpt')
            saved=stage/name
            if n==1:
                write(saved,ck)
                (work/name).mkdir()
            count=inst=0
            for p in questions(n):
                out=work/name/p.name
                command(ENGINE/'assess',saved,p,'-','-','normal',out,'-','-')
                i,j=validate(json.loads((out/'run.json').read_bytes()),p.read_bytes(),n,(out/'graph').read_bytes(),ck)
                count+=i;inst+=j
            assert count==2*100**n
            reports.append(dict(batch=h,seed=s,budget=b,method=m,width=n,count=count,inst=inst,state=sha(ck)))
        assert len(reports)==47
        write(work/'blind.json',dump(reports))
        size=bundle(work,stage/'record.zip')
        os.link(stage/'record.zip',dest)
        print(h,s,round(time.monotonic()-start,2),size,sum(x['count'] for x in reports),flush=True)
def ledger(h):
    rows={}
    with gzip.open(ROOT/'review/domain/original'/h/'integers.csv.gz','rt') as fp:
        for r in csv.DictReader(fp):
            if int(r['width'])<=3:
                k=tuple(r[f]for f in ['seed','budget','method','context','domain','width'])
                assert k not in rows
                rows[k]=[int(r[f])for f in ['total','good','unresolved']]
    return rows
def audit(source,h,s,path,expect):
    rows=[];proof=[]
    z,_,get=read_track(path);u,idx,read=read_track(target(source,h,s))
    with z,u:
        v=World(s,'first',lambda k:get('data/'+k))
        alpha=header(v,b'')[:-4];assert len(alpha)==132
        assert len(idx)==689
        for b,m,n in plan():
            name=b+'-'+m;ck=get('jobs/'+name+'/final.ckpt')
            q=[];a=[];cost=count=0
            for p in questions(n):
                root=name+'/'+p.name+'/'
                run=json.loads(read(root+'run.json'))
                x=p.read_bytes();y=read(root+'graph')
                c,i=validate(run,x,n,y,ck)
                count+=c;cost+=i;q.append(x);a.append(y)
            assert count==2*100**n
            proof.append(dict(batch=h,seed=s,budget=b,method=m,width=n,count=count,inst=cost,state=sha(ck)))
            word=alpha+bytes([n])+b''.join(q)+b''.join(a)
            scores=sp.run([SCORE],input=word,stdout=sp.PIPE,check=True).stdout.decode().splitlines()
            assert len(scores)==4
            for j,line in enumerate(scores):
                c,d,ok,den=map(int,line.split())
                assert (c,d)==divmod(j,2)
                op=['add','sub'][c];domain=['all','held'][d]
                total,good,unknown=expect[str(s),b,m,op,domain,str(n)]
                assert den==total and good<=ok<=good+unknown,(h,s,b,m,n,c,d,den,total,ok,good,unknown)
                rows.append(dict(batch=h,seed=s,budget=b,method=m,context=op,domain=domain,width=n,
                        total=total,observed=ok,lower=good,upper=good+unknown))
        assert proof==json.loads(read('blind.json'))
        assert len(rows)==188 and sum(r['count']for r in proof)==6444400
    return rows,proof
def summary(phase,source,out):
    for h in groups(phase):
        expected=ledger(h)
        obs=[];meter=[]
        for _,s,path in list_seeds(h):
            a,b=audit(source,h,s,path,expected);obs.extend(a);meter.extend(b)
        table(out/h/'by_seed.csv',obs)
        table(out/h/'proof.csv',meter)
        print(h,'blocks',len(meter)//47*344,'word scores',len(obs),'unresolved bounds',sum(r['upper']>r['lower'] for r in obs),
              'all inputs',sum(r['count']for r in meter),'legal',sum(r['total'] for r in obs if r['domain']=='all'),
              'inst',sum(r['inst']for r in meter),flush=True)
if __name__=='__main__':
    verify_sources()
    mode,phase=sys.argv[1:3];source=Path(sys.argv[3])
    if mode=='run':
        with ThreadPoolExecutor(max_workers=int(os.environ.get('JOBS',1))) as pool:
            jobs=[pool.submit(execute,source,h,s,p)for h,s,p in list_seeds(phase) if len(sys.argv)==4 or str(s)in sys.argv[4:]]
            for job in jobs:job.result()
    elif mode=='summary':summary(phase,source,Path(sys.argv[4]))
    else:raise ValueError(mode)
