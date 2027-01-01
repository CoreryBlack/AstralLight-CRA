"""Blind enumeration of all 1/2 frame anonymous inputs. No supervision."""
from publication import *
from first_error import MODELS
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from direct import BULK
BIN_RANGE=ROOT/'review/range/cra-range'
PANEL=(*MODELS,'LongContrast@BothOnFree')
OBS=['LongContrast@SeenOnFree','LongContrast@OtherOnFree']
SLOTS={8:'quick',88:'plus',232:'post',376:'later'}
def jobs(h,s,get,branches):
    root=ROOT/'review/paired'/h/str(s)
    for r in load(root/'branches.csv'):
        m,t=r['method'],r['task'];rnd,arm,u=(int(r[k]) for k in ('round','arm','updates'))
        assert m in [p+primary(t) for p in BASES]
        source=f'{m}/r{rnd}-{SLOTS[u]}{arm}'
        ck=branches(source+'.ckpt')
        assert sha(ck)==r['checkpoint']
        yield dict(batch=h,seed=s,task=t,budget='K',method=m,kind='branch',round=rnd,arm=arm,step=u,
                      source=source+'.ckpt',key=source,ck=sha(ck)),ck,branches(source+'/graph')
    for t in TASKS:
        shifts=[primary(t).replace('Scope','ScopeFlip'+str(j)) for j in range(4)]
        for b in C['budgets']:
            keys=[label(t,m)for m in PANEL+tuple(OBS if t!='math'else [])]+(shifts if b=='K'else[])
            for m in keys:
                f=b+'-'+m
                src='jobs/'+f+'/final.ckpt'
                ck=get(src)
                flipped=m in shifts
                yield dict(batch=h,seed=s,task=t,budget=b,method=m,kind='flip'if flipped else'final',
                     round=shifts.index(m)if flipped else -1,arm=-1,step=0,
                     source=src,key=f,ck=sha(ck)),ck,get('readout/'+f+'/final/graph')
def ins(ck,a,b):
    assert len(a)==400 and len(b)==80000
    ans=sp.run([BIN_RANGE],input=ck+a+b,capture_output=True)
    if ans.returncode:raise RuntimeError(ans.stderr.decode())
    q=ans.stdout;assert len(q)==4002 and max(q[:2])<2
    return q
Q1=BULK/'p1-000';Q2=BULK/'p2-000'
def validate(r,info,a,b):
    assert info['inputs']==[sha(Q1.read_bytes()),sha(b''),sha(b''),sha(Q2.read_bytes()),sha(b'')]
    assert info['output']=={'graph':sha(a),'far':sha(b)} and info['checkpoint']==r['ck'] and info['probe']=='normal'
    return info['load']['inst']+sum(n['inst']for n in info['cost'])
def views(stack,h,s,path):
    paired=ROOT/'review/paired'/h/str(s)/'prefix.zip'
    files=[]
    for p in (path,paired,ROOT/'review/direct'/h/(str(s)+'.zip')):
        z,_,get=read_track(p);stack.enter_context(z);files.append(get)
    return files
def complete(bank,probe):
    # The next query depends only on a prefix the deployed model actually emitted.
    state=bytearray(bank)
    surplus=cost=0
    for c in range(2):
        paths={0:(b'',b'')};queue=[0]
        for prior in queue:
            inputs,outputs=paths[prior]
            offset=2+(10*c+prior)*200
            if state[offset]==255:
                assert set(state[offset:offset+200])=={255}
                n=len(inputs)//2+1
                assert 3<=n<=10 and outputs[-1]==prior
                words=b''.join(bytes([n,c])+inputs+bytes(divmod(i,10))for i in range(100))
                raw,inst=probe(f'x{c}{prior}',words)
                assert len(raw)==2*n*100 and max(raw)<10
                for k,r in enumerate(chunks(raw,2*n)):
                    assert r[:-2]==outputs
                    state[offset+k*2:offset+k*2+2]=r[-2:]
                surplus+=100;cost+=inst
            assert max(state[offset:offset+200])<10
            for k in range(100):
                pos=offset+2*k;next0=state[pos+1]
                if next0 not in paths:
                    paths[next0]=inputs+bytes(divmod(k,10)),outputs+state[pos:pos+2]
                    queue.append(next0)
        assert set(queue)=={k for k in range(10) if state[2+(c*10+k)*200]!=255}
    return bytes(state),surplus,cost
def verify_extra(r,q,a,run):
    assert run['checkpoint']==r['ck']and run['inputs']==[sha(q)]+[sha(b'')]*4 and run['probe']=='normal'
    assert run['output']=={'graph':sha(a)}
    return a,run['load']['inst']+sum(k['inst'] for k in run['cost'])


def one(dest,h,s,path):
    marker=time.perf_counter()
    out=dest/h/f'{s}.zip'
    if out.exists():
        print('already sealed',out,flush=True);return
    out.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        get,branches,compare=views(stack,h,s,path)
        tmp=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT/'tmp')))
        stage=tmp/'snap';stage.mkdir()
        proof=[]
        for r,ck,_ in jobs(h,s,get,branches):
            name=r['key']
            sub=stage/name;sub.parent.mkdir(parents=True,exist_ok=True)
            filename=tmp/'archive'/name;write(filename,ck)
            command(ENGINE/'assess',filename,Q1,'-','-','normal',sub,Q2,'-')
            a=(sub/'graph').read_bytes();b=(sub/'far').read_bytes()
            cost=validate(r,json.loads((sub/'run.json').read_bytes()),a,b)
            def probe(k,words):
                pr=sub/(k+'.input')
                write(pr,words)
                command(ENGINE/'assess',filename,pr,'-','-','normal',sub/k,'-','-')
                return verify_extra(r,words,(sub/k/'graph').read_bytes(),json.loads((sub/k/'run.json').read_bytes()))
            bank,extra,fee=complete(ins(ck,a,b),probe)
            write(sub/'edges',bank)
            if r['task']=='math' and r['kind']=='final' and any(label('math',x)==r['method']for x in MODELS):
                assert compare(name+'/p1-000/graph')==a and compare(name+'/p2-000/graph')==b
            proof.append(dict(**r,inst=cost+fee,extra=extra,edges=sha(bank)))
        assert len(proof)==380 and len({r['key']for r in proof})==380
        write(stage/'log.json',dump(proof))
        sz=bundle(stage,tmp/'archive.zip');os.link(tmp/'archive.zip',out)
        print(h,s,len(proof),round(time.perf_counter()-marker,2),sz,sha(out.read_bytes()),flush=True)
if __name__=='__main__':
    verify_sources()
    phase,dest=sys.argv[1:3]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('JOBS',1)))as pool:
        workers=[pool.submit(one,Path(dest),h,s,path)for h,s,path in list_seeds(phase) if len(sys.argv)==3 or str(s) in sys.argv[3:]]
        for worker in workers:worker.result()
