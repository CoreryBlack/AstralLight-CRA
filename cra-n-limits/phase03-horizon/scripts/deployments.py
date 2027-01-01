"""Bundle every dual-capability final model. No parameters or training traces are modified."""
from publication import *
from panel import jobs,task
from export import packets,sensor,direct,flatten,lines,EXE
from concurrent.futures import ThreadPoolExecutor
from after import rows
from pathlib import PurePosixPath
import stat
BASE='CRA-008-models'
SHORTCUTS=[('CRA',MAIN),('Free',MIRROR[2]),('Quick',MIRROR[0]),('Post',MIRROR[1]),('Hold',MIRROR[3]),
           ('Tf',PEERS[0]),('TfFree',PEERS[1]),('TfPost',PEERS[2]),
           ('TfPrior',PEERS[3]),('TfPriorFree',PEERS[4]),('TfPriorPost',PEERS[5]),
           ('Control','Long@ScopeDelayed'),('Direct',CASUAL[0]),('Locked','Locked-Trace')]
def what(t,m):
    for x,n in SHORTCUTS:
        if label(t,n)==m:return x
    for r in range(4):
        if primary(t).replace('Scope','ScopeFlip'+str(r))==m:return f'Flip{r+1}'
    return m
def kind(m):
    if m.endswith('Hindsight'):return 'knows_future'
    if 'Flip'in m:return 'forced'
    if m.endswith(('SeenOnFree','OtherOnFree','BothOnFree')):return 'manual'
    if m in C['reference']:return 'historical'
    if any(label(task(m),k)==m for _,k in SHORTCUTS[:13]):return 'comparison'
    return 'control'
def pack_seed(phase,seed,path,put,examples):
    """Return probes from committed outputs. read() is a SHA-256 checked zip reader."""
    unit=[];batch=f'{phase}/{seed}'
    arch,mapping,read=read_track(path)
    with arch:
        v=json.loads(read('data/first/private.json'))
        codec={k:v[k]for k in ('cue','left','right','glyph')}
        codec.update(shared_alphabet=True,symbols=json.loads(read('data/bound/design'))['code'])
        test=[(m,list(packets(read('data/'+m+'/challenge'))))for m in ('first','alternate')]
        rec=list(sensor(read('data/bound/challenge')))
        assert len(rec)==28 and all(len(z['streams'])==16 for z in rec)
        rx=lines([dict(kind='read',streams=rec[0]['streams'][:2]),dict(kind='read',streams=rec[-1]['streams'][-2:])])
        requests={}
        for world,seq in test:
            start,last=seq[0],seq[-1]
            q=lines([direct(codec,w)if world=='first'else w for w in (start,last)])+rx
            put(batch+'/'+world+'.jsonl',q)
            requests[world]=(q,2*len(start['frames']),2*len(last['frames']))
        seq=defaultdict(dict)
        for r in examples:
            if r['kind']=='branch':continue
            raw=bytes.fromhex(r['input'])
            for x,key in [('a','left'),('b','right')]:
                z=bytes(y for p,j in zip(r[x],r[x+'_states'])for y in (v['glyph'][int(p)],int(j)))
                assert seq[r[key]].setdefault(raw,z)==z
        for b,m in jobs():
            if m in ('Locked-Graph','Locked-Recall'):continue
            t=task(m);a=what(t,m);key=b+'-'+m
            start='jobs/'+key+'/final.ckpt'
            state=read(start)
            out='readout/'+key+'/final/'
            hdr=json.loads(read(out+'run.json'))
            assert hdr['checkpoint']==sha(state)and hdr['probe']=='normal'
            word='first'if t=='math'else'alternate'
            q,count,n=requests[word];g=read(out+'graph');x=read(out+'events')
            assert hdr['output']['graph']==sha(g) and hdr['output']['events']==sha(x)
            folder=f'{batch}/{b}/{t}/{a}'
            put(folder+'/model.ckpt',state)
            put(folder+'/codec.json',dump(dict(codec,checkpoint=sha(state),arithmetic_only=t=='math'))+b'\n')
            probes=[]
            for data,y in seq.pop(key,{}).items():
                frame,=packets(data)
                probes.append((direct(codec,frame)if t=='math'else frame,y))
            obs=dict(batch=phase,seed=seed,budget=b,course=t,name=a,arm=m,usage=kind(m),directory=folder,
                     registered_prompt=batch+'/'+word+'.jsonl',path=start,sha256=sha(state),size=len(state),
                     final_samples=4,witnesses=len(probes),source_id=mapping[start][0])
            assert obs['source_id']==obs['sha256']
            unit.append((obs,q+lines([row for row,_ in probes]),[g[:count],g[-n:],x[:2],x[-2:]]+[y for _,y in probes]))
        assert not seq and len(unit)==215
    return unit
def run(pair):
    root,(rec,prompt,expected)=pair
    sub=root/rec['directory']
    p=sp.run([root/'cra-horizon-demo',sub],input=prompt,capture_output=True)
    if p.returncode:raise RuntimeError((rec,p.stderr[-330:]))
    out=list(map(json.loads,p.stdout.splitlines()))
    assert len(out)==len(expected)
    alph=json.loads((sub/'codec.json').read_bytes())['glyph']
    for res,gold in zip(out,expected):
        if 'raw'in res:
            assert bytes(res['raw'])==gold
        else:
            assert flatten(res['glyph_and_state_low_first'])==gold,(rec,res,gold)
            if rec['course']=='math':
                assert res['display']==''.join(str(alph.index(d))for d in gold[::2][::-1])
    return dict(**rec,test_input=sha(prompt),test_output=sha(p.stdout),confirmed=len(out))
def assemble(phase,dest,receipt):
    verify_sources()
    assert not dest.exists() and not receipt.exists()
    dest.parent.mkdir(parents=True,exist_ok=True)
    H=groups(phase)
    witness={h:blocks(rows('sets',h,'witness.csv'),['seed'])for h in H}
    seen={};pending=[];catalog=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp')as tmpdir:
        box=Path(tmpdir);out=box/'deploy.zip'
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4)as archive:
            def put(key,data):
                assert key not in seen and '..'not in key and PurePosixPath(key).as_posix()==key
                entry=zipfile.ZipInfo(BASE+'/'+key,date_time=(2027,1,1,0,0,0))
                entry.create_system=3;entry.external_attr=(stat.S_IFREG|(0o755 if key=='cra-horizon-demo'else 0o644))<<16
                archive.writestr(entry,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
                seen[key]=sha(data)
            put('LICENSE',(ROOT/'LICENSE').read_bytes())
            put('cra-horizon-demo',EXE.read_bytes())
            put('README.md',(ROOT/'scripts/models.md').read_bytes())
            put('preregistration.md',(ROOT/'cfg/PREREGISTRATION.md').read_bytes())
            for h,s,path in list_seeds(phase):
                unit=pack_seed(h,s,path,put,witness[h][str(s),])
                pending+=unit;catalog.extend(rec for rec,_,_ in unit)
            table(box/'index.csv',catalog)
            put('index.csv',(box/'index.csv').read_bytes())
            put('SHA256SUMS',''.join(f'{v}  {n}\n'for n,v in sorted(seen.items())).encode())
        command('unzip','-q',out,'-d',box)
        root=box/BASE
        assert hashes(root).keys()==seen.keys()
        for name,digest in seen.items():
            assert sha((root/name).read_bytes())==digest
        assert (root/'cra-horizon-demo').read_bytes()==EXE.read_bytes()
        print('verified',len(seen),'files, loading',len(pending),'checkpoints from extracted archive',flush=True)
        results=[]
        with ThreadPoolExecutor(max_workers=2)as pool:
            for r in pool.map(run,((root,p)for p in pending)):
                results.append(r)
                if len(results)%215==0:print(r['batch'],r['seed'],len(results),'verified',flush=True)
        assert len(results)==215*sum(len(SEEDS[h])for h in H)
        os.link(out,dest)
    table(receipt,results)
    digest=sha(dest.read_bytes())
    write(dest.with_suffix('.zip.sha256'),(digest+'  '+dest.name+'\n').encode())
    print('complete',len(results),'models',sum(r['confirmed'] for r in results),'readouts',dest.stat().st_size,digest,flush=True)
if __name__=='__main__':assemble(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
