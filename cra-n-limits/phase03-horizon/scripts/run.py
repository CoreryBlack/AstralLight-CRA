"""Chronological development pass and two sealed, unfiltered formal cohorts."""
from panel import *
from collections import Counter
def validate_tools(dev=False):
    assert __debug__ and lock()==(ROOT/'cfg/panel.json').read_bytes()
    assert ENGINE==STUDY
    if not dev:verify_sources()
    for base in [REF,V7,STUDY]:
        for line in (base/'build.sha256').read_text().splitlines():
            dig,name=line.split('  ');assert sha((base/name).read_bytes())==dig
def check_costs(f,b,m):
    assert f['budget']==b and f['rss']<=C['peak_rss'] and f['forced'] is None
    if m not in C['reference']:
        assert f['peak_train_state']<=C['state'] and f['peak_neural']<=2407 and f['resume']==0
        if b=='F':assert f['cursor']['math']==f['cursor']['events']==2048
    if b=='K':
        cap=C['K'] if m in ['Locked-Graph','Locked-Recall'] else C['limit']
        assert cap*.98<=f['cost']['inst']<=cap,(b,m,f['cost']['inst'],cap)
def run_seed(s,path):
    start=time.monotonic()
    path.parent.mkdir(exist_ok=True,parents=True)
    assert not path.exists()
    if shutil.disk_usage(ROOT).free<2*(1<<30):raise OSError('reserve before next seed '+str(s))
    box=Path(tempfile.mkdtemp(dir=ROOT/'tmp',prefix='cohort-'+str(s)+'-'))
    top=box/'packet';d=top/'data'
    work=top/'jobs';work.mkdir(parents=True)
    test=top/'readout';test.mkdir()
    lesson_hash=prepare_data(s,d,box)
    write(top/'exposure.json',dump(lesson_hash))
    print(s,'prepared',round(time.monotonic()-start,2),'s',flush=True)
    def fit(j):
        b,m=j;p=work/jobname(*j)
        command(*launch(s,m,b,box/learn_dir(m),p))
        f=json.loads((p/'fit.json').read_bytes());check_costs(f,b,m)
    # Interleave both budgets and all methods in a deterministic neutral order.
    r=stream(s^0x71327)
    items=sorted(jobs(),key=lambda j:next(r))
    with ThreadPoolExecutor(JOBS)as pool:
        for i,_ in enumerate(pool.map(fit,items),1):
            if i%50==0:print(s,'fit',i,'of',len(items),round(time.monotonic()-start,3),flush=True)
    assert lesson_hash=={k:hashes(box/k)for k in lesson_hash}
    fits=hashes(work);write(top/'training.sha256',sha(dump(fits)).encode())
    print(s,'trained',len(items),round(time.monotonic()-start,2),'s',flush=True)
    def exam(j):
        b,m=j;p=work/jobname(*j);out=test/jobname(*j);out.mkdir()
        for argv in inference(d,b,m,p,out):
            command(*argv)
            y=json.loads((argv[6]/'run.json').read_bytes())
            assert y['rss']<=C['peak_rss']
            calc=y['load']['inst']+sum(row['inst']for row in y['cost'])
            assert calc<=C['inference'],(s,b,m,argv[6],calc)
    with ThreadPoolExecutor(JOBS)as pool:list(pool.map(exam,items))
    assert fits==hashes(work)
    writes=hashes(test);write(top/'predictions.sha256',sha(dump(writes)).encode())
    write(top/'seed.json',dump({'seed':s,'init':initialization(s,'first'),'jobs':items,'panel':sha(lock())}))
    print(s,'predicted',len(writes),round(time.monotonic()-start,2),'s',flush=True)
    dest=path.with_suffix('.partial')
    size=bundle(top,dest)
    # Never clobber an existing specimen. Retain the work tree on any failure.
    os.link(dest,path);dest.unlink()
    print(s,'verified',size,'bytes',sha(path.read_bytes()),round(time.monotonic()-start,2),'s',flush=True)
    shutil.rmtree(box)
if __name__=='__main__':
    phase=sys.argv[1];assert phase in ('dev',*BATCHES,'all')
    validate_tools(phase=='dev')
    print('phase',phase,'workers',JOBS,'panel',sha(lock()),'UTC',time.strftime('%FT%TZ',time.gmtime()),flush=True)
    for body,s,path in list_seeds(phase):
        if len(sys.argv)>2 and str(s)not in sys.argv[2:]:continue
        if path.exists():
            z,idx,get=read_track(path)
            with z:
                assert json.loads(get('seed.json'))['panel']==sha(lock())
                assert json.loads(get('seed.json'))['seed']==s
                verify_packet(z,idx,get)
            print(s,'already verified',flush=True);continue
        run_seed(s,path)
        if phase!='dev':validate_tools()
    print('done',phase,time.strftime('%FT%TZ',time.gmtime()),flush=True)
