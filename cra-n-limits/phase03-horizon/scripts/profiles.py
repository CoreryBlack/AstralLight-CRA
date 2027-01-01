"""Supplementary, post-lock reconstruction of the two learners in each encounter.
Never changes a training zip or supplies an exam to either branch of the training driver.
"""
from panel import *
from legacy import table
from switch import score_switch
from score import crosscheck
from run import validate_tools
PROGRAM=ROOT/'review/prefix/cra-horizon-examiner'
TASKS_TO_TEST=[(t,base+primary(t))for t in TASKS for base in ('','Tf','TfPrior')]
def work(s,source,folder):
    start=time.monotonic()
    tmp=Path(tempfile.mkdtemp(prefix='substudy-',dir=ROOT/'tmp'))
    d=tmp/'data';prepare_data(s,d,tmp)
    train=tmp/'archive';train.mkdir()
    out=tmp/'replayed';out.mkdir()
    analysis=tmp/'reports';analysis.mkdir()
    records=[];all_segments=[]
    z,idx,get=read_track(source)
    base=lambda m:'jobs/K-'+m+'/'
    def extract(m):
        x=train/m;x.mkdir()
        for k in idx:
            if k.startswith(base(m)):
                sub=k[len(base(m)):]
                if sub.startswith('r') or sub=='fit.json':write(x/sub,get(k))
    with z:
        assert {k[5:]:v for k,v in idx.items() if k.startswith('data/')}==hashes(d)
        for t,m in TASKS_TO_TEST:extract(m)
    bills=[]
    def restore(m):
        b=time.monotonic()
        command(PROGRAM,train/m,tmp/learn_dir(m),out/m)
        return time.monotonic()-b
    with ThreadPoolExecutor(JOBS)as pool:times=list(pool.map(restore,[m for t,m in TASKS_TO_TEST]))
    sealed=hashes(out)
    write(analysis/'pre.sha256',sha(dump(sealed)).encode())
    print('training prefix verified',s,round(time.monotonic()-start,1),flush=True)
    cases=[]
    for i,(t,m) in enumerate(TASKS_TO_TEST):
        for rec in json.loads((out/m/'evidence.json').read_bytes()):
            ck=out/m/rec['name']
            assert sha(ck.read_bytes())==rec['hash']
            stem=ck.stem;readout=out/m/stem
            alt=t!='math'
            cmd=[STUDY/'assess',ck,d/('alternate'if alt else 'first')/'challenge',
                d/'bound/challenge','-','normal',readout,d/'extension/q'if not alt else'-',d/'extension/x']
            cases.append((t,m,rec,readout,cmd))
    assert len(cases)==32*len(TASKS_TO_TEST)
    parallel([c[-1]for c in cases])
    contents=hashes(out)
    assert all(contents[k]==v for k,v in sealed.items())
    read=lambda k:(d/k).read_bytes()
    worlds={n:World(s,n,read)for n in ['first','machine']}
    groupmap={};pending=[];scores={}
    for t,m,rec,p,cmd in cases:
        run=json.loads((p/'run.json').read_bytes())
        assert run['checkpoint']==rec['hash'] and run['probe']=='normal'
        y={k:(p/k).read_bytes()for k in run['output']}
        assert {k:sha(blob)for k,blob in y.items()}==run['output']
        val=memory_scores(y['events'],read('bound/answer'))
        val.update(extra_scores(read('extension/q'),read('extension/target'),y.get('far'),read('extension/x'),y['distant'],read('extension/y')))
        if t=='math':val.update(graph_scores(worlds['first'],y['graph']))
        else:val.update(score_switch(s,read,y['graph'],views=worlds))
        pending.append(('K',m,t,p.name,y,{},False))
        scores['K',m,p.name]=val
        row=dict(seed=s,task=t,method=m,round=rec['round'],arm=rec['arm'],updates=rec['updates'],checkpoint=rec['hash'],inst=sum(c['inst']for c in run['cost'])+run['load']['inst'],
            math_seen=rec['seen'][0],wm_seen=rec['seen'][1],route0=int(rec['routes'][0]),route1=int(rec['routes'][1]),**val)
        all_segments.append(row);groupmap[m,rec['round'],rec['updates'],rec['arm']]=val
    check=crosscheck(s,read,pending,scores)
    for t,m in TASKS_TO_TEST:
        for k in range(4):
            query=train/m/f'r{k}'
            a=json.loads((query/'commit.json').read_bytes())
            b=json.loads((query/'feedback.json').read_bytes())
            f=a['decision'];quick,_,post,proposal,_=f['votes']
            assert proposal==f['change']==bool(b['chosen'])
            info=dict(seed=s,task=t,method=m,round=k,route=a['proposal']['address'],quick=int(quick),post=int(post),chosen=int(proposal),
                fast_score=f['scores'][0],late_score=f['scores'][2],forecast=f['scores'][3],
                b_actual=sum(b['effect'])/4,b_new=b['effect'][0],b_old=b['effect'][2],b_wm=b['effect'][1],b_wm_old=b['effect'][3])
            for at in (8,88,232,376):
                u=groupmap[m,k,at,0];v=groupmap[m,k,at,1]
                for key in u:
                    if key in ('H3','L','X','R','XR','new_Mixed','new_H3','old_L','old_H3'):
                        info[key+'_'+str(at)]=v[key]-u[key]
            records.append(info)
    table(analysis/'branches.csv',all_segments)
    table(analysis/'contrasts.csv',records)
    new=analysis/'prefix.zip'
    size=bundle(out,new)
    write(analysis/'proof.json',dump(dict(raw=sha(source.read_bytes()),examiner=sha(PROGRAM.read_bytes()),derived=check,seconds=time.monotonic()-start,
        archive=sha(new.read_bytes()),seconds_rebuild=times,predictions=len(cases),bytes=size)))
    assert not folder.exists()
    folder.parent.mkdir(parents=True,exist_ok=True)
    analysis.rename(folder)
    shutil.rmtree(tmp)
    print('bench views',s,len(all_segments),'contrasts',len(records),'values',check['checked'],round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=sys.argv[1];dest=Path(sys.argv[2])
    validate_tools(p=='dev')
    for batch,s,path in list_seeds(p):
        if len(sys.argv)>3 and str(s)not in sys.argv[3:]:continue
        folder=dest/batch/str(s)
        if folder.exists():
            proof=json.loads((folder/'proof.json').read_bytes());assert proof['raw']==sha(path.read_bytes())
            assert proof['archive']==sha((folder/'prefix.zip').read_bytes())
            continue
        work(s,path,folder)
