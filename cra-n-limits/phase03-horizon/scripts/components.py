"""After unblinding. Matched checkpoint components without additional optimization.
Do not use these hybrids as selectable models. Outcomes are read after all inference.
"""
from publication import *
from panel import lesson
from score import crosscheck,field_check,World,extra_scores,score_switch,graph_scores
from localview import tests
from itertools import permutations
import shutil
RUST=ROOT/'review/components/cra-frozen-components'
KINDS={'CRA':'','Tf':'Tf','TfPrior':'TfPrior'}
def freeze(path,tmp,read,task0,kind):
    m=KINDS[kind]+primary(task0)
    key='jobs/K-'+m+'/'
    f=json.loads(read(key+'fit.json'))
    assert f['method']==m and f['policy']=='Delayed' and f['budget']=='K'
    d=tmp/m
    for k in ('pool','feedback'):
        write(d/k,read('data/'+lesson(m)+'/'+k))
    write(d/'plan',dump(dict(model=kind,timeline=f['timeline'],data=f['data'][:2])))
    old=(d/'pool').read_bytes()[1]
    for i in range(4):
        a=f'r{i}'
        for arm in (0,1):
            data=read(key+a+f'/later{arm}.state')
            assert sha(data)==f['rounds'][i]['later'][arm]
            write(d/a/f'{arm}.state',data)
            write(d/a/f'{arm}.ckpt',read(key+a+f'/later{arm}.ckpt'))
    for j,p in enumerate(['r3/life.bin','final.state']):
        write(d/'tail'/f'{j}.state',read(key+p))
        write(d/'tail'/f'{j}.ckpt',read(key+['point3.ckpt','final.ckpt'][j]))
    out=path/m
    command(RUST,d,out)
    info=json.loads((out/'index.json').read_bytes())
    assert len(info)==37 and len({r['id']for r in info})==37
    for line in info:
        assert line['hash']==sha((out/(line['id']+'.ckpt')).read_bytes())
        line.update(method=m,kind=kind,task=task0,old_context=old)
        if line['round']<4:
            assert line['support']==f['timeline'][line['round']+1]-32
        else:assert line['support']==1024
    return info
def observe(work,read,records):
    loc=work/'input'
    for k in ('first/challenge','alternate/challenge','extension/q'):write(loc/k,read('data/'+k))
    size=len(read('readout/K-'+primary('math')+'/final/graph'))
    loc2=loc/'math_extra'
    write(loc2,read('data/first/challenge')+(loc/'local').read_bytes())
    queue=[]
    for row in records:
        more=row['round']==4
        m=row['method'];path=work/m
        k=row['id'];net=path/(k+'.ckpt');out=path/k
        condition=row['task']=='math'
        calc=loc2 if condition and more else loc/('first/challenge'if condition else'alternate/challenge')
        extra=loc/'extension/q' if condition else '-'
        command(ENGINE/'assess',net,calc,'-','-','normal',out,extra,'-')
        f=json.loads((out/'run.json').read_bytes())
        assert f['checkpoint']==row['hash'] and f['probe']=='normal'
        assert f['inputs']==[sha(q.read_bytes()if q!='-'else b'')for q in [calc,'-','-',extra,'-']]
        y={name:(out/name).read_bytes()for name in f['output']}
        assert f['output']=={key:sha(v)for key,v in y.items()}
        probe=None
        if more and condition:
            probe=y['graph'][size:];y['graph']=y['graph'][:size]
            assert len(probe)==2000
        if more and row['expected']is not None:
            mark=['point3','final'][row['expected']]
            for key,blob in y.items():
                if key=='far' and mark=='point3':continue
                assert blob==read('readout/K-'+m+'/'+mark+'/'+key)
        row['inst']=f['load']['inst']+sum(q['inst']for q in f['cost'])
        queue.append((row,y,probe))
    return queue

def localview(q,codec,raw):
    p=0;glyph=codec['glyph'];hits=[]
    for r in q:
        a,b=int(r['left']),int(r['right']);n=len(r['left'])
        target=str(a+b if r['op']=='+'else a-b).zfill(n)
        y=raw[p:p+2*n:2];p+=2*n
        answer=''.join(str(glyph.index(u))for u in y[::-1])
        hits.append(answer==target)
    assert p==len(raw)and len(hits)==400
    return sum(hits)/len(hits),hits

def score(h,s,read,work,views,prior):
    raw=lambda k:read('data/'+k)
    v,ix=field_check(s,raw)
    worlds={k:World(s,k,raw)for k in ['first','machine']}
    alphabet=json.loads(raw('first/private.json'))
    tests0,payload=tests(alphabet);assert payload==(work/'input/local').read_bytes()
    src=ROOT/'review/paired'/h/str(s)
    compare={(r['method'],int(r['round']),int(r['arm'])):r for r in load(src/'branches.csv')if int(r['updates'])==376}
    batch=[];scores={};pending=[];checks=[];position=[]
    for meta,y,probe in views:
        t,m,ix0=meta['task'],meta['method'],meta['id']
        if t=='math':
            value=graph_scores(v,y['graph'])
            value.update(extra_scores(raw('extension/q'),raw('extension/target'),y['far'],None,None,None))
        else:value=score_switch(s,raw,y['graph'],views=worlds)
        if meta['round']<4 and meta['expected']is not None:
            orig=compare[m,meta['round'],meta['expected']]
            assert orig['checkpoint']==meta['hash']
            assert all(float(orig[k])==q for k,q in value.items())
            checks.append((m,ix0))
        if probe is not None:
            value['probe'],flags=localview(tests0,alphabet,probe)
            if meta['expected']is not None:
                name=('point3','final')[meta['expected']]
                if name=='final' or meta['kind']=='CRA':
                    assert prior('K-'+m+'/'+name+'/graph')[-2000:]==probe
            position.append((meta,flags))
        pending.append(('K',m,t,ix0,y,{},False))
        scores['K',m,ix0]=value
        r=dict(seed=s,**meta);r['route']=''.join(str(int(i))for i in r.pop('interaction'))
        r['neural']=sum(r['neural'][:2])
        r.update(value);batch.append(r)
    assert len(checks)==72 and len(batch)==333 and len(position)==15
    for kind in KINDS:
        for t in TASKS:
            m=KINDS[kind]+primary(t)
            y={k:read(f'readout/K-{m}/plain/{k}')for k in (['graph','far']if t=='math'else['graph'])}
            if t=='math':
                q=graph_scores(v,y['graph'])
                q.update(extra_scores(raw('extension/q'),raw('extension/target'),y['far'],None,None,None))
            else:q=score_switch(s,raw,y['graph'],views=worlds)
            scores['K',m,'plain']=q;pending.append(('K',m,t,'plain',y,{},False))
            batch.append(dict(seed=s,task=t,method=m,round=4,kind=kind,id='plain',route='00',**q))
    proof=crosscheck(s,raw,pending,scores)
    table(work/'views.csv',batch)
    rows=[]
    for k in KINDS:
        a={z['mask']:flags for z,flags in position if z['kind']==k}
        assert set(a)=={0,1,2,3,7}
        for j,r in enumerate(tests0):
            rows.append(dict(seed=s,kind=k,**r,before=int(a[0][j]),encoder_after=int(a[1][j]),graph_after=int(a[2][j]),after=int(a[3][j]),center=int(a[7][j])))
    table(work/'questions.csv',rows)
    return proof
def trial(h,s,path,target):
    if target.exists():
        z,idx,get=read_track(target)
        with z:
            for k in idx:get(k)
            assert json.loads(get('verified.json'))['origin']==sha(path.read_bytes())
        return
    start=time.monotonic()
    box=Path(tempfile.mkdtemp(prefix='component-',dir=ROOT/'tmp'))
    work=box/'sealed';work.mkdir()
    z,idx,get=read_track(path)
    probe=ROOT/'review/local'/h/f'{s}.zip'
    lz,_,local=read_track(probe)
    with z,lz:
        records=[]
        for t in TASKS:
            for kind in KINDS:records+=freeze(work,box,get,t,kind)
        front=hashes(work)
        write(work/'registered.json',dump(front))
        write(work/'input/local',local('probes'))
        views=observe(work,get,records)
        current=hashes(work)
        assert all(current[k]==v for k,v in front.items())
        out=score(h,s,get,work,views,local)
        write(work/'verified.json',dump(dict(seed=s,origin=sha(path.read_bytes()),local=sha(probe.read_bytes()),
          reader=sha(RUST.read_bytes()),engine=sha((ENGINE/'assess').read_bytes()),deployment=len(records),checking=out)))
    target.parent.mkdir(exist_ok=True,parents=True)
    stage=target.with_suffix('.part')
    size=bundle(work,stage)
    os.link(stage,target);stage.unlink()
    print('verified',h,s,out['checked'],len(records),size,sha(target.read_bytes()),round(time.monotonic()-start,2),flush=True)
    shutil.rmtree(box)
def columns(t):return ['L','H3','X']if t=='math'else['old_L','new_Mixed','new_H3']
def split(values,n):
    out=[[]for i in range(n)]
    for path in permutations(range(n)):
        j=0
        for i in path:
            k=j+(1<<i)
            out[i].append(values[k]-values[j]);j=k
    amounts=[mean(v)for v in out]
    assert abs(sum(amounts)-(values[2**n-1]-values[0]))<1.e-11
    return amounts

def single(rows):
    totals=[];cuts=[];paired=[]
    for (s,t,kind,j),g in blocks(rows,['seed','task','kind','round']).items():
        tail=j=='4'
        lookup={int(r['mask']):r for r in g if r['id']!='plain'}
        ref=lookup[0]
        assert set(lookup)==({0,1,2,3,7}if tail else set(range(8)))
        target=None
        if not tail:
            old,a=lookup[0]['route'],lookup[7]['route']
            (col,)=tuple(i for i in range(2)if old[i]!=a[i])
            target=col==int(ref['old_context'])
            assert all(lookup[k]['route']==(old if k<4 else a)for k in range(8))
        for metric in columns(t)+(['probe']if tail and t=='math'else[]):
            z={i:float(r[metric])for i,r in lookup.items()}
            rec=dict(seed=s,task=t,kind=kind,metric=metric)
            if tail:
                e,g1=split(z,2)
                totals.append(dict(**rec,start=z[0],end=z[3],encoder=z[1],graph=z[2],delta=z[3]-z[0],
                     share_E=e,share_G=g1,interaction=z[3]+z[0]-z[1]-z[2]))
                if metric!='probe':
                    plain=next(float(r[metric])for r in g if r['id']=='plain')
                    cuts.append(dict(**rec,route=lookup[3]['route'],full=z[3],cut=plain,recalibrated=z[7],
                      recovered=z[7]-plain,remaining=z[3]-z[7]))
                    if lookup[3]['route']=='00':assert z[3]==plain==z[7]
                continue
            e,g1,i=split(z,3)
            on=2*int(a[col])-1
            synced=[(z[k+4]-z[k])*on for k in range(4)]
            group='math'if t=='math'else 'old'if target else'new'
            entry=dict(**rec,round=int(j)+1,course=group,context=col,edit_on=int(a[col]),
                       original=z[0],edited=z[7],delta=z[7]-z[0],share_E=e,share_G=g1,share_I=i,
                       abs_E=abs(e),abs_G=abs(g1),abs_I=abs(i),route_on=mean(synced),
                       route_old_weights=synced[0],route_edited_weights=synced[3])
            if t!='math' and (target and metric!='old_L'or not target and metric=='old_L'):
                assert max(map(abs,synced))<1.e-12
            paired.append(entry)
    return totals,cuts,paired
def summarize(phase,where,dst):
    for h in groups(phase):
        entries=[];steps=[];pairs=[]
        for _,s,path in list_seeds(h):
            z,idx,get=read_track(where/h/f'{s}.zip')
            with z:
                for k in idx:get(k)
                meta=json.loads(get('verified.json'))
                assert meta['origin']==sha(path.read_bytes()) and meta['reader']==sha(RUST.read_bytes())
                assert meta['local']==sha((ROOT/'review/local'/h/f'{s}.zip').read_bytes())
                for k,v in json.loads(get('registered.json')).items():assert idx[k]==v
                entries.extend(csv.DictReader(io.StringIO(get('views.csv').decode())))
                pairs.extend(csv.DictReader(io.StringIO(get('questions.csv').decode())))
                steps.append(dict(batch=h,seed=s,bytes=(where/h/f'{s}.zip').stat().st_size,sha256=sha((where/h/f'{s}.zip').read_bytes()),
                      reader=meta['reader'],checks=meta['checking']['checked'],probes=meta['deployment']))
        assert len(entries)==342*len(SEEDS[h]) and len(pairs)==1200*len(SEEDS[h])
        suffix,cuts,paired=single(entries)
        results={'suffix':suffix,'plain':cuts,'siblings':paired}
        for key,data in dict(**results,components=entries,local=pairs,proof=steps).items():
            table(dst/h/(key+'.csv'),data)
        summary=[]
        for name,sub in results.items():
            keys=['kind','task','metric']+(['course']if name=='siblings'else[])
            for grp,g in blocks(sub,keys).items():
                assert len({x['seed']for x in g})==len(SEEDS[h])
                n=len(g)//len(SEEDS[h])
                assert all(v==n for v in Counter(r['seed']for r in g).values())
                row=dict(batch=h,section=name,**dict(zip(keys,grp)),people=len(SEEDS[h]),per_person=n)
                for k in g[0]:
                    if k not in ('seed','round','route','context') and k not in keys:
                        row[k]=mean(x[k]for x in g)
                summary.append(row)
        table(dst/h/'summary.csv',summary)
        print(h,len(steps),'unique seeds',len(cuts),'off tests',len(paired),'decompositions',len(suffix),'tail contrasts')
if __name__=='__main__':
    mode,phase,out=sys.argv[1:4];verify_sources()
    if mode=='run':
        for h,s,archive in list_seeds(phase):
            if len(sys.argv)>4 and str(s) not in sys.argv[4:]:continue
            trial(h,s,archive,Path(out)/h/f'{s}.zip')
    elif mode=='summary':summarize(phase,Path(out),Path(sys.argv[4]))
    else:raise ValueError(mode)
