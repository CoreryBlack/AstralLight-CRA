"""After unblinding: a step-by-step read-only analysis of the archived suffix.
First finish all three reconstructions. Then execute all predictions. Only then score.
"""
from publication import *
from panel import lesson,inputs
from score import crosscheck,field_check,World,composition_scores,extra_scores,memory_scores,score_switch,graph_scores
from localview import tests
from statistics import mean
import shutil
DRIVER=ROOT/'review/tail/recall_tail'
OBSERVER=ROOT/'review/tail/observe_tail'

def reconstruct(t,base,raw,job):
    p='jobs/K-'+primary(t)+'/'
    f=json.loads(raw(p+'fit.json'))
    assert f['method']==primary(t) and f['policy']=='Delayed'and f['decay'] and f['rule']=='Mean'
    assert not f['tape'] and f['flip'] is None and f['budget']=='K' and f['forced'] is None
    plan={k:f[k]for k in ['data','tail','method','seed']}
    prefix=base/t
    for k in ['pool','feedback','x','y']:
        write(prefix/k,raw('data/'+(lesson(primary(t))if k in ('pool','feedback')else 'course')+'/'+k))
    write(prefix/'input',raw(p+'r3/life.bin'))
    write(prefix/'plan',dump(plan))
    assert sha((prefix/'input').read_bytes())==f['rounds'][-1]['life']
    command(DRIVER,prefix,prefix/'input',prefix/'plan',job)
    out=json.loads((job/'identities.json').read_bytes())
    assert out['seed']==f['seed']and out['steps']==f['tail']
    for s,name0,name1 in [('life','last_life','final.life'),('history','history','history.json'),('state','final_state','final.state')]:
        assert out[s]==f[name0]==sha(raw(p+name1))
    first,last=out['frames'][0],out['frames'][-1]
    assert first['cursor']==f['rounds'][-1]['cursor']and last['cursor']==f['cursor']
    for a,m in [(first,'point3.ckpt'),(last,'final.ckpt')]:
        assert a['hash']==sha(raw(p+m)) and raw(p+m)==(job/f"p{a['frame']}.ckpt").read_bytes()
    assert len(set(tuple(a['route'])for a in out['frames']))==1
    assert json.loads((job/'loss.json').read_bytes())==json.loads(raw(p+'loss.json'))[-1]
    assert sha(raw(p+'loss.json'))==f['loss']
    for q in out['frames']:
        assert q['hash']==sha((job/f"p{q['frame']}.ckpt").read_bytes())
    (job/'dense.tmp').rename(base/f'{t}.bin')
    return out

def inference(t,base,raw,work,job,info):
    loc=work/'prompts'
    results=[]
    for q in info['frames']:
        i=q['frame']
        ck=job/f'p{i}.ckpt'
        dest=job/f'test{i}'
        a,b,c,u,v=inputs(primary(t),loc,'final')
        command(ENGINE/'assess',ck,a,b,c,'normal',dest,u,v)
        f=json.loads((dest/'run.json').read_bytes())
        assert f['checkpoint']==q['hash'] and f['probe']=='normal'
        assert f['inputs']==[sha(x.read_bytes()if x!='-'else b'')for x in (a,b,c,u,v)]
        y={k:(dest/k).read_bytes()for k in f['output']}
        assert f['output']=={k:sha(v)for k,v in y.items()}
        if i in (0,8):
            old='readout/K-'+primary(t)+('/point3/'if i==0 else '/final/')
            expected=json.loads(raw(old+'run.json'))['output']
            for k in expected:assert raw(old+k)==y[k]
        results.append((t,q,y,f['load']['inst']+sum(c['inst']for c in f['cost'])))
    if t=='math':
        command(OBSERVER,base/'math.bin',loc/'local',info['steps'],job/'dense')
    return results

def score(s,work,raw,panel):
    v,ix=field_check(s,raw)
    worlds={k:World(s,k,raw)for k in ['first','machine']}
    pending=[];scores={};rows=[]
    for t,q,y,cost in panel:
        m=primary(t)
        value=memory_scores(y['events'],raw('bound/answer'))
        if t=='math':
            value.update(graph_scores(v,y['graph']))
            value.update(composition_scores(v,ix,y['compound'],y['graph']))
            value.update(extra_scores(raw('extension/q'),raw('extension/target'),y['far'],raw('extension/x'),y['distant'],raw('extension/y')))
        else:value.update(score_switch(s,raw,y['graph'],views=worlds))
        pending.append(('K',m,t,str(q['frame']),y,{},False))
        scores['K',m,str(q['frame'])]=value
        j=q['tick']
        loss=json.loads((work/t/'loss.json').read_bytes())['losses']
        block=loss[max(0,j-32):j] if j else loss[:32]
        assert len(block)==32
        rows.append(dict(seed=s,task=t,method=m,frame=q['frame'],tick=j,steps=len(loss),math=q['cursor']['math'],
           events=q['cursor']['events'],checkpoint=q['hash'],inst=cost,loss_math=mean(r[0]for r in block),
           loss_memory=mean(r[1]for r in block),**value))
    table(work/'trace.csv',rows)
    return crosscheck(s,raw,pending,scores)

def dense(s,work,prior,points,codec,items):
    path=work/'math/dense'
    audit=json.loads((path/'audit.json').read_bytes())
    assert audit['probes']==sha((work/'prompts/local').read_bytes())
    symbol=codec['glyph']
    n=points['steps']
    fractions={x['tick']:x for x in points['frames']}
    assert len(audit['table'])==n+1
    x=(path/'stream.bin').read_bytes();assert len(x)==(n+1)*2000
    port=iter((path/'ports.jsonl').read_bytes().splitlines())
    seqs=defaultdict(list)
    for it in items:
        k=int(it['left']);b=int(it['right'])
        answer=str(k+b if it['op']=='+'else k-b).zfill(len(it['left']))
        assert len(answer)==len(it['left'])
        seqs['key'].append(bytes(symbol[int(i)]for i in answer[::-1]))
    for key in seqs['key']:seqs['end'].append(len(key)*2+(seqs['end'][-1] if seqs['end']else 0))
    assert seqs['end'][-1]==2000
    target=[k for k in (36,63)]
    assert all(items[k]['op']=='+' and items[k]['pre']==0 for k in target)
    losses=json.loads((work/'math/loss.json').read_bytes())['losses']
    trail=[];states=[];turns=[0]*400;ever=[0]*400;flags=[None]*400;ok_before=None
    marked=[0]*400;dropped=[0]*400;recovered=[0]*400;last_flip=[-1]*400;first_lost=[-1]*400
    for tick,(weights,out) in enumerate(audit['table']):
        raw=x[2000*tick:2000*(tick+1)]
        assert sha(raw)==out
        if tick in fractions:assert weights==fractions[tick]['hash']
        if tick==0 or tick==n:
            old=prior('K-'+primary('math')+('/point3/'if not tick else '/final/')+'graph')
            assert old[-2000:]==raw
        start=0;correct=0;bad=0;fixed=0;changed=0
        for j,end in enumerate(seqs['end']):
            v=raw[start:end:2];valid=int(v==seqs['key'][j])
            if tick:
                if valid!=flags[j]:
                    turns[j]+=1;changed+=1;last_flip[j]=tick
                    if valid:fixed+=1;recovered[j]+=1
                    else:
                        bad+=1;dropped[j]+=1
                        if first_lost[j]<0:first_lost[j]=tick
            flags[j]=valid;correct+=valid;ever[j]+=valid
            if j in target:
                p=json.loads(next(port))
                assert p['tick']==tick and p['id']==j and bytes(p['response'])==raw[start:start+2]
                pred=raw[start];ref=seqs['key'][j][0];scores=p['scores'][0]
                alternatives=[a for k,a in enumerate(scores) if k!=ref and a is not None]
                assert max(a for a in scores if a is not None)==scores[pred]
                trail.append(dict(seed=s,index=j,tick=tick,steps=n,shown=''.join(str(symbol.index(c))for c in v[::-1]),
                 right=valid,issued=raw[start+1],true_advantage=scores[ref]-max(alternatives),
                 state0=p['scores'][1][0],state1=p['scores'][1][1]))
            start=end
        if not tick:marked=flags.copy()
        else:assert correct-ok_before==fixed-bad
        ok_before=correct
        states.append(dict(seed=s,tick=tick,total=n,correct=correct,drop=bad,fix=fixed,turns=changed,
          loss_math=losses[tick-1][0] if tick else None,loss_memory=losses[tick-1][1] if tick else None))
    assert next(port,None)is None
    roster=[dict(seed=s,**r,steps=n,initial=marked[i],final=flags[i],steps_right=ever[i],
            drop=dropped[i],fix=recovered[i],first_lost=first_lost[i],last_flip=last_flip[i],
            turns=turns[i])for i,r in enumerate(items)]
    assert all(r['final']-r['initial']==r['fix']-r['drop']for r in roster)
    for name,rows in [('examples',trail),('observations',states),('stability',roster)]:
        table(work/(name+'.csv'),rows)

def experiment(h,s,archive,where):
    start=time.monotonic()
    where.parent.mkdir(parents=True,exist_ok=True)
    if where.exists():
        z,idx,get=read_track(where)
        with z:
            for k in idx:get(k)
            assert json.loads(get('proof.json'))['raw']==sha(archive.read_bytes())
        return
    tmp=Path(tempfile.mkdtemp(dir=ROOT/'tmp',prefix='timeline-'))
    box=tmp/'out';box.mkdir()
    z,idx,get=read_track(archive)
    ss=ROOT/'review/local'/h/f'{s}.zip'
    local,_,look=read_track(ss)
    with z,local:
        original=lambda f:get('data/'+f)
        jobs={t:reconstruct(t,tmp,get,box/t)for t in TASKS}
        sealed=hashes(box)
        write(box/'pre.json',dump(sealed))
        for f in ['first/challenge','alternate/challenge','bound/challenge','bound/compose','extension/q','extension/x']:
            write(box/'prompts'/f,original(f))
        write(box/'prompts/local',look('probes'))
        results=[]
        for t,info in jobs.items():
            results+=inference(t,tmp,get,box,box/t,info)
        after=hashes(box)
        assert all(after[k]==v for k,v in sealed.items())
        proof=score(s,box,original,results)
        items,cmd=tests(json.loads(original('first/private.json')))
        assert cmd==look('probes')
        dense(s,box,look,jobs['math'],json.loads(look('codec.json')),items)
        size0=sum(u['steps']for u in jobs.values())
        write(box/'proof.json',dump(dict(batch=h,seed=s,raw=sha(archive.read_bytes()),local=sha(ss.read_bytes()),
          driver=sha(DRIVER.read_bytes()),observer=sha(OBSERVER.read_bytes()),assessment=sha((ENGINE/'assess').read_bytes()),
          second=proof,captured=sealed,steps=size0,dense=jobs['math']['steps']+1,clocks=len(results))))
    stage=where.with_suffix('.part')
    size=bundle(box,stage)
    os.link(stage,where);stage.unlink()
    print('checked',h,s,proof['checked'],size0,'ticks',size,sha(where.read_bytes()),round(time.monotonic()-start,2),flush=True)
    shutil.rmtree(tmp)

def review(phase,where,dest):
    for h in groups(phase):
        tables=defaultdict(list);cases=[]
        for _,s,path in list_seeds(h):
            f=where/h/(str(s)+'.zip')
            z,idx,get=read_track(f)
            with z:
                for p in idx:get(p)
                meta=json.loads(get('proof.json'))
                assert meta['raw']==sha(path.read_bytes()) and meta['clocks']==27
                assert meta['local']==sha((ROOT/'review/local'/h/(str(s)+'.zip')).read_bytes())
                for k,v in meta['captured'].items():assert idx[k]==v
                assert meta['driver']==sha(DRIVER.read_bytes()) and meta['observer']==sha(OBSERVER.read_bytes())
                for key in ['trace','stability','examples','observations']:
                    tables[key].extend(csv.DictReader(io.StringIO(get(key+'.csv').decode())))
                cases.append(dict(seed=s,batch=h,sha256=sha(f.read_bytes()),total=meta['steps'],ticks=meta['dense'],
                 checked=meta['second']['checked'],groups=meta['clocks'],bytes=f.stat().st_size))
        for k,rows in tables.items():table(dest/h/(k+'.csv'),rows)
        table(dest/h/'proof.csv',cases)
        print('summary',h,len(cases),sum(x['total']for x in cases),sum(x['ticks']for x in cases),sum(x['checked']for x in cases),flush=True)

if __name__=='__main__':
    mode,phase=sys.argv[1:3];dest=Path(sys.argv[3]);verify_sources()
    command('shasum','-a','256','--quiet','-c','review/localview.sha256')
    if mode=='run':
        for h,s,archive in list_seeds(phase):
            if len(sys.argv)>4 and str(s)not in sys.argv[4:]:continue
            experiment(h,s,archive,dest/h/(str(s)+'.zip'))
    elif mode=='summary':review(phase,dest,Path(sys.argv[4]))
    else:raise ValueError(mode)
