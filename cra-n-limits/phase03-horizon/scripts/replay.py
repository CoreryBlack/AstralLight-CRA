"""Fixed-step reproduction, using an independently built copy of unabridged cra-general.
Compares deterministic contents, not elapsed time or instruction-counter readings.
"""
from run import *
PORT=ROOT/'reproduce/arm64/ported'
OLD=ROOT/'reproduce/arm64/legacy-ported'
def rerun(s,path,dest,mode='all'):
    start=time.monotonic()
    box=Path(tempfile.mkdtemp(prefix='reaudit-'+str(s)+'-',dir=ROOT/'tmp'))
    d=box/'material'
    prepare_data(s,d,box)
    z,idx,read=read_track(path)
    with z:
        assert hashes(d)=={k[5:]:v for k,v in idx.items()if k.startswith('data/')}
        records=[];material=box/'checks';material.mkdir()
        work=box/'compute';work.mkdir()
        def check(row):
            b,m,resume=row
            name=jobname(b,m)
            p=work/(name+('-resume'if resume else ''))
            root='jobs/'+name+'/';test='readout/'+name+'/'
            original=json.loads(read(root+'fit.json'))
            t=box/learn_dir(m)
            old=m in C['reference']
            steps=original['steps']if old else original['tail']
            if resume:
                fn=work/('start-'+name+'.bin')
                write(fn,read(root+'r1/life.bin'))
                steps={'tail':steps,'resume':str(fn)}
            cmd=launch(s,m,b,t,p,steps,PORT)
            if old:cmd[0]=OLD/cmd[0].name
            command(*cmd)
            fresh=json.loads((p/'fit.json').read_bytes())
            if old:assert fresh['steps']==fresh['forced']==steps
            else:
                assert fresh['resume']==(2 if resume else 0)
                assert fresh['forced']==fresh['tail']==original['tail']
                for k in ('last_life','initial','history','data','final_state','cursor','schedule','peak_neural','budget','policy','method'):
                    if resume and k=='peak_neural':continue
                    assert fresh[k]==original[k],(name,k)
                off=2 if resume else 0
                assert fresh['checkpoints']==original['checkpoints'][3 if resume else 0:]
                assert len(fresh['rounds'])==4-off
                for a,before in zip(fresh['rounds'],original['rounds'][off:]):
                    assert all(a[k]==before[k] for k in a.keys()-{'clock'})
                if resume:
                    assert json.loads((p/'loss.json').read_bytes())==json.loads(read(root+'loss.json'))[1:]
            retain={}
            def same(k,here):
                sig=sha(here)
                assert idx[k]==[sig,len(here)],(s,name,k,sig,idx[k][0])
                retain[k]=[sig,len(here)]
            from_disk=hashes(p)
            expected={k[len(root):]for k in idx if k.startswith(root)}
            if resume:expected={k for k in expected if not k.startswith(('r0/','r1/')) and k not in ('warm.ckpt','point0.ckpt','point1.ckpt')}
            assert expected.issubset(from_disk),(name,sorted(expected-set(from_disk)))
            for k in sorted(expected):
                if k in ('audit','fit.json') or resume and k=='loss.json':continue
                same(root+k,(p/k).read_bytes())
            count=sum(k.endswith('.ckpt')for k in retain)
            ntrain=len(retain)
            out=box/('predict-'+p.name);out.mkdir()
            runs=0;nsym=0
            for argv in inference(d,b,m,p,out,PORT):
                if not argv[1].is_file():
                    assert resume and argv[1].stem in ['warm','point0','point1'];continue
                command(*argv)
                h=argv[6];w=test+h.name+'/'
                report=json.loads((h/'run.json').read_bytes())
                prior=json.loads(read(w+'run.json'))
                assert all(report[k]==prior[k]for k in ('inputs','output','probe','weights','checkpoint','window','features','cache')),(name,h.name)
                for key in report['output']:
                    data=(h/key).read_bytes();nsym+=len(data);same(w+key,data)
                runs+=1
            sign=sha(dump(retain))
            return dict(seed=s,budget=b,method=m,mode='resume'if resume else 'retrain',train_files=ntrain,
                prediction_files=len(retain)-ntrain,checkpoints=count,prediction_bytes=nsym,reads=runs,signature=sign,
                deployed=retain[root+'final.ckpt'][0],step_count=original['tail'] if not old else dump(original['steps']).decode(),
                time_ns=fresh['cost']['time_ns'],inst=fresh['cost']['inst'],rss=fresh['rss'])
        items=[(b,m,False)for b,m in jobs()if mode=='all'or m==primary(task(m))]
        items.extend((b,primary(t),True)for b in C['budgets'] for t in TASKS)
        with ThreadPoolExecutor(JOBS)as pool:
            for k,r in enumerate(pool.map(check,items),1):
                records.append(r)
                if k%50==0:print('replayed',s,k,'/',len(items),round(time.monotonic()-start,1),flush=True)
    keys=list(records[0])
    csvwrite(material/'verified.csv',keys,[[r[k]for k in keys]for r in records])
    write(material/'manifest.json',dump(dict(archive=sha(path.read_bytes()),panel=sha(lock()),replay=hashes(PORT),legacy=hashes(OLD),timing='cadence fixed by original step counts')))
    assert not dest.exists()
    dest.parent.mkdir(parents=True,exist_ok=True)
    material.rename(dest)
    print('verified',s,len(records),round(time.monotonic()-start,1),flush=True)
    shutil.rmtree(box)
if __name__=='__main__':
    phase=sys.argv[1];base=Path(sys.argv[2]);mode=sys.argv[3];assert mode in ('all','primary')
    validate_tools(phase=='dev')
    for batch,s,path in list_seeds(phase):
        if len(sys.argv)>4 and str(s)not in sys.argv[4:]:continue
        dest=base/batch/str(s)
        if dest.exists():
            assert json.loads((dest/'manifest.json').read_bytes())['archive']==sha(path.read_bytes())
            continue
        rerun(s,path,dest,mode)
