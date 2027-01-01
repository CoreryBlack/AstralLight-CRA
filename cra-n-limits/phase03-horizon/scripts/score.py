"""Standalone read-only rescoring. Consume the sealed symbol bytes, optimizer history,
and inference metadata. Models are never loaded or invoked by this command.
"""
from run import validate_tools,check_costs
from legacy import verify_evolve,resource,check_life,verify_trace,inspect_search,load,table
from credit import *
from switch import subset,score_switch,initial_cue
from postpone import postpone,a_hash
from tracecheck import align,read_training
from collections import Counter,defaultdict
from functools import lru_cache

OUTPUT=['graph','events','compound','far','distant']

def crosscheck(s,raw,pending,results):
    # A separate Rust program derives all labels from the prompts with the
    # private alphabet. It never reads generated target bytes or oracle tapes.
    a=json.loads(raw('first/private.json'));other=json.loads(raw('machine/private.json'))
    packet=bytearray()
    for p in [a['left'],a['right'],a['cue'],a['glyph'],other['u'],other['v'],list(chain.from_iterable(a['held'])),[initial_cue(s)]]:
        packet.extend(p)
    for k in ('first/challenge','bound/challenge','bound/compose','extension/q','extension/x','alternate/challenge'):
        packet.extend(blob(raw(k)))
    expected=[]
    for b,m,t,k,y,tag,query in pending:
        if k=='seen':continue
        packet.append(int(t!='math'))
        for key in OUTPUT:packet.extend(blob(y.get(key,b'')))
        expected.append((b,m,k))
    result=sp.run([ENGINE/'exact'],input=packet,capture_output=True)
    assert result.returncode==0,result.stderr[-650:]
    lines=result.stdout.decode().splitlines()
    assert len(lines)==len(expected)
    count=0
    for label,row in zip(expected,lines):
        assert row
        matched={}
        for entry in row.split():
            key,n,d=entry.split(',')
            assert key not in matched
            matched[key]=int(n)/int(d);count+=1
            assert results[label][key]==matched[key],(label,key,matched[key],results[label][key])
        desired={'L','X','H3','R','XR','CL','CH','Near','Mixed','old_L','old_H3','old_Mixed','new_H3','new_Mixed'}
        assert desired&results[label].keys()==set(matched),(label,matched,results[label])
    return dict(seed=s,groups=len(lines),checked=count,packet=sha(packet),derived=sha(result.stdout))
def integrity(z,idx,read,s):
    verify_packet(z,idx,read)
    meta=json.loads(read('seed.json'))
    assert meta['seed']==s and meta['init']==initialization(s,'first') and meta['panel']==sha(lock())
    assert sorted(map(tuple,meta['jobs']))==sorted(jobs())
    for root,record in [('jobs','training'),('readout','predictions')]:
        part={k[len(root)+1:]:v for k,v in idx.items()if k.startswith(root+'/')}
        assert sha(dump(part)).encode()==read(record+'.sha256')
        assert {k.split('/')[0]for k in part}=={jobname(*job)for job in jobs()}
    d={k[5:]:read(k) for k in idx if k.startswith('data/')}
    base={k:v for k,v in d.items() if not k.startswith(('later/','alternate/'))}
    assert a_hash(base)==json.loads((ROOT/'cfg/tasks.json').read_bytes())[str(s)]
    v,ix=field_check(s,d.__getitem__)
    sw=subset(s,d.__getitem__);later=postpone(sw)
    for root,book,w in [('alternate','switch',sw),('later','later',later)]:
        assert a_hash(w)==json.loads((ROOT/'cfg'/(book+'.json')).read_bytes())[str(s)]
        assert w=={k[len(root)+1:]:u for k,u in d.items()if k.startswith(root+'/')}
    for label,source in [('teach','course'),('transfer','alternate'),('late','later')]:
        exp={'first/'+k:d[source+'/'+k]for k in ('pool','feedback')}
        exp.update({'course/'+k:d['course/'+k]for k in ('x','y')})
        assert a_hash(exp)==json.loads(read('exposure.json'))[label]
    return d.__getitem__,ix

def usage(f,rec):
    paid=f['cost'];a=f['checkpoints'][-1];u=f['cursor'];bw=f['bytes'];n,g,c=a['sizes'];nodes,edges=a['nodes_edges']
    steps=u['events']+u['math']-u['joint'];shadow=f['extra_updates']
    assert n+g<=f['peak_neural'] and 0<f['tail']
    return dict(instructions=paid['inst'],cycles=paid['cycles'],seconds=paid['time_ns']/1e9,energy_counter=paid['billed'],
        pre_tail=f['pre_tail'],tail=f['tail'],decision_window=sum(t['clock'][3]-t['clock'][0]for t in f['rounds']),
        search_steps=shadow,math_steps=u['math'],recall_steps=u['events'],joint_steps=u['joint'],updates=steps+shadow,active_updates=steps,
        neural=n+g,peak_neural=f['peak_neural'],base=n,graph=g,centers=c,nodes=nodes,edges=edges,active_routes=sum(a['interaction']),
        archive_bytes=bw['history'],live_snap=bw['max_optimizer'],pending_bytes=bw['max_pending'],signals_bytes=bw['max_examples'],
        deploy_bytes=a['bytes'],active_bytes=f['peak_train_state'],rss=f['rss'],choices=len(rec),swaps=sum(q['changes']for q in rec),
        math_labels=1024,stream_labels=512,unique_shapes=len(set(dump([v['graph'],v['interaction']])for v in f['checkpoints'])),
        unique_visits=len(set(dump([v['graph'],v['interaction']])for step in f['rounds'] for v in step['checkpoints'])))
def compare_flips(recs,meta,read,answers):
    comparisons=[]
    for t in TASKS:
        m=primary(t);normal=meta['K',m]
        current=recs['K',m]
        p=answers['K',m,'final']
        for i in range(4):
            op=m.replace('Scope','ScopeFlip'+str(i));other=meta['K',op]
            # Training prefixes and evidence for both descendants must coincide
            # down to the last projected B label, even though the runs diverge later.
            assert normal['initial']==other['initial'] and normal['checkpoints'][:i+1]==other['checkpoints'][:i+1]
            for j in range(i+1):
                a=normal['rounds'][j];z=other['rounds'][j]
                for key in a.keys()-({'clock','commit','chosen','receipt','life','after'} if j==i else {'clock','life'}):
                    assert a[key]==z[key],(m,i,j,key)
            def packet(name,k):return json.loads(read('jobs/K-'+name+f'/r{i}/'+k+'.json'))
            ac=packet(m,'commit');bc=packet(op,'commit');bc['decision']['change']=not bc['decision']['change']
            assert ac==bc
            ab=packet(m,'feedback');bb=packet(op,'feedback')
            assert ab['chosen']!=bb['chosen']
            bb['chosen']=1-bb['chosen'];assert ab==bb
            r=current[i];pick=r['changes']
            q=answers['K',op,'final']
            row=dict(task=t,method=m,position=i,actual=pick,fast=r['fast'],post=r['post'],b=r['B'],effect=r['B_sum'],
                B_gain=(2*pick-1)*r['B_sum']/4,tail_actual=normal['tail'],tail_inverted=other['tail'])
            for k in ['L','H3','X','R','CL','old_L','old_H3','new_Mixed','new_H3']:
                if k in p:
                    row[k]=p[k]-q[k];row['inverted_'+k]=q[k];row['actual_'+k]=p[k]
            comparisons.append(row)
    return comparisons

def one(s,path):
    z,idx,read=read_track(path)
    with z:
        raw,ix=integrity(z,idx,read,s)
        worlds={t:align(s,raw,False if t=='math'else t)for t in TASKS}
        v=worlds['math']
        @lru_cache(None)
        def support(t,n):return facts(worlds[t],n)
        @lru_cache(None)
        def mapping(t,n):
            a=support(t,n)
            return canonical(worlds[t],a,a['history'])
        @lru_cache(None)
        def training(t,u):return read_training(s,raw,u,known=(worlds[t],mapping(t,1024)))
        reports=defaultdict(list);meta={};rec={};scores={};errs=defaultdict(list);state_maps={};prev={};cache={}
        for b,m in jobs():
            key=b,m;name=jobname(b,m);t=task(m)
            get=lambda k:read('jobs/'+name+'/'+k)
            f=json.loads(get('fit.json'))
            meta[key]=f
            tags=dict(seed=s,budget=b,task=t,method=m)
            assert f['seed']==initialization(s,'first')
            files=[lesson(m)+'/pool',lesson(m)+'/feedback','course/x','course/y']
            expect=[sha((b'' if m=='Locked-Recall' and i<2 or m=='Locked-Graph'and i>=2 else raw(k)))for i,k in enumerate(files)]
            assert f['data']==expect,(m,f['data'],expect)
            check_costs(f,b,m)
            rec[key]=[]
            if family(m)=='legacy':
                if m.endswith('007'):
                    curve=verify_evolve(f,get,b,m[:-3])
                    rec[key]=check_life(s,b,m[:-3],f,get,raw('course/feedback'))
                    reports['legacy7'].extend(dict(tags,**r)for r in rec[key])
                else:
                    arm,plan=m.split('-')
                    curve=verify_trace(f,get,(b,arm,'Prior',plan,'course'),s)
                    if plan!='Recall':
                        if arm not in cache:
                            summary,a=inspect_search(v,get,arm,f,{n:support('math',n)for n in [512,1024]},raw('course/feedback'))
                            cache[arm]=(f['search'],sha(get('ledger')),sha(get('trace.json')),summary,a)
                        sig,h,h2,summary,alias=cache[arm]
                        assert f['search']==sig and sha(get('ledger'))==h and sha(get('trace.json'))==h2
                        assert summary['trials'][summary['chosen']]['spec']==f['shape']
                        reports['legacy6'].append(dict(tags,trial_count=len(summary['trials']),chosen=summary['chosen'],steps=summary['gradient_steps'],
                            peak=max(x['neural']for x in summary['trials']),shape=dump(f['shape']).decode()))
                        state_maps[key]=alias
                cost=resource(s,b,m,f,rec[key])
                cost['peak_neural']=max([cost['neural']]+[sum(r['snap']['sizes'][:2])for r in f.get('rounds',[])])
                if m not in ('Locked-Recall',)and not m.endswith('007'):
                    cost['peak_neural']=max(cost['peak_neural'],reports['legacy6'][-1]['peak'])
                reports['curves'].extend(dict(tags,round=q[0],step=q[1],paid=q[2],**{'loss'+str(i):x for i,x in enumerate(q[3:])}) for q in curve)
            else:
                records,learning=check_branch(s,b,m,f,get,raw)
                rec[key]=records
                reports['curves'].extend(dict(tags,**r)for r in learning)
                reports['choices'].extend(dict(tags,**r)for r in records)
                cost=usage(f,records)
                base=('prior'if m.startswith('TfPrior')else'direct'if m.endswith('Direct')else'transformer'if m.startswith('Tf')else'CRA')
                tag=(base,dump(f['checkpoints'][0]['graph']),tuple(f['checkpoints'][0]['interaction']))
                assert prev.setdefault(tag,f['initial'])==f['initial']
                for seq,ck in enumerate(f['checkpoints']):
                    reports['structures'].append(dict(tags,point=seq,hash=ck['hash'],graph=dump(ck['graph']).decode(),
                      left=int(ck['interaction'][0]),right=int(ck['interaction'][1]),nodes=ck['nodes_edges'][0],edges=ck['nodes_edges'][1]))
            reports['resources'].append({**tags,**cost})
        # Joint hardware and fixed-step arms start each paired prefix identically.
        for m in names('F','math'):
            if m not in C['reference']:assert meta['K',m]['initial']==meta['F',m]['initial']
        for t in TASKS:
            for m in names('F',t):
                if m in C['reference']:continue
                a,bf=meta['K',m],meta['F',m]
                assert a['initial']==bf['initial']and a['checkpoints'][:-1]==bf['checkpoints'][:-1]
                for x,y in zip(a['rounds'],bf['rounds']):
                    assert all(x[k]==y[k]for k in x.keys()-{'clock'})
            for b in C['budgets']:
                target=meta[b,primary(t)]
                for pol in ('Quick','Post','Hold','Coin','Hindsight','First','DelayFrozen','DelayNegated','DelayShuffled'):
                    control=meta[b,primary(t).replace('Delayed',pol)]
                    assert target['initial']==control['initial'] and target['checkpoints'][0]==control['checkpoints'][0]
                    for j,k in zip(target['rounds'],control['rounds']):
                        assert all(j[a]==k[a]for a in ('base','quick','post','later','sealed_a','sealed_b','pre'))
                        if j['chosen']!=k['chosen']:break
            assert meta['K',primary(t)]['checkpoints'][0]==meta['K',label(t,'LongContrast@Free')]['checkpoints'][0]
        for arm in ('Home','Away'):
            assert len({meta['K','LongContrast'+arm+k]['initial'] for k in ('Delayed','Hold','Quick','Post')})==1

        pending=[];requests=[]
        for b,m in jobs():
            t=task(m);name=jobname(b,m);f=meta[b,m]
            for k,ck,probe in probes(b,m):
                path0='readout/'+name+'/'+k+'/'
                r=json.loads(read(path0+'run.json'))
                assert r['checkpoint']==sha(read('jobs/'+name+'/'+ck)) and r['probe']==probe
                assert r['window']==(5 if probe=='short'else 64)
                names0=inputs(m,Path(),k)
                assert [sha(b'' if q=='-'else raw(str(q)))for q in names0]==r['inputs']
                y={h:read(path0+h)for h,q in zip(OUTPUT,names0)if q!='-'}
                assert {h:sha(x)for h,x in y.items()}==r['output']
                u=r['load']['inst']+sum(q['inst']for q in r['cost'])
                assert u<=C['inference'] and r['rss']<=C['peak_rss']
                tag=dict(seed=s,budget=b,method=m,task=t,mode=k)
                reports['inference'].append(dict(tag,checkpoint=r['checkpoint'],weights=r['weights'],rss=r['rss'],cache=max(r['cache']),features=r['features'],
                  inst=u,init=r['load']['inst'],**{v:q['inst']for v,q in zip(OUTPUT,r['cost'])},
                  seconds=(r['load']['time_ns']+sum(q['time_ns']for q in r['cost']))/1e9))
                n=1024
                if k=='mid'and m.endswith('007'):n=784
                if k=='warm':n=f['timeline'][0]
                if k.startswith('point'):
                    j=int(k[-1]);n=464+80*j if m.endswith('007')else f['timeline'][j+1]
                query=t=='math'and 'graph'in y and k!='seen'
                if query:
                    alias=state_maps.get((b,m),mapping('math',n))
                    requests.append((y['graph'],alias,probe=='reset'))
                pending.append((b,m,t,k,y,tag,query))
        WorldCache={w:World(s,w,raw)for w in ('first','machine')}
        masks=iter(rust_positions(v,raw('first/oracle'),requests))
        for b,m,t,k,y,tag,query in pending:
            results={};errors=[]
            if k=='seen':
                results.update(training(t,y['graph']))
            else:
                if 'events'in y:results.update(memory_scores(y['events'],raw('bound/answer'),errors))
                if query:
                    results.update(graph_scores(v,y['graph'],next(masks),errors))
                    if m.endswith('Direct'):
                        for field in [x for x in results if 'state'in x]:del results[field]
                    if 'compound'in y:results.update(composition_scores(v,ix,y['compound'],y['graph'],errors))
                elif 'graph'in y:results.update(score_switch(s,raw,y['graph'],errors,WorldCache))
                if 'far'in y or 'distant'in y:
                    results.update(extra_scores(raw('extension/q'),raw('extension/target'),y.get('far'),raw('extension/x'),y.get('distant'),raw('extension/y'),errors))
            scores[b,m,k]=results
            reports['scores'].append(dict(tag,**results))
            for kind,j,q,x in errors:errs[b,m,k].append((kind,j,q,x))
        assert next(masks,None)is None
        reports['independent'].append(crosscheck(s,raw,pending,scores))
        # All intermediate failures remain reconstructible from the raw files.
        # Also export every terminal/non-standard intervention failure as a bitmask.
        for (b,m,k),e in errs.items():
            if k=='final' or k in interventions(b,m):
                reports['errors'].extend([s,b,m,k,*a]for a in e)
        for row in compare_flips(rec,meta,read,scores):reports['inversions'].append(dict(seed=s,**row))
        def failures(t,b,m,k,metric):
            l={'L':(0,'L'),'H3':(0,'H3'),'old_L':(5,'L'),'old_H3':(5,'H3'),'new_Mixed':(6,'Mixed'),'R':(1,'R')}
            typ,n=l[metric];w=WorldCache['machine'if typ==6 else 'first']
            return {j for g,j,_,_ in errs[b,m,k] if g==typ and (j>=64 if typ==1 else MATH[w.truth[j][0]]==n)}
        for b,m in jobs():
            t=task(m)
            if family(m)=='legacy':continue
            start='point1' if t=='late' else 'warm'
            for metric,n in ([('L',144),('H3',88),('R',160)]if t=='math'else[('old_L',72),('old_H3',44),('R',160)]):
                before=failures(t,b,m,start,metric);after=failures(t,b,m,'final',metric)
                near(len(before),n*(1-scores[b,m,start][metric]));near(len(after),n*(1-scores[b,m,'final'][metric]))
                reports['retention'].append(dict(seed=s,budget=b,method=m,task=t,at=start,metric=metric,n=n,
                  solved=n-len(before),still=n-len(before|after),lost=len(after-before),gained=len(before-after),end=n-len(after)))
        return reports
def store_results(root,results):
    root.mkdir(parents=True)
    for k,rows in results.items():
        if k=='errors':csvwrite(root/'errors.csv.gz','seed budget method mode kind question wrong_symbols wrong_inputs'.split(),rows)
        elif k=='curves':table(root/'curves.csv.gz',rows)
        else:table(root/(k+'.csv'),rows)
    write(root/'verified.json',dump({k:len(v)for k,v in results.items()}))
if __name__=='__main__':
    p=sys.argv[1];dest=Path(sys.argv[2]);validate_tools(p=='dev')
    for batch,s,path in list_seeds(p):
        if len(sys.argv)>3 and str(s)not in sys.argv[3:]:continue
        start=time.monotonic();r=one(s,path)
        store_results(dest/batch/str(s),r)
        print(batch,s,round(time.monotonic()-start,1),{k:len(v)for k,v in r.items()},flush=True)

