"""Retrospective local symmetry experiments. The model never receives a number codec or answer."""
from publication import *
from panel import stages,jobs,jobname
from itertools import product
import shutil
observer=ROOT/'review/localview/cra-port-observer'
PANEL=[MAIN,*MIRROR,*PEERS,*CASUAL,'Long@ScopeDelayed','Long@Free','Locked-Trace','Adaptive007']
def plans():
    for b in C['budgets']:
        methods=[label('math',m) for m in PANEL]
        if b=='K':methods.extend(primary('math').replace('Scope','ScopeFlip'+str(j))for j in range(4))
        for m in methods:
            assert (b,m)in jobs()
            for mode,file in stages(m):
                if mode=='final'or m==primary('math'):
                    yield b,m,mode,file

def tests(codes):
    contents=[];payload=bytearray()
    for op,pre,a,b in product('+-',[0,1],range(10),range(10)):
        x,y=('0'+str(a),'0'+str(b))if op=='+'else('1'+str(a),'0'+str(b))
        if pre:
            x+=('9'if op=='+'else'0');y+=('9'if op=='+'else'1')
        words=[codes['cue']['+-'.index(op)]]
        for l,r in zip(x[::-1],y[::-1]):
            words.extend([codes['left'][int(l)],codes['right'][int(r)]])
        payload.extend([len(x),*words])
        contents.append(dict(index=len(contents),op=op,pre=pre,a=a,b=b,left=x,right=y,
          held=int([a,b] in codes['held'])))
    assert len(contents)==400
    assert sum(r['held']for r in contents)==88
    return contents,bytes(payload)
def run(z,idx,get,work):
    alpha=json.loads(get('data/first/private.json'))
    codes={k:alpha[k]for k in ['glyph','cue','left','right','held']}
    prompts,extra=tests(codes)
    before=get('data/first/challenge')
    write(work/'panel',before+extra)
    write(work/'probes',extra)
    write(work/'codec.json',dump(codes))
    results=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp')as tmp:
        path=Path(tmp)
        for b,m,point,file in plans():
            name=jobname(b,m);inp='jobs/'+name+'/'+file
            raw='readout/'+name+'/'+point+'/graph'
            weight=get(inp);seedout=get(raw)
            check=path/f'{name}-{point}.ckpt'
            write(check,weight)
            dest=work/name/point
            dest.parent.mkdir(exist_ok=True)
            command(ENGINE/'assess',check,work/'panel','-','-','normal',dest,'-','-')
            data=(dest/'graph').read_bytes()
            assert data[:len(seedout)]==seedout and len(data)==len(seedout)+2000
            result=json.loads((dest/'run.json').read_bytes())
            assert sha(weight)==result['checkpoint'] and sha(data)==result['output']['graph']
            if b=='K'and m==primary('math'):
                command(observer,check,work/'probes',dest/'ports.json')
            results.append(dict(budget=b,method=m,point=point,state=inp,model=sha(weight),
                        checked=raw,original=sha(seedout),size=len(seedout),supplement=sha(data[len(seedout):]),cost=result['load']['inst']+sum(w['inst']for w in result['cost'])))
    write(work/'finalized.json',dump(results))
    return prompts,codes,results
def decode(snapshot,work,items,code):
    dest=work/jobname(snapshot['budget'],snapshot['method'])/snapshot['point']
    data=(dest/'graph').read_bytes()[snapshot['size']:]
    probe=dest/'ports.json'
    detail=[]
    if probe.exists():
        obj=json.loads(probe.read_bytes());detail=obj['traces']
        assert obj['model']==snapshot['model'] and len(detail)==len(items) and obj['prompt']==sha((work/'probes').read_bytes())
    fields=['budget','method','point'];meta={k:snapshot[k]for k in fields}
    output=[];p=0;raw=code['glyph']
    for r in items:
        n=len(r['left']);x=int(r['left']);y=int(r['right'])
        value=x+y if r['op']=='+'else x-y
        truth=str(value).zfill(n)
        assert len(truth)==n
        word=data[p:p+n*2];p+=n*2
        prediction=''.join(str(raw.index(v))for v in word[::2][::-1])
        j=r['pre']
        failure=next((k for k,(a,b)in enumerate(zip(prediction[::-1],truth[::-1])) if a!=b),-1)
        row=dict(**meta,**r,truth=truth,prediction=prediction,states='.'.join(map(str,word[1::2])),
           right_all=int(prediction==truth),first_error_low_first=failure,
           primer_error=int(j>0 and failure==0),right_inspected=int(prediction[-1-j]==truth[-1-j]))
        if detail:
            packet=detail[r['index']]
            assert packet['index']==r['index']
            readings=packet['steps']
            assert bytes(a for entry in readings for a in entry['response'])==word
            expected=raw[int(truth[-1-j])];pair=readings[j]
            assert pair['input'][1:3]==[code['left'][r['a']],code['right'][r['b']]]
            tone=next(q for q in pair['ports']if q['target']==0)
            scores=tone['scores'];top=tone['chosen']
            selected=scores[top]
            others=[v for i,v in enumerate(scores) if v is not None and i!=top]
            row.update(input_state=pair['input'][3],shown=raw.index(top),reference=raw.index(expected),
                symbol_activation=selected,true_activation=scores[expected],margin=selected-max(others)if others else None,
                issued=pair['response'][1],competing=raw.index(scores.index(max(others)))if others and max(others)!=selected else None)
        output.append(row)
    assert p==len(data)
    return output
def one(batch,s,path,target):
    if target.exists():
        z,idx,get=read_track(target)
        with z:
            for k in idx:get(k)
        return
    start=time.monotonic()
    box=Path(tempfile.mkdtemp(dir=ROOT/'tmp',prefix=f'local-{s}-'))
    z,idx,get=read_track(path)
    with z:items,code,receipts=run(z,idx,get,box)
    # All evaluations now on disk. This call to decode is the first comparison to truth.
    data=[q for v in receipts for q in decode(v,box,items,code)]
    table(box/'queries.csv',items)
    table(box/'readout.csv',data)
    write(box/'source.json',dump(dict(batch=batch,seed=s,raw=sha(path.read_bytes()),reader=sha(observer.read_bytes()),
         engine=sha((ENGINE/'assess').read_bytes()),tested=len(data),snapshots=len(receipts))))
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=target.with_suffix('.part')
    size=bundle(box,stage)
    os.link(stage,target);stage.unlink()
    print(batch,s,len(receipts),len(data),size,sha(target.read_bytes()),round(time.monotonic()-start,2),flush=True)
    shutil.rmtree(box)

def summarize(phase,where,out):
    for batch in groups(phase):
        coverage={(int(r['seed']),r['budget'],r['method'],r['context']):r['status']for r in load(ROOT/'review/coverage'/batch/'local.csv') if r['task']=='math'and r['domain']=='all'}
        people=[];examples=[];lost=[];exposure=[];wrong=[]
        for _,s,path in list_seeds(batch):
            archive=where/batch/f'{s}.zip'
            z,idx,read=read_track(archive)
            with z:
                for key in idx:read(key)
                info=json.loads(read('source.json'));assert info['raw']==sha(path.read_bytes()) and info['reader']==sha(observer.read_bytes())
                data=list(csv.DictReader(io.StringIO(read('readout.csv').decode())))
                receipts=json.loads(read('finalized.json'))
                assert len(data)==400*len(receipts)==info['tested']
                exposure.append(dict(batch=batch,seed=s,sha256=sha(archive.read_bytes()),models=len(receipts),
                   probes=len(data),assessed=sum(v['cost'] for v in receipts)))
            orig=blocks(data,['budget','method','point'])
            entries=[]
            for (b,m,p),rows in orig.items():
                group={(r['op'],r['pre'],int(r['a']),int(r['b'])):r for r in rows}
                assert len(group)==400
                for r in rows:
                    if r['right_all']=='0':wrong.append(dict(batch=batch,seed=s,**r))
                    if r['op']=='+' and r['pre']=='0' and (int(r['a']),int(r['b'])) in [(6,3),(3,6)]:
                        examples.append(dict(batch=batch,seed=s,**r))
                fields=dict(batch=batch,seed=s,budget=b,method=m,point=p)
                for (op,j),g in blocks(rows,['op','pre']).items():
                    k='add'if op=='+' else'sub'
                    right=sum(int(r['right_all'])for r in g)
                    if p=='final' and coverage.get((s,b,m,k))=='complete':assert right==len(g)
                    rec=dict(**fields,op=op,pre=j,all_wide=right,first_bad=sum(int(r['primer_error'])for r in g),
                        inspected=sum(int(r['right_inspected'])for r in g),
                        held=sum(int(r['right_all'])*int(r['held'])for r in g))
                    if op=='+':
                        pair=[(group[op,j,a,c],group[op,j,c,a]) for a in range(10)for c in range(a+1,10)]
                        assert all(l['truth']==r['truth']for l,r in pair)
                        rec['asymmetric']=sum(l['prediction']!=r['prediction']for l,r in pair)
                        rec['one_wrong']=sum(l['right_all']!=r['right_all']for l,r in pair)
                    entries.append(rec)
            people.extend(entries)
            for b in C['budgets']:
                final=orig[b,primary('math'),'final']
                before=orig[b,primary('math'),'point3']
                for v,w in zip(before,final):
                    assert v['index']==w['index']
                    if v['prediction']!=w['prediction']:
                        lost.append(dict(batch=batch,seed=s,**{k:v[k]for k in ('index','op','pre','left','right','held','truth')},budget=b,
                            before=v['prediction'],after=w['prediction'],correct_before=v['right_all'],correct_after=w['right_all']))
        sizes=blocks(people,['budget','method','point','op','pre'])
        summary=[]
        for group,v in sizes.items():
            assert len(v)==len(SEEDS[batch])
            f=dict(zip(('budget','method','point','op','pre'),group))
            r=dict(batch=batch,**f,total=len(v),perfect=sum(y['all_wide']==100 for y in v))
            for k in ['all_wide','first_bad','inspected','held','asymmetric','one_wrong']:
                if k in v[0]:
                    r[k]=sum(q[k]for q in v)
                    r[k+'_people']=sum(q[k]>0 for q in v)
            summary.append(r)
        for key,records in [('summary',summary),('all',people),('ordered',examples),('cost',exposure),('errors',wrong)]:
            table(out/batch/(key+'.csv'),records)
        if lost:table(out/batch/'tail.csv',lost)
        else:write(out/batch/'tail.csv',b'batch,seed,index,op,pre,left,right,held,truth,budget,before,after,correct_before,correct_after\n')
        print(batch,len(people),'conditions',len(wrong),'whole-sequence mistakes',len(lost),'changed by tail',flush=True)

if __name__=='__main__':
    mode,phase=sys.argv[1:3];dest=Path(sys.argv[3]);verify_sources()
    if mode=='run':
        for h,s,archive in list_seeds(phase):
            if len(sys.argv)>4 and str(s) not in sys.argv[4:]:continue
            one(h,s,archive,dest/h/(str(s)+'.zip'))
    elif mode=='summary':
        summarize(phase,dest,Path(sys.argv[4]))
    else:raise ValueError(mode)
