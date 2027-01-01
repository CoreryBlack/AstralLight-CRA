"""Build an evidence stream from existing predictions. No query generator, optimizer or model.
Recheck each counterexample by traversing the original recorded local outputs."""
from panel import *
from legacy import table,load
from switch import initial_cue
from collections import defaultdict
def cases(t):
    for pre in ('','Tf','TfPrior'):
        for suffix in ('ScopeDelayed','ScopePost','Free'):
            yield label(t,pre+'LongContrast@'+suffix)
    for target in ('LongContrast@ScopeQuick','LongContrast@ScopeHold','LongContrast@ScopeDelayShuffled',
          'LongContrast@ScopeDelayNegated','LongContrast@ScopeDelayFrozen','Long@ScopeDelayed','Long@Free',
          'LongContrast@BothOnFree','LongContrast@ScopeCoin','MidContrast@ScopeDelayed'):
        yield label(t,target)
    if t!='math':
        for op in ('SeenOnFree','OtherOnFree'):yield label(t,'LongContrast@'+op)
def banks(s,source,batch):
    d=ROOT/'evidence'/batch/str(s)
    desc={(r['budget'],r['method']):r for r in load(d/'structures.csv')if r['point']=='5'}
    scores={(r['budget'],r['method']):r for r in load(d/'scores.csv') if r['mode']=='final'}
    targets=[];observed=[];stream=bytearray()
    z,mapping,read=read_track(source)
    with z:
        get=lambda k:read('data/'+k)
        v=World(s,'first',get);machine=World(s,'machine',get)
        old=initial_cue(s)
        for taskname in TASKS:
            same=taskname=='math'
            worlds=[(v,0,'add'),(v,1,'sub')] if same else [(v,old,'old'),(machine,1-old,'new')]
            raw=get(('first'if same else'alternate')+'/challenge')
            seqs=list(records(raw))
            groups=[[(i,t)for i,t in enumerate(w.truth)if t[1]==op]for w,op,_ in worlds]
            places={q:i for i,q in enumerate(seqs)}
            rows={};point=0
            for q in seqs:
                assert q not in rows
                rows[q]=point;point+=2*len(q[1])
            assert len(places)==sum(map(len,groups))
            for m in cases(taskname):
                for b in C['budgets']:
                    f=desc[b,m];assert not json.loads(f['graph'])['continuous']
                    pred=read('readout/'+jobname(b,m)+'/final/graph')
                    assert len(pred)==point and f['hash']==mapping['jobs/'+jobname(b,m)+'/final.ckpt'][0]
                    endpoint='L' if same else 'new_Mixed'
                    for (w,c,name),group in zip(worlds,groups):
                        glyph={k:i for i,k in enumerate(w.k['glyph'])}
                        stream.append(int(w.w=='first'))
                        stream.extend(int((a,h)in w.ban)for a in range(10)for h in range(10))
                        stream.extend(struct.pack('<I',len(group)))
                        edge={};truth={};fails=[];keys=[]
                        for i,(label,op,x) in group:
                            assert c==op
                            q=w.questions[i];offset=rows[q]
                            payload=pred[offset:offset+2*len(x)]
                            stream.append(len(x));prior=0;hit=True
                            for a1,(a,h,st,y,after) in enumerate(x):
                                out,rt=glyph[payload[2*a1]],payload[2*a1+1]
                                stream.extend((a,h,st,y,after,out,rt))
                                value=10*a+h
                                assert edge.setdefault((prior,value),(out,rt))==(out,rt)
                                assert truth.setdefault((st,value),(y,after))==(y,after)
                                prior=rt
                                hit=hit and out==y
                            if not hit:fails.append(places[q])
                            keys.append(places[q])
                        assert len(truth)==200
                        targets.append(dict(seed=s,budget=b,task=taskname,method=m,context=name,
                           label=c,world=w.w,endpoint=endpoint,score=float(scores[b,m][endpoint]),
                           checkpoint=f['hash'],sample_count=len(group),failed=len(fails),
                           first_failed_index=fails[0] if fails else None))
                        observed.append((edge,truth,keys,w.ban))
    exe=ROOT/'review/check-closure'
    p=sp.run([exe],input=stream,check=True,capture_output=True)
    lines=p.stdout.decode().splitlines()
    assert len(lines)==3*len(targets)
    result=[]
    for pos,line in enumerate(lines):
        i,code,status,ne,n,checked,missing,wrong,raw,j,prediction,reference,path=line.split()
        i=int(i);code=int(code);row=targets[i];j=int(j)
        assert i==pos//3 and code==2-pos%3
        edge,truth,keys,ban=observed[i]
        assert int(ne)==len(edge) and (keys[int(raw)]if int(raw)>=0 else None)==row['first_failed_index']
        detail={}
        if status=='mismatch':
            assert int(wrong)>0
            a=q=0
            pairs=list(map(int,path.split('.')))
            assert len(pairs)<=64
            for k,ij in enumerate(pairs):
                assert code==2 or (divmod(ij,10) in ban)==bool(code)
                y,a=truth[a,ij]
                if k<=j:
                    u,q=edge[q,ij]
                    if k<j:assert y==u
                    else:assert y!=u and y==int(reference)and u==int(prediction)
            assert not a or row['world']=='machine'
            detail=dict(witness=path,first_error=j,output=prediction,target=reference)
        elif status=='complete':
            assert not int(wrong)and not int(missing)
        else:assert status=='partial'and int(missing)and not int(wrong)
        result.append(dict(**row,domain=['rest','held','all'][code],status=status,
            edges=int(ne),state_pairs=int(n),covered=int(checked),missing=int(missing),mismatches=int(wrong),**detail))
    return result

def summarize_batch(batch,root):
    data=[]
    for _,s,path in list_seeds(batch):
        data.extend(banks(s,path,batch))
    table(root/batch/'local.csv',data)
    categories=defaultdict(lambda:defaultdict(list))
    for r in data:categories[tuple(r[k]for k in ('budget','task','method','domain'))][r['seed']].append(r)
    summary=[]
    for (b,t,m,d),seeds in categories.items():
        assert len(seeds)==len(SEEDS[batch])
        count=defaultdict(int)
        for key,row in seeds.items():
            assert len(row)==2
            code='mismatch' if any(r['status']=='mismatch' for r in row)else ('complete' if all(r['status']=='complete'for r in row)else 'partial')
            count[code]+=1
            assert row[0]['score']==row[1]['score']
            if row[0]['score']==1.:
                count['perfect']+=1;count['perfect_'+code]+=1
            if code=='complete' and (d=='all'or d=='held'and t=='math'):assert row[0]['score']==1.
        summary.append(dict(budget=b,task=t,method=m,domain=d,n=len(seeds),
            **{k:count[k]for k in ('complete','partial','mismatch','perfect','perfect_complete','perfect_partial','perfect_mismatch')}))
    table(root/batch/'results.csv',summary)
    print(batch,'verified',len(data),'context x domain rows',len(summary),'summaries')
if __name__=='__main__':
    verify_sources()
    for batch in (BATCHES if sys.argv[1]=='all'else [sys.argv[1]]):summarize_batch(batch,Path(sys.argv[2]))

