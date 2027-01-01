"""Post-hoc paired inclusion and membership checks. No model selection."""
from scope import World,initial_cue,header,view,decode,full,views,jobs,SLOTS,MODELS,verify_extra
from publication import *
from after import REVIEW
from contextlib import ExitStack
from metrics import composition_scores,memory_scores
from itertools import chain
CHECK=REVIEW/'check-sets'
NAMES={'math':['add','sub'],'switch':['old','new'],'late':['old','new']}
def describe(gain,loss):
    return ('mixed' if loss else 'gain') if gain else ('loss' if loss else 'same')
def compare(sets,anchor,gap):
    x=sets[anchor];y=sets[gap]
    return len(x-y),len(y-x)
def intersection(ref,A,B,allowed,robot):
    # DP on matching triples. The oracle and both learners can carry
    # different state names even when their visible predictions agree.
    active={(0,0,0):1}
    routes={}
    for _ in range(64):
        after=defaultdict(int)
        for (r,a,b),weight in active.items():
            state=r,a,b
            if state not in routes:
                edges=Counter()
                for pair in allowed:
                    y,t=ref[r,pair];u,l=A[a,pair];v,k=B[b,pair]
                    if u==y==v:edges[t,l,k]+=1
                routes[state]=tuple(edges.items())
            for tr,n in routes[state]:after[tr]+=n*weight
        active=after
        yield sum(n for (t,l,k),n in active.items()if robot or not t)

def compare_list(h,s):
    decisions=load(REVIEW/'dissection'/h/'contrasts.csv')
    decisions={(row['task'],int(row['round'])):row for row in decisions
               if int(row['seed'])==s and row['method']==primary(row['task'])}
    assert len(decisions)==12
    for t in TASKS:
        for b in ('K','F'):
            a=b+'-'+primary(t)
            for m in MODELS[1:]:
                yield (dict(task=t,budget=b,kind='peer',other=m,round=-1,step=0,revised=-1,chosen=-1),a,b+'-'+label(t,m))
        for r in range(4):
            d=decisions[t,r];take=int(d['chosen'])
            assert take in (0,1)
            rec=dict(task=t,budget='K',other='flip',round=r,chosen=take,revised=int(str(take)!=d['post']))
            a='K-'+primary(t)
            yield (dict(rec,kind='flip',step=0),a,a.replace('Scope','ScopeFlip'+str(r)))
            for n,tag in SLOTS.items():
                prefix=f'{primary(t)}/r{r}-{tag}'
                yield (dict(rec,kind='branch',step=n),prefix+str(take),prefix+str(1-take))

def memory(get,w,q,h,s):
    answers=get('data/bound/answer')
    idx=json.loads(get('data/bound/index'))
    expected={r['budget']+'-'+r['method']:r for r in load(ROOT/'reports/analysis'/h/'by_seed.csv')if int(r['seed'])==s}
    R={};CL={}
    for k in q:
        if '/'in k:continue
        path='readout/'+k+'/final/'
        actual=get(path+'events')
        score=memory_scores(actual,answers)
        R[k]={i for i in range(64,224) if actual[2*i:2*i+2]==answers[2*i:2*i+2]}
        assert score['R']==float(expected[k]['R'])==len(R[k])/160
        if expected[k]['task']=='math':
            errors=[]
            mark=composition_scores(w,idx,get(path+'compound'),get(path+'graph'),errors)
            CL[k]={j for j in idx if w.truth[j][0]==2}-{j for _,j,_,_ in errors}
            assert mark['CL']==float(expected[k]['CL'])==len(CL[k])/144
    return R,CL,expected

def answer(net,word):
    s=0;reply=[]
    for p in word:
        y,s=net[s,p]
        reply.append((y,s))
    return reply
def decode_input(word,w,c):
    return bytes([len(word),w.k['cue'][c]])+bytes(chain.from_iterable((w.k['left'][a],w.k['right'][b]) for a,b in word))
def decode_output(values,w):
    return bytes(chain.from_iterable((w.k['glyph'][y],s)for y,s in values))
def as_string(raw):
    return ''.join(str(x)for x in raw)
def confirm(tmp,stage,cks,requests,labels):
    fee=0;size=0;costs=[]
    for i,(k,examples)in enumerate(sorted(requests.items())):
        alias=f'read-{i}'
        data=b''.join(examples)
        target=b''.join(examples.values())
        ck=cks[k]
        write(tmp/'ck'/alias,ck)
        write(stage/(alias+'.input'),data)
        out=stage/alias
        command(ENGINE/'assess',tmp/'ck'/alias,stage/(alias+'.input'),'-','-','normal',out,'-','-')
        response,used=verify_extra(dict(ck=sha(ck)),data,(out/'graph').read_bytes(),json.loads((out/'run.json').read_bytes()))
        assert target==response
        fee+=used;size+=len(examples)
        costs.append(dict(id=alias,key=k,model=sha(ck),input=sha(data),output=sha(target),cases=len(examples),inst=used))
    write(stage/'costs.json',dump(costs))
    assert 2*len(labels)>=size
    return dict(deploy=len(costs),real=size,inst=fee)
def run_seed(h,s,path,data,goal):
    t0=time.monotonic()
    with ExitStack()as stack:
        get,early,_=views(stack,h,s,path)
        frame=REVIEW/'span'/h/f'{s}.zip'
        z,_,read=read_track(frame);stack.enter_context(z)
        tmp=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT/'tmp')))
        stage=tmp/'readout';stage.mkdir()
        mapping={r['key']:r for r in json.loads(read('log.json'))}
        w=World(s,'first',lambda k:get('data/'+k));u=World(s,'machine',lambda k:get('data/'+k))
        init=initial_cue(s)
        alpha=header(w,b'')[:-4]+bytes(u.k['u']+u.k['v']+[init])
        truth={('math',c):view(w,c)[0]for c in (0,1)}
        for t in ('switch','late'):
            truth[t,init]=truth['math',init];truth[t,1-init]=view(u,1-init)[0]
        held=tuple(sorted(w.ban))
        assert len(held)==22 and len(alpha)==153
        access=list(compare_list(h,s))
        need=set(k for _,a,b in access for k in (a,b))
        assert len(access)==120
        cks={};banks={};nets={};singles={}
        for r,ck,_ in jobs(h,s,get,early):
            k=r['key']
            if k not in need:continue
            assert k not in cks and mapping[k]['ck']==sha(ck)
            cks[k]=ck;banks[k]=read(k+'/edges')
            assert len(banks[k])==4002 and mapping[k]['edges']==sha(banks[k])
        assert set(cks)==need
        numbers=gzip.decompress((REVIEW/'ranges'/h/f'{s}.bin.gz').read_bytes())
        assert len(numbers)==1520*64*112 and len(data)==1520
        for j,r in enumerate(data):
            k=r['key'];c=int(r['c'])
            if k not in need:continue
            assert r['ck']==mapping[k]['ck']and r['task']==mapping[k]['task']
            if (k,c) not in nets:
                mask=[0]*4;start=2*w.k['cue'][c]
                mask[start:start+2]=[int(r[f])for f in ('output_mask','prior_mask')]
                nets[k,c]=decode(w,banks[k],tuple(mask),c)[0]
            series=[]
            for n in range(64):
                start=(j*64+n)*112
                x=int.from_bytes(numbers[start:start+56],'little')
                y=int.from_bytes(numbers[start+56:start+112],'little')
                assert 0<=x<=y and y
                series.append((x,y))
            assert series[-1]==(int(r['good64']),int(r['total64']))
            singles[k,c,r['domain']]=series
        R,CL,expect=memory(get,w,need,h,s)
        queries=[]
        records=bytearray(alpha)
        for no,(choice,a,b) in enumerate(access):
            t=choice['task']
            for c in (0,1):
                robot=t!='math'and c!=init
                ctx=['add','sub'][c]if t=='math'else('new'if robot else 'old')
                for dom in ('all','held'):
                    records.extend(bytes([c,int(robot),int(dom=='held')])+banks[a]+banks[b])
                    queries.append((no,a,b,c,ctx,robot,dom))
        result=sp.run([CHECK],input=bytes(records),stdout=sp.PIPE,check=True).stdout
        assert len(result)==len(queries)*130==480*130
        write(stage/'directions.bin',result)
        detail=[];outcomes=[];witness=[];requests=defaultdict(dict)
        integers=bytearray()
        for i,(no,a,b,c,ctx,robot,dom)in enumerate(queries):
            choice=access[no][0];t=choice['task']
            gt=truth[t,c];allowed=full if dom=='all'else held
            info=dict(batch=h,seed=s,pair=no,**choice,left=a,right=b,context=ctx,c=c,domain=dom)
            steps=list(intersection(gt,nets[a,c],nets[b,c],allowed,robot))
            gains=[];losses=[]
            for n,both in enumerate(steps):
                (ca,total),(cb,y)=singles[a,c,dom][n],singles[b,c,dom][n]
                assert total==y and 0<=both<=min(ca,cb)and ca+cb-both<=total
                gains.append(ca-both);losses.append(cb-both)
                integers.extend(both.to_bytes(56,'little'))
            signs=describe(any(gains),any(losses))
            firsts={}
            for j,(values,direction) in enumerate([(gains,'gain'),(losses,'loss')]):
                pos=i*130+j*65;n=result[pos]
                assert n==next((i+1 for i,v in enumerate(values) if v),0)
                firsts[direction+'_width']=n
                if not n:continue
                word=[divmod(p,10)for p in result[pos+1:pos+1+n]]
                assert all(p in allowed for p in word)
                gold=answer(gt,word)
                assert robot or gold[-1][1]==0
                question=decode_input(word,w,c)
                show={'truth':as_string(y for y,_ in gold)}
                for name,k in [('a',a),('b',b)]:
                    reply=answer(nets[k,c],word)
                    raw=decode_output(reply,w)
                    assert requests[k].setdefault(question,raw)==raw
                    show[name]=as_string(y for y,_ in reply)
                    show[name+'_states']=as_string(v for _,v in reply)
                assert (show['truth']==show['a'])==(j==0)
                assert (show['truth']==show['b'])==(j==1)
                witness.append(dict(**info,side=direction,length=n,l=as_string(x for x,_ in word),r=as_string(x for _,x in word),
                                   **show,input=question.hex()))
            detail.append(dict(**info,sign=signs,**firsts,gain_widths=sum(bool(x)for x in gains),loss_widths=sum(bool(x)for x in losses),
                               both64=steps[-1],gain64=gains[-1],loss64=losses[-1],total64=total))
        assert len(integers)==480*64*56
        for no,(choice,a,b)in enumerate(access):
            row=dict(batch=h,seed=s,pair=no,**choice,left=a,right=b)
            rr=detail[4*no:4*no+4]
            for dom in ('all','held'):
                q=[r for r in rr if r['domain']==dom]
                assert len(q)==2 and {y['context']for y in q}==set(NAMES[choice['task']])
                for r in q:row[dom+'_'+r['context']]=r['sign']
                ga=any(r['gain_width'] for r in q);lo=any(r['loss_width'] for r in q)
                row[dom]=describe(ga,lo)
                if a in R:
                    for f,items in [('R',R),('CL',CL)]:
                        if a not in items:continue
                        gain,loss=compare(items,a,b)
                        row[f+'_gain']=gain;row[f+'_loss']=loss
                        row[f]=describe(gain,loss)
                        ga|=bool(gain);lo|=bool(loss)
                        row[dom+'_with_'+f]=describe(ga,lo)
                    endpoint='L'if choice['task']=='math'else 'new_Mixed'
                    row['diff']=float(expect[a][endpoint])-float(expect[b][endpoint])
                    row['diff_R']=float(expect[a]['R'])-float(expect[b]['R'])
                    if a in CL:row['diff_CL']=float(expect[a]['CL'])-float(expect[b]['CL'])
            if row['all']=='same':assert row['held']=='same'
            if row['all']=='gain':assert row['held']in ('same','gain')
            if row['all']=='loss':assert row['held']in ('same','loss')
            outcomes.append(row)
        cost=confirm(tmp,stage,cks,requests,witness)
        table(stage/'witness.csv',witness)
        write(stage/'pairs.json',dump(outcomes))
        write(stage/'intersection.gz',gzip.compress(bytes(integers),compresslevel=5,mtime=0))
        bundle(stage,tmp/'pair.zip')
        dest=goal/h/f'{s}.zip'
        os.link(tmp/'pair.zip',dest)
        proof=dict(seed=s,comparisons=len(detail),counts=480*64,sha256=sha(dest.read_bytes()),witness=len(witness),**cost)
        print(h,s,len(witness),cost['deploy'],cost['real'],round(time.monotonic()-t0,2),flush=True)
        return outcomes,detail,witness,proof
def main(phase,goal):
    verify_sources()
    for h in groups(phase):
        (goal/h).mkdir(parents=True,exist_ok=True)
        observations=blocks(load(REVIEW/'ranges'/h/'observed.csv'),['seed'])
        output={k:[]for k in ('outcomes','detail','witness','proof')}
        for _,s,path in list_seeds(h):
            vals=run_seed(h,s,path,observations[str(s),],goal)
            for (k,v),value in zip(output.items(),vals):
                if k=='proof':v.append(value)
                else:v.extend(value)
        for k,v in output.items():table(goal/h/(k+'.csv'),v)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
