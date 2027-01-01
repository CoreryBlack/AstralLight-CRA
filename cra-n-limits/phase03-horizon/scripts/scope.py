"""Read ONLY sealed span responses. Exact path counts; pre-/post-feedback equivalence."""
from rangeview import *
from collections import deque
from guard import World
from universe import header
from switch import initial_cue
from itertools import product
COUNT=ROOT/'review/count-words'
MASK=ROOT/'review/range/readmask'
full=tuple(product(range(10),repeat=2))

def view(w,c):
    seen={};sample=[];j=w.k['cue'][c]
    for i,(tag,task,steps)in enumerate(w.truth):
        if task!=c:continue
        inp=w.questions[i]
        assert inp[0]==j
        for a,b,s,y,n in steps:
            assert seen.setdefault((s,(a,b)),(y,n))==(y,n)
        sample.append((tag,inp[1]))
    assert len(seen)==200
    return seen,sample
def decode(w,bank,mask,c):
    j=w.k['cue'][c]
    classes=mask[2*j:2*j+2];digits=w.k['glyph']
    edges={};seen_states=set();codes=set();glyph=set()
    for prior in range(10):
        start=2+j*2000+200*prior;row=bank[start:start+200]
        if row[0]==255:
            assert row==bytes([255]*200);continue
        seen_states.add(prior)
        for a,b in full:
            k=2*(10*w.k['left'][a]+w.k['right'][b])
            y,s=row[k:k+2];assert max(y,s)<10
            for i,f in enumerate([y,s]):assert ((classes[i] or 1) >> f)&1
            edges[prior,(a,b)]=(digits.index(y),s);codes.add(s);glyph.add(y)
    assert seen_states=={0}|codes
    assert len(seen_states)<=10
    result=dict(route=bank[j],states=len(seen_states),maxcode=max(seen_states),symbols=len(glyph),output_mask=classes[0],prior_mask=classes[1],
                fallback=int(classes==(0,0)),constant_zero=int(glyph=={0}and codes=={0}))
    if result['fallback']:assert result['constant_zero']
    return edges,result
def original_inputs(w,sample,seen,raw):
    pos=0
    a=w.k['left'];b=w.k['right'];digits=w.k['glyph']
    for tag,frames in sample:
        p=0
        for l,r in frames:
            v,n=seen[p,(a.index(l),b.index(r))]
            assert raw[pos]==digits[v] and raw[pos+1]==n
            pos+=2;p=n
    return pos
def math_count(truth,net,allowed,machine):
    den={0:1};x={(0,0):1}
    graph={};totals={}
    for t in (0,1):
        totals[t]=Counter(truth[t,p][1]for p in allowed)
        for k in range(10):
            if (k,allowed[0])not in net:continue
            nxt=Counter()
            for p in allowed:
                y,a=truth[t,p];z,b=net[k,p]
                if y==z:nxt[a,b]+=1
            graph[t,k]=nxt
    def step(dist,edges):
        after={}
        for k,f in dist.items():
            for j,d in edges[k].items():after[j]=after.get(j,0)+f*d
        return after
    for width in range(1,65):
        x=step(x,graph);den=step(den,totals)
        count=sum(d for (s,u),d in x.items() if machine or s==0)
        denom=sum(den.values()) if machine else den.get(0,0)
        assert sum(den.values())==len(allowed)**width
        if not machine and len(allowed)==100:
            n=10**width;assert denom==n*(n+1)//2
        assert 0<=count<=denom and denom>0
        yield count,denom
def equivalent(a,b,truth,machine):
    # Emit a shortest distinguishing prefix if any. A final overflow on an
    # arithmetic prefix can be discharged with one additional high input.
    seen={(0,0)};q=deque([(0,0,(),0)])
    difference=None;state=False
    while q:
        s,t,path,ref=q.popleft()
        for p in full:
            y,m=a[s,p];z,n=b[t,p]
            state|=m!=n
            if y!=z:
                if difference is None:
                    words=path+(p,)
                    if not machine and truth[ref,p][1]:
                        words=words+(next(u for u in full if truth[1,u][1]==0),)
                    assert len(words)<=64
                    difference=words
            if (m,n)not in seen:
                seen.add((m,n));q.append((m,n,path+(p,),truth[ref,p][1]))
    if difference:
        l=r=h=0;diffs=0
        for p in difference:
            y,l=a[l,p];z,r=b[r,p];_,h=truth[h,p];diffs+=int(y!=z)
        assert (machine or not h)and diffs
    return int(difference is None),int(not state),'.'.join(str(i)+str(j)for i,j in (difference or ()))
def match(src,read,mapping):
    r,ck,raw=src;name=r['key'];root=name+'/'
    assert {k:mapping[k] for k in r}==r
    vals=[read(root+k)for k in ('graph','far','run.json')]
    a,b,info=vals;extra=[]
    paid=validate(r,json.loads(info),a,b)
    def probe(k,q):
        assert read(root+k+'.input')==q
        extra.append(k)
        return verify_extra(r,q,read(root+k+'/graph'),json.loads(read(root+k+'/run.json')))
    table0,n,fee=complete(ins(ck,a,b),probe)
    assert n==len(extra)*100==mapping['extra']
    assert fee+paid==mapping['inst'] and mapping['edges']==sha(table0)and table0==read(root+'edges')
    return table0,4+len(extra)*3
def track(h,s,path,loc):
    file=loc/h/f'{s}.zip'
    with ExitStack()as stack:
        get,early,prior=views(stack,h,s,path)
        z,idx,read=read_track(file);stack.enter_context(z)
        mapping=json.loads(read('log.json'))
        assert len(mapping)==380
        seq=list(jobs(h,s,get,early))
        assert len(seq)==380
        v=World(s,'first',lambda k:get('data/'+k));w=World(s,'machine',lambda k:get('data/'+k))
        init=initial_cue(s)
        assert all(v.k[j]==w.k[j]for j in ['left','right','glyph','cue']) and v.ban==w.ban
        alpha=header(v,b'')[:-4]+bytes(w.k['u']+w.k['v']+[init]);assert len(alpha)==153
        banks=[];actual=1
        for item,r in zip(seq,mapping):
            bank,n=match(item,read,r)
            actual+=n;banks.append(bank)
        assert actual==len(idx)
        state_ids=sp.run([MASK],input=b''.join(struct.pack('<I',len(ck))+ck for _,ck,_ in seq),stdout=sp.PIPE,check=True).stdout
        masks=list(struct.iter_unpack('<4H',state_ids))
        ask=alpha+b''.join(bytes([int(r['task']!='math')])+bank for (r,_,_),bank in zip(seq,banks))
        reply=sp.run([COUNT],input=ask,stdout=sp.PIPE,check=True).stdout
        assert len(reply)==380*4*64*112 and len(masks)==380
        gold={q:view(v,q)for q in [0,1]}
        machine=view(w,1-init)
        groups0=[];bench={}
        step=0;all_out=0
        for j,((r,ck,raw),bank,mask)in enumerate(zip(seq,banks,masks)):
            t=r['task'];k=r['key'];span=0
            lesson=[0,1]if t=='math'else [init,1-init]
            lengths={c:2*sum(len(f)for tag,f in (gold[c][1]if t=='math'or c==init else machine[1]))for c in lesson}
            data={};start=0
            for c in lesson:
                data[c]=raw[start:start+lengths[c]];start+=lengths[c]
            assert start==len(raw)
            if t=='math' and r['kind']=='final' and any(label('math',x)==r['method']for x in MODELS):
                assert prior(k+'/p1-000/graph')==read(k+'/graph')and prior(k+'/p2-000/graph')==read(k+'/far')
            for c in (0,1):
                robot=t!='math'and c!=init
                ctx=['add','sub'][c]if t=='math'else ('new'if robot else 'old')
                target,sample=machine if robot else gold[c]
                net,flags=decode(v,bank,mask,c)
                blob=data[c]
                span+=original_inputs(v,sample,net,blob)
                detail=dict(**r,context=ctx,c=c,**flags)
                if r['kind']=='branch':
                    bench[t,r['method'],r['round'],r['step'],r['arm'],ctx]=(net,target,blob,flags)
                for domain,pairs in [('all',full),('held',tuple(sorted(v.ban)))]:
                    num=0;limits={}
                    for length,(ok,total)in enumerate(math_count(target,net,pairs,robot),1):
                        x=int.from_bytes(reply[step:step+56],'little');y=int.from_bytes(reply[step+56:step+112],'little');step+=112
                        assert (x,y)==(ok,total),(k,c,domain,length,x,y,ok,total)
                        num+=int(ok==total)
                        if length in (1,2,4,8,16,32,64):
                            limits['p'+str(length)]=ok/total
                    groups0.append(dict(**detail,domain=domain,perfect=int(num==64),widths_full=num,good64=ok,total64=total,**limits))
            assert span==len(raw)
            all_out+=span//2
        assert step==len(reply)
        pairs=[]
        for (t,m,rnd,slot,arm,ctx),item in bench.items():
            if arm:continue
            a,truth,p0,z0=item;b,copy0,p1,z1=bench[t,m,rnd,slot,1,ctx]
            assert truth==copy0
            same,carry,example=equivalent(a,b,truth,ctx=='new')
            recorded=int(p0[::2]==p1[::2])
            if same:assert recorded
            root=f'jobs/K-{m}/r{rnd}/'
            phase='first'if ctx=='new'and rnd==dict(switch=0,late=2)[t]else'other'
            observation=json.loads(get(root+'commit.json'))
            j1=list(SLOTS).index(slot)
            if j1<3:
                cases=json.loads(get(root+'a.json'))
                block=[rec[j1]['novel']['sequences']for rec in cases]
                votes=observation['decision']['observed'][j1]
                tie=int(votes[0]==votes[1]==0)
                tie_all=int(not any(votes))
            else:
                block=[x['novel']['sequences']for x in json.loads(get(root+'b.json'))]
                tie=tie_all=''
            if phase=='first' and same:assert block[0]==block[1]
            assert len(block[0])==len(block[1])==32
            pairs.append(dict(batch=h,seed=s,task=t,method=m,round=rnd,step=slot,context=ctx,phase=phase,
                same_answer=same,same_state=carry,same_exam=recorded,same_internal=int(block[0]==block[1]),
                tie=tie,tie_all=tie_all,default_both=z0['fallback']*z1['fallback'],
                raw_zeros=z0['constant_zero']*z1['constant_zero'],original_states=z0['states'],edited_states=z1['states'],
                example=example))
        assert len(pairs)==288 and len(groups0)==1520
        proof=dict(batch=h,seed=s,archive=sha(file.read_bytes()),entries=len(seq),request=sha(ask),counts=sha(reply),
                   masks=sha(state_ids),words=20200*len(seq),extra=sum(x['extra']for x in mapping),
                   inst=sum(x['inst']for x in mapping),registered_steps=all_out,integers=step//112)
        return groups0,pairs,proof,reply

def compare(h,allrows,proof):
    # Check the narrower original analysis without revising its bounds.
    established={(r['seed'],r['budget'],r['method'],r['context'],r['domain']):r
        for r in load(ROOT/'review/coverage'/h/'local.csv')}
    with gzip.open(ROOT/'review/domain/original'/h/'integers.csv.gz','rt') as fp:
        math={(r['seed'],r['budget'],r['method'],r['context'],r['domain']):r for r in csv.DictReader(fp)if r['width']=='64'}
    matched=0;bounds=0
    for r in allrows:
        if r['kind']!='final':continue
        key=(str(r['seed']),r['budget'],r['method'],r['context'],r['domain'])
        f=established[key];assert f['checkpoint']==r['ck']
        assert f['status']=='partial' or (f['status']=='complete')==bool(r['perfect'])
        matched+=1
        if key in math:
            a=math[key];assert int(a['total'])==r['total64']
            assert int(a['good'])<=r['good64']<=int(a['good'])+int(a['unresolved'])
            bounds+=1
    assert matched==320*len(proof) and bounds==88*len(proof)

def all_cases(phase,dest,where):
    verify_sources()
    for h in groups(phase):
        (dest/h).mkdir(parents=True,exist_ok=True)
        v=[];episodes=[];receipts=[]
        for _,s,path in list_seeds(h):
            clock=time.monotonic()
            q,p,proof,out=track(h,s,path,where)
            assert len(out)==proof['integers']*112
            gzwrite(dest/h/(str(s)+'.bin.gz'),out)
            v.extend(q);episodes.extend(p);receipts.append(proof)
            print(h,s,len(q),len(p),proof['extra'],round(time.monotonic()-clock,1),flush=True)
        compare(h,v,receipts)
        assert len(receipts)==len(SEEDS[h]) and len(episodes)==288*len(receipts)
        for key,data in [('observed',v),('pairs',episodes),('proof',receipts)]:table(dest/h/(key+'.csv'),data)
        print(h,'checked',sum(q['integers']for q in receipts),'exact counts',sum(q['registered_steps']for q in receipts),'columns',flush=True)
if __name__=='__main__':all_cases(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
