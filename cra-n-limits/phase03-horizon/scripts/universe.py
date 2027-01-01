"""Post hoc combinatorial readout. Join only completed inference packets. No learning imports."""
from publication import *
from first_error import MODELS,exams
from guard import World
from itertools import product
from contextlib import ExitStack
import gzip
ENGINE_COUNT=ROOT/'review/count-legal'
def header(v,q):
    x=v.k
    return (bytes(x['left']+x['right']+x['cue']+x['glyph'])+
      bytes(int((a,b)in v.ban)for a,b in product(range(10),repeat=2))+
      len(q).to_bytes(4,'little')+q)
def engine(mode,payload):
    p=sp.run([ENGINE_COUNT,mode],input=payload,capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr[-880:].decode())
    return p.stdout
def codes(v,blob):
    # Reference states here come from independent item-by-item traces,
    # not the calculation implemented in the Rust counter.
    ref=[{},{}];obs=[{},{}];at=0
    for _,op,steps in v.truth:
        prior=0
        for a,b,u,t,f in steps:
            out,next0=blob[at:at+2];at+=2
            pair=(a,b)
            word=(v.k['glyph'].index(out),next0)
            assert ref[op].setdefault((u,pair),(t,f))==(t,f)
            assert obs[op].setdefault((prior,pair),word)==word
            prior=next0
    assert at==len(blob)and all(len(r)==200 for r in ref)
    return ref,obs
def multiply(v,p):
    result=Counter()
    for k,count in v.items():
        for dest,k0 in p[k].items():result[dest]+=count*k0
    return result
def expand(truth,edges,domain):
    honest={};estimate={}
    for reference in range(2):
        honest[reference]=Counter(truth[reference,x][1]for x in domain)
        for hidden in [None,0,1]:
            row=Counter()
            for x in domain:
                y,z=truth[reference,x]
                real=edges.get((hidden,x))
                if real is None:row[z,None]+=1
                elif real[0]==y:row[z,real[1]]+=1
            estimate[reference,hidden]=row
    den={0:1};n={(0,0):1}
    for length in range(1,65):
        den=multiply(den,honest);n=multiply(n,estimate)
        assert sum(den.values())==len(domain)**length
        assert sum(n.values())<=sum(den.values())
        if len(domain)==100:
            m=10**length;assert den[0]==m*(m+1)//2
        yield n[0,0]+n[0,1],n[0,None],den[0]

def validate_answers(w,views,source,meta):
    first=[];bins=[]
    for target,kind,length,items,v in views:
        outcomes=source(kind);assert len(outcomes)==length
        misses=0;boundary=0;unknown=0;positions=0;pairs=set()
        for q,off,c,tr in items:
            prev=0;bad=None
            for j,(a,b,prior,y,_)in enumerate(tr):
                u,v2=outcomes[off+2*j:off+2*j+2]
                result=v.k['glyph'].index(u)
                there=w[c].get((prev,(a,b)))
                if there is not None:assert there==(result,v2)
                else:unknown+=1
                if bad is None and result!=y:
                    bad=dict(**meta,test=target,index=q,op='+-'[c],width=len(tr),column=j,
                      a=a,b=b,reference_state=prior,actual_state=prev,gold=y,observed=result,
                      edge09=int({result,y}=={0,9}),edge_seen=int(there is not None))
                    first.append(bad)
                    misses+=1;boundary+=bad['edge09']
                    pairs.add((c,a,b,prev,prior))
                prev=v2;positions+=1
        bins.append(dict(**meta,test=target,total=len(items),wrong=misses,edge09=boundary,
           steps=positions,unfamiliar=unknown,edges=len(pairs)))
    return first,bins

def suffix(h,s,v,info):
    x,_,get=read_track(ROOT/'review/timeline'/h/f'{s}.zip')
    with x:
        stream=get('math/dense/stream.bin')
        n=json.loads(get('proof.json'))['dense']
        scores=list(csv.DictReader(io.StringIO(get('observations.csv').decode())))
        assert n==len(scores)and len(stream)==n*2000
        packet=header(v,get('prompts/local'))+stream
        flags=engine('suffix',packet)
    assert len(flags)==2*n
    full=[];ways=[]
    for j,rec in enumerate(scores):
        a,b=flags[2*j:2*j+2]
        assert max(a,b)<=2
        known=1 in [a,b]
        assert not known or int(rec['correct'])<400
        assert (a or b)or int(rec['correct'])==400
        full.append(int(not (a or b)))
        ways.append(dict(batch=h,seed=s,tick=j,correct=int(rec['correct']),add=a,sub=b,full=full[-1],unknown=int(not known and 2 in [a,b])))
    assert full[-1]==int(info['all'])
    lost=[i for i in range(1,n)if full[i]<full[i-1]]
    lastbad=max([i for i,x in enumerate(full) if not x],default=-1)
    record=dict(batch=h,seed=s,n=n,yes=sum(full),not_covered=sum(w['unknown']for w in ways),
            first=full.index(1) if any(full)else -1,initial=full[0],final=full[-1],
            last_run=n-1-lastbad,drop=len(lost),first_lost=lost[0]if lost else -1,last_lost=lost[-1]if lost else -1,
            held=info['held'],packet=sha(packet),reply=sha(flags))
    return record,ways

def audit(phase,mode,dest):
    verify_sources()
    for h in groups(phase):
        remeter=mode=='meter';plan=['K']if remeter else ['K','F']
        prev={(r['seed'],r['budget'],r['method'],r['domain'],r['context']):r['status']
          for r in load(ROOT/'review/coverage'/h/'local.csv')if r['task']=='math'}
        original={(r['seed'],r['budget'],r['method'],r['test']):r for r in load(ROOT/'review/first'/h/'by_seed.csv')}
        if remeter:
            cost={(r['seed'],r['method']):r for r in load(ROOT/'review/remeter'/h/'individual.csv')if r['task']=='math'}
        stats=[];counts=[];firsts=[];checks=[];stages=[];dense=[];proof=[]
        for _,s,path in list_seeds(h):
            with ExitStack()as ctx:
                file,_,read=read_track(path);ctx.enter_context(file)
                raw=lambda key:read('data/'+key)
                v=World(s,'first',raw)
                if remeter:
                    extra=ROOT/'review/remeter'/h/str(s)/'math.zip'
                    z,_,meters=read_track(extra);ctx.enter_context(z)
                    assert cost[str(s),primary('math')]['sha256']==sha(extra.read_bytes())
                def at(b,m,name):
                    if remeter:return meters(f'jobs/{s}/K-{m}/prediction/{name}')
                    return read(f'readout/{b}-{m}/final/{name}')
                pool=[(b,label('math',u))for b in plan for u in MODELS]
                queries=list(exams(h,s,read))
                request=header(v,raw('first/challenge'))+b''.join(at(b,m,'graph')for b,m in pool)
                output=engine('exact',request)
                lines=iter(output.splitlines())
                for b,m in pool:
                    anchor=dict(batch=h,seed=s,budget=b,method=m)
                    gt,obs=codes(v,at(b,m,'graph'))
                    starts,sizes=validate_answers(obs,queries,lambda name:at(b,m,name),anchor)
                    firsts.extend(starts);checks.extend(sizes)
                    for r in sizes:
                        if remeter:
                            assert abs(1.-r['wrong']/r['total']-float(cost[str(s),m]['second_'+r['test']]))<1e-12
                        else:
                            first=original[str(s),b,m,r['test']]
                            assert [int(first[k])for k in ('wrong','edge09')]==[r['wrong'],r['edge09']]
                    matrix={}
                    for c,kind in enumerate(['add','sub']):
                        for domain,pairs in [('all',set(product(range(10),repeat=2))),('held',v.ban)]:
                            values=[]
                            for length,(good,unknown,total) in enumerate(expand(gt[c],obs[c],pairs),1):
                                exact=tuple(map(int,next(lines).split()))
                                assert exact==(good,unknown,total)
                                assert total>0 and good+unknown<=total
                                row=dict(**anchor,context=kind,domain=domain,width=length,
                                     good=good,unresolved=unknown,total=total,low=good/total,high=(good+unknown)/total)
                                counts.append(row);values.append(row)
                            matrix[domain,kind]=values
                            if not remeter:
                                status=prev[str(s),b,m,domain,kind]
                                if status=='complete':assert all(q['good']==q['total']for q in values)
                                if status=='mismatch':assert any(q['good']+q['unresolved']<q['total']for q in values)
                    proof0={}
                    for domain in ['all','held']:
                        fractions=list(zip(matrix[domain,'add'],matrix[domain,'sub']))
                        proof0[domain]=int(all(all(z['good']==z['total']for z in pair)for pair in fractions))
                        for a,u in fractions:
                            stats.append(dict(**anchor,domain=domain,width=a['width'],perfect=int(a['good']==a['total']and u['good']==u['total']),
                                 unknown=int(a['unresolved']+u['unresolved']>0),lo=(a['low']+u['low'])/2,hi=(a['high']+u['high'])/2))
                    if not remeter and m==primary('math') and b=='K':
                        receipt,steps=suffix(h,s,v,proof0)
                        stages.append(receipt);dense.extend(steps)
                assert next(lines,None)is None
                proof.append(dict(batch=h,seed=s,methods=len(pool),request=sha(request),response=sha(output),
                    checked=len(pool)*256,origin=sha((extra if remeter else path).read_bytes())))
        path=dest/mode/h
        summary=[]
        for (b,m,domain,n),g in blocks(stats,['budget','method','domain','width']).items():
            assert len(g)==len(SEEDS[h])
            summary.append(dict(batch=h,budget=b,method=m,domain=domain,width=n,n=len(g),perfect=sum(r['perfect'] for r in g),uncertain=sum(r['unknown']for r in g),lower=mean(r['lo']for r in g),upper=mean(r['hi']for r in g)))
        for k,v0 in dict(coverage=summary,profiles=stats,by_seed=checks,first=firsts,proof=proof).items():table(path/(k+'.csv'),v0)
        table(path/'integers.csv.gz',counts)
        if not remeter:
            table(path/'streaks.csv',stages);table(path/'states.csv.gz',dense)
        print(mode,h,len(counts),'exact integer checks',sum(v['unresolved']>0 for v in counts),'partial bounds',
              len(firsts),'errors',sum(r['unfamiliar']for r in checks),'unknown steps',len(dense),'suffix states')
if __name__=='__main__':
    mode,phase,dest=sys.argv[1:4]
    assert mode in ('original','meter')
    audit(phase,mode,Path(dest))
