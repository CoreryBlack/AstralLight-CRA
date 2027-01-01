"""Post hoc. Relate the first incorrect column in L and X to an observed local trace."""
from publication import *
from guard import World,real
MODELS=(MAIN,*MIRROR,*PEERS)
def exams(h,s,get):
    raw=lambda k:get('data/'+k)
    v=World(s,'first',raw)
    off=0;rows=[]
    for j,(tag,c,x)in enumerate(v.truth):
        if tag==2:rows.append((j,off,c,x))
        off+=2*len(x)
    assert len(rows)==144
    yield 'L','graph',off,rows,v
    buf=raw('extension/q');labels=raw('extension/target')
    off=0;rows=[];j=0
    while buf:
        n,ctx=buf[:2];pairs=tuple(struct.iter_unpack('BB',buf[2:2+2*n]));buf=buf[2+2*n:]
        c,x=real('first',v.k,(ctx,pairs))
        assert bytes(v.k['glyph'][r[3]] for r in x)==labels[off//2:off//2+n]
        assert all(r[:2] in v.ban for r in x)
        rows.append((j,off,c,x));j+=1;off+=2*n
    assert j==160 and off==2*len(labels)
    yield 'X','far',off,rows,v
def examine(h,s,path):
    z,_,get=read_track(path)
    u,_,read=read_track(ROOT/'review/local'/h/f'{s}.zip')
    with z,u:
        for k in ['left','right','glyph','cue']:
            assert json.loads(read('codec.json'))[k]==json.loads(get('data/first/private.json'))[k]
        scores={(r['budget'],r['method']):r for r in load(ROOT/'evidence'/h/str(s)/'scores.csv') if r['mode']=='final'}
        blocks0=list(exams(h,s,get))
        stats=[];mistakes=[]
        for b in C['budgets']:
            for name in MODELS:
                model=label('math',name);key=b+'-'+model
                probe=read(key+'/final/graph')
                prefix=get('readout/'+key+'/final/graph')
                assert probe[:-2000]==prefix
                local=probe[-2000:]
                for test,part,n,rows,v in blocks0:
                    pred=get('readout/'+key+'/final/'+part);assert len(pred)==n
                    overview=dict(batch=h,seed=s,budget=b,method=model,test=test)
                    result=[];glyph=v.k['glyph']
                    for num,offset,c,x in rows:
                        before=0
                        for index,(a,b0,prior,truth,_)in enumerate(x):
                            y,p=pred[offset+2*index:offset+2*index+2]
                            actual=glyph.index(y)
                            if truth!=actual:
                                assert (a,b0) in v.ban
                                group=c*2+prior
                                probe_at=[0,400,1000,1400][group]+(4+2*prior)*(10*a+b0)
                                probe_in=local[probe_at+1]if prior else 0
                                step=probe_at+2*prior
                                t,st=local[step:step+2]
                                same=probe_in==before
                                if same:assert (t,st)==(y,p)
                                rec=dict(overview,item=num,width=len(x),column=index,op='+-'[c],left=a,right=b0,
                                    expected_prior=prior,target=truth,observed=actual,carry_in=before,carry_out=p,
                                    probe=100*group+10*a+b0,probe_in=probe_in,probe_out=glyph.index(t),probe_next=st,
                                    match=int(same),edge09=int({truth,actual}=={0,9}))
                                result.append(rec)
                                break
                            before=p
                    assert abs(float(scores[b,model][test])-(1-len(result)/len(rows)))<1.e-10
                    stats.append(dict(overview,count=len(rows),wrong=len(result),match=sum(a['match']for a in result),
                        edge09=sum(a['edge09']for a in result),hit0=sum(a['column']==0 for a in result),
                        local_codes=len({a['probe']for a in result if a['match']})))
                    mistakes+=result
        return stats,mistakes
def run(phase,dest):
    verify_sources()
    for h in groups(phase):
        summary=[];errors=[]
        for _,s,path in list_seeds(h):
            a,b=examine(h,s,path)
            summary+=a;errors+=b
        assert len(summary)==len(SEEDS[h])*2*len(MODELS)*2
        table(dest/h/'by_seed.csv',summary);table(dest/h/'first.csv.gz',errors)
        print(h,len(summary),'counts',len(errors),'incorrect answers checked')
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
