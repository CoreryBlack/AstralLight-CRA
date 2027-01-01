"""A self-contained view of the paired exact counts and native shortest witnesses."""
from after import *
from sets import NAMES
def collect(phase):
    pool={};series=[];items=[];widths=[1,2,4,8,16,32,64]
    def index(data):
        assert len(data)==64 and min(data)>=0
        key=tuple(data[i-1] for i in widths)
        if key not in pool:
            pool[key]=len(series)
            series.append(list(map(str,key)))
        return pool[key]
    def words(blob,stride,offset):
        return tuple(int.from_bytes(blob[i:i+56],'little') for i in range(offset,len(blob),stride))
    for h in groups(phase):
        examples=blocks(rows('sets',h,'witness.csv'),['seed','pair','context','domain'])
        book=blocks(rows('sets',h,'outcomes.csv'),['seed'])
        detail=blocks(rows('sets',h,'detail.csv'),['seed'])
        a=blocks(rows('ranges',h,'observed.csv'),['seed'])
        for seed in SEEDS[h]:
            s=str(seed)
            src=gzip.decompress((REVIEW/'ranges'/h/f'{s}.bin.gz').read_bytes())
            ix={}
            for j,r in enumerate(a[s,]):
                key=r['key'],r['context'],r['domain']
                ix[key]=j
            @lru_cache(None)
            def single(name,c,d):
                j=ix[name,c,d]
                buf=src[j*7168:(j+1)*7168]
                return words(buf,112,0),words(buf,112,56)
            z,_,read=read_track(REVIEW/'sets'/h/f'{s}.zip')
            with z:
                both=gzip.decompress(read('intersection.gz'))
            pairs=[]
            for j,r in enumerate(book[s,]):
                assert j==int(r['pair'])
                out=dict(t=r['task'],k=r['kind'],b=r['budget'],m=compact(r['other']) if r['kind']=='peer'else '反转一次选择',
                         n=int(r['round'])+1,i=int(r['step']),rev=int(r['revised']),pick=int(r['chosen']),where={})
                for k in ('R_gain','R_loss','CL_gain','CL_loss','diff'):
                    if r.get(k):out[k]=float(r[k])
                for o in range(j*4,4*j+4):
                    d=detail[s,][o];c=d['context'];dom=d['domain']
                    assert r['pair']==d['pair']and d['left']==r['left']and d['right']==r['right']
                    la,den=single(r['left'],c,dom);lb,den2=single(r['right'],c,dom)
                    intersection=words(both[o*3584:(o+1)*3584],56,0)
                    ax=[x-y for x,y in zip(la,intersection)]
                    bx=[x-y for x,y in zip(lb,intersection)]
                    assert den==den2 and min(q-x-y-z for q,x,y,z in zip(den,intersection,ax,bx))>=0
                    assert (intersection[-1],ax[-1],bx[-1],den[-1])==tuple(int(d[k])for k in ('both64','gain64','loss64','total64'))
                    proofs={}
                    for w in examples[s,r['pair'],c,dom]:
                        proofs[w['side']]=[w[k]for k in ['l','r','truth','a','b','a_states','b_states']]
                    for side,values in [('gain',ax),('loss',bx)]:
                        if any(values):assert len(proofs[side][0])==next(n for n,k in enumerate(values,1) if k)
                        else:assert side not in proofs
                    out['where'][c+'_'+dom]=[int(d['c']),index(den),index(intersection),index(ax),index(bx),proofs]
                pairs.append(out)
            assert len(pairs)==120
            items.append(dict(seed=s,batch=h,pairs=pairs))
            single.cache_clear()
    return dict(series=series,people=items,widths=widths)
def page(phase,dest):
    db=collect(phase)
    key=ROOT/'review/sets.template'
    raw=key.read_text()
    assert raw.count('/*MEASURES*/')==1
    encoded=dump(db).decode()
    assert '<'not in encoded and 'http:'not in encoded
    output=Path(dest)/'sets.html'
    textfile(output,raw.replace('/*MEASURES*/',encoded))
    print(phase,len(db['series']),'distinct series',len(db['people']),'seeds',output.stat().st_size,'bytes')
if __name__=='__main__':page(sys.argv[1],sys.argv[2])
