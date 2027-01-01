"""Small static browser of every measured suffix step. No interpolation or online inference."""
from publication import *
from math import isfinite

def small(x):
    assert isfinite(x)
    return float(format(x,'.7g'))

def person(h,s):
    z,_,get=read_track(ROOT/'review/timeline'/h/f'{s}.zip')
    local,_,prev=read_track(ROOT/'review/local'/h/f'{s}.zip')
    with z,local:
        csv0=lambda k:list(csv.DictReader(io.StringIO(get(k+'.csv').decode())))
        info=json.loads(prev('codec.json'))
        glyph=info['glyph']
        snap=json.loads(get('math/identities.json'))
        n=snap['steps']
        data=get('math/dense/stream.bin')
        assert len(data)==(n+1)*2000
        obs=csv0('observations');hist=csv0('examples')
        p=iter(get('math/dense/ports.jsonl').splitlines())
        assert len(obs)==n+1 and len(hist)==2*len(obs)
        shown=[63,36]
        turns={int(x['index']):x for x in csv0('stability') if int(x['index']) in shown}
        panels={i:[]for i in shown}
        scores=[];firsts=[]
        for tick,entry in enumerate(obs):
            assert int(entry['tick'])==tick
            hits=int(entry['correct']);scores.append(hits)
            firsts.append(int(entry['drop'])-int(entry['fix']))
            if tick:assert firsts[-1]==scores[-2]-scores[-1]
            for j,k in enumerate(reversed(shown)):
                tru=hist[2*tick+j]
                note=json.loads(next(p))
                assert note['id']==k==int(tru['index']) and tick==int(tru['tick'])==note['tick']
                offset=2000*tick+4*k
                low,c1,high,c2=data[offset:offset+4]
                assert [low,c1]==note['response']
                a,b=divmod(k,10)
                assert note['input']==[info['cue'][0],info['left'][a],info['right'][b],0]
                assert c1 in [0,1]and c2 in [0,1]
                left,right=note['scores']
                assert left[low]==max(a for a in left if a is not None)
                assert right[c1]==max(right[:2])
                alt=max((v,t)for t,v in enumerate(left)if v is not None and t!=low)
                diff=left[glyph[9]]-max(v for t,v in enumerate(left)if v is not None and t!=glyph[9])
                assert diff==float(tru['true_advantage'])
                pred=10*glyph.index(high)+glyph.index(low)
                assert f"{pred:02}"==tru['shown'] and int(tru['issued'])==c1
                panels[k].append([pred,c1,c2,small(diff),small(right[0]),small(right[1]),
                                 glyph.index(alt[1]),small(left[low]),small(alt[0])])
        assert next(p,None)is None
        paired=[]
        for j in shown:
            a,b=divmod(j,10);table0=panels[j]
            good=[v[0]==9 for v in table0]
            changes=[i for i in range(1,len(good))if good[i]!=good[i-1]]
            assert len(changes)==int(turns[j]['turns']) and sum(good)==int(turns[j]['steps_right'])
            paired.append(dict(a=a,b=b,hold=[a,b]in info['held'],codes=[info['cue'][0],info['left'][a],info['right'][b]],
                logs=table0,hits=sum(good),changes=changes))
        graph=[x for x in csv0('trace')if x['task']=='math']
        assert len(graph)==9
        markers=[]
        for i,r in enumerate(graph):
            j=int(r['tick'])
            assert j==snap['frames'][i]['tick']and j==i*n//8
            hits=[round(float(r[q])*den) for q,den in zip(['L','X','R','CL'],[144,160,160,144])]
            markers.append([j,*hits])
        return dict(h=h,seed=str(s),n=n,steps=scores,panels=paired,glyph=glyph,markers=markers)

def run(phase,out):
    arr=[person(h,s)for h in groups(phase)for s in SEEDS[h]]
    data=dump(arr).decode('ascii')
    tpl=(ROOT/'review/stability.template').read_text()
    assert '</'not in data and tpl.count('/*SERIES*/')==1
    textfile(out/'stability.html',tpl.replace('/*SERIES*/',data))
    print(len(arr),'individuals',sum(r['n']+1 for r in arr),'network states',len(data),'data bytes')
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
