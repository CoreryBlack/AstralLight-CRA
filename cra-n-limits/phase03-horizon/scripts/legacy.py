"""Read-only rescoring. The CLI never runs an optimizer. It checks raw decoded symbols
and both time scales of evidence using the sealed score binary and independent Python code."""
from metrics import *
from panel import REF,jobname,jobs,probes
from old_decision import check_life,FIELDS
from collections import defaultdict,Counter

def load(path):
    with Path(path).open(encoding='utf-8')as f:return list(csv.DictReader(f))
def table(path,rows):
    assert rows
    keys=list(dict.fromkeys(k for r in rows for k in r))
    csvwrite(path,keys,[[r.get(k,'')for k in keys]for r in rows])
def verify_evolve(f,get,b,m):
    assert f['budget']==b and f['forced']is None
    assert len(f['rounds'])==len(f['steps'])==8 and f['anchors']==300 and len(get('anchor.bin'))==2408 and int.from_bytes(get('anchor.bin')[:8],'little')==300
    assert f['peak_train_state']==max(r['live'] for r in f['rounds'])<=C['state']
    assert f['rss']<=C['peak_rss'] and sha(get('loss'))==f['loss']
    assert f['counterfactual_steps']==(0 if m=='Plain'else 704)
    paid=f['cost']
    assert paid['inst']==paid['memory']['inst']+paid['graph']['inst']
    assert paid['decisions']==sum(end-start for start,pick,end in paid['parts'])
    assert all(a<b<c for a,b,c in paid['parts'])
    assert f['rounds'][-1]['math']==paid['graph']['inst'] and f['rounds'][-1]['stream']==paid['memory']['inst']
    assert len(paid['parts'])==(0 if m=='Plain' else 8)
    if b=='K':
        for k in ['graph','memory']:assert C['K']*98//100<=paid[k]['inst']<=C['K']
        for r,(ng,nr)in enumerate(f['steps'][:7]):
            assert ng==((224 if r<5 else 384)if m=='Plain'else(48 if r<5 else 208))
            assert nr==208*(r>=4)
    else:
        assert f['age']==f['stream_steps']==2048
        assert all(k==[256-(88 if m!='Plain'else 0),512*(r>=4)] for r,k in enumerate(f['steps']))
    audit=list(struct.iter_unpack('<8Q',get('audit')[8:]))
    assert len(audit)==int.from_bytes(get('audit')[:8],'little')
    losses=struct.unpack('<%dd'%(len(get('loss'))//8),get('loss'))
    assert all(math.isfinite(z)for z in losses)
    offset=0;curve=[]
    for r,point in enumerate(f['rounds']):
        snap=point['snap']
        path='final.ckpt'if r==7 else f'e{r:02}/end.ckpt'
        assert sha(get(path))==snap['deploy'] and len(get(path))==snap['bytes']<=C['deployment']
        assert snap['sizes'][0]==2175 and snap['sizes'][1]<=232 and sum(snap['sizes'][:2])<=2407
        for kind,n in enumerate(f['steps'][r]):
            if kind==1 and r<4:assert n==0;continue
            width=1+4*kind
            rec=[row for row in audit if row[:2]==(r,kind)]
            assert rec[0][2]==0 and rec[-1][2]==n and rec[-1][3]<=point['stream' if kind else 'math']
            assert all(left[3]<right[3] and 0<right[2]-left[2]<=8 for left,right in zip(rec,rec[1:]))
            for j in range(0,n,128):
                end=min(j+128,n)
                instr=next(v[3]for v in rec if v[2]>=end)
                block=losses[offset+width*j:offset+width*end]
                vals=[mean(block[i::width])for i in range(width)]
                curve.append([r,end,instr,*vals])
            offset+=width*n
    assert offset==len(losses)
    middle=json.loads(get('mid.json'))
    assert middle['age']==f['rounds'][4]['snap']['age'] and middle['shape']==f['rounds'][4]['snap']['shape']
    for name,snap in [('final',f['rounds'][-1]['snap']),('mid',middle)]:
        assert sha(get(name+'.ckpt'))==snap['deploy']and sha(get(name+'.state'))==snap['optimizer']
    return curve
def resource(s,b,m,f,records):
    old=not m.endswith('007'); cost=f['cost']
    if old:
        a=f['stages'][-1];active=max(t['active']for t in f['stages'])
        search=f['setup_graph'];cf=f['pre_steps'];ng,nr=a['nt'],a['nr']
        meta=f['archive_scalars']*8;queue=0;anchors=2400 if m.endswith('-Trace') else 0
        total_updates=a['updates']+cf
    else:
        a=f['rounds'][-1]['snap'];active=f['peak_train_state']
        search=cost['decisions'];cf=f['counterfactual_steps'];ng,nr=f['age'],f['stream_steps']
        meta=f['rounds'][-1]['history'];queue=f['pending_bytes'];anchors=2400;total_updates=ng+nr+cf
    n,g,c=a['sizes'];nodes,edges=a['nodes_edges'] or (0,0)
    return dict(seed=s,budget=b,method=m,instructions=cost['inst'],cycles=cost['cycles'],seconds=cost['time_ns']/1e9,
        search=search,search_steps=cf,math_steps=ng,recall_steps=nr,updates=total_updates,
        neural=n+g,base=n,graph=g,centers=c,nodes=nodes,edges=edges,archive_bytes=meta,anchor_bytes=anchors,anchor_file_bytes=(anchors+8 if anchors else 0),
        pending_bytes=queue,deploy_bytes=a['bytes'],active_bytes=active,rss=f['rss'],choices=len(records),swaps=sum(q['chosen']for q in records),
        math_labels=0 if m=='Locked-Recall'else 1024,stream_labels=0 if m=='Locked-Graph'else 512)
