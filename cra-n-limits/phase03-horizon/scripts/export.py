"""Export the first registered subject of a batch. Verify with a separate UI process.
The demo receives tensors and a display codec. The comparison is outside the model."""
from panel import *
from collections import defaultdict
from legacy import table
EXE=ROOT/'demo/cra-horizon-demo'
def packets(raw):
    i=0
    while i<len(raw):
        n,c=raw[i:i+2];i+=2
        assert 1<=n<=64 and c<2
        yield dict(kind='frames',cue=c,frames=[list(v)for v in chunks(raw[i:i+2*n],2)])
        i+=2*n
    assert i==len(raw)
def sensor(raw):
    i=0
    while i<len(raw):
        n=raw[i];i+=1
        assert 1<=n<=64
        yield dict(kind='read',streams=[list(v)for v in chunks(raw[i:i+16*n],n)])
        i+=16*n
    assert i==len(raw)
def compose(raw):
    i=0
    while i<len(raw):
        c,n,l=raw[i:i+3];i+=3
        yield dict(kind='bound',cue=c,streams=[list(r)for r in chunks(raw[i:i+n*2*l],l)])
        i+=2*n*l
    assert i==len(raw)
def lines(rows):
    return b''.join(dump(x)+b'\n'for x in rows)
def invoke(folder,rows):
    p=sp.run([EXE,folder],input=lines(rows),capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr[-512:])
    answer=list(map(json.loads,p.stdout.splitlines()))
    assert len(rows)==len(answer)
    return answer
def direct(codec,q):
    string=lambda j,k:''.join(str(codec[k].index(f[j]))for f in reversed(q['frames']))
    return dict(kind='calculate',left=string(0,'left'),right=string(1,'right'),op='+-'[codec['cue'].index(q['cue'])])
def flatten(rows):
    return bytes(z for r in rows for z in r)
def export(s,source,folder,b,m,read):
    taskname=task(m);entry='jobs/'+jobname(b,m)+'/';rpath='readout/'+jobname(b,m)+'/final/'
    state=read(entry+'final.ckpt');out=json.loads(read(rpath+'run.json'))
    assert out['checkpoint']==sha(state) and out['probe']=='normal'
    math=taskname=='math'
    get=lambda k:read('data/'+k)
    v=json.loads(get('first/private.json'))
    codec={k:v[k] for k in ['cue','left','right','glyph']}
    codec.update(checkpoint=sha(state),shared_alphabet=True,arithmetic_only=math,symbols=json.loads(get('bound/design'))['code'])
    write(folder/'codec.json',dump(codec)+b'\n')
    write(folder/'model.ckpt',state)
    for file in ('final.life','history.json','fit.json'):
        if file=='fit.json' or m not in C['reference']:write(folder/'training'/file,read(entry+file))
    test=defaultdict(list)
    test['graph']=list(packets(get(('first'if math else'alternate')+'/challenge')))
    test['events']=list(sensor(get('bound/challenge')))
    if math:
        test['compound']=list(compose(get('bound/compose')))
        test['far']=list(packets(get('extension/q')))
        test['distant']=list(sensor(get('extension/x')))
    assert set(test)==set(out['output'])
    raw_aliases=test['graph']+(test['far'] if math else[])
    if math:
        test['graph']=[direct(codec,q) for q in test['graph']]
        test['far']=[direct(codec,q) for q in test['far']]
    query=[q for group in test.values()for q in group]
    ans=invoke(folder,query+query[:1])
    assert ans[-1]==ans[0];ans.pop()
    counts={};output_hashes={}
    for key,group in test.items():
        replies=ans[:len(group)];del ans[:len(group)]
        raw=bytearray()
        for q,a in zip(group,replies):
            if q['kind']in ('frames','calculate'):
                pairs=a['glyph_and_state_low_first']
                if q['kind']=='calculate':assert a['display']==''.join(str(codec['glyph'].index(x))for x,_ in reversed(pairs))
                raw.extend(flatten(pairs))
            elif q['kind']=='read':raw.extend(a['raw'])
            else:
                raw.extend(a['read_raw'])
                raw.extend([255]*len(a['read_raw'])if a['result']is None else flatten(a['result']['glyph_and_state_low_first']))
        assert raw==read(rpath+key) and sha(raw)==out['output'][key],(s,b,m,key)
        counts[key]=len(group)*(16 if key in ('events','distant')else 1)
        output_hashes[key]=sha(raw)
    assert not ans
    if math:
        repeat=invoke(folder,raw_aliases)
        assert b''.join(flatten(y['glyph_and_state_low_first'])for y in repeat)==read(rpath+'graph')+read(rpath+'far')
    q1=dict(kind='remember',a=8,b=3,delay=32)
    samples=[q1,test['graph'][0],test['graph'][-1]]
    invalid=[dict(q1,target=1),dict(kind='read',streams=[[15]]),dict(kind='frames',frames=[[3,4]],cue=2),
        dict(q1,delay=60),dict(q1,b=10),dict(kind='frames',frames=[],cue=1)]
    if math:
        delayed=dict(kind='delayed',a=['0018','0007'],b=['0025','0012'],op='+',ask='AB',delay=32)
        samples=[dict(kind='calculate',left='0018',op='+',right='0012'),
                 dict(kind='calculate',left='1000',op='-',right='0001'),q1,delayed,dict(delayed,ask='BA'),
                 test['graph'][0],test['far'][-1]]
        invalid.extend([dict(delayed,ask='AC'),dict(samples[0],answer="0030"),dict(samples[0],right="2")])
    else:
        invalid.append(dict(kind='calculate',left='3',op='+',right='2'))
    write(folder/'questions.jsonl',lines(samples))
    sample_output=invoke(folder,samples)
    write(folder/'output.jsonl',lines(sample_output))
    if math:
        for sel,original in zip(['AB','BA'],sample_output[3:5]):
            v0=codec['symbols'];seq=[]
            for i in reversed(range(4)):
                for k,side in enumerate(('left','right')):
                    prefix=[v0[10],codec[side][int(delayed['a'][k][i])],v0[11],codec[side][int(delayed['b'][k][i])]]
                    words=prefix+[v0[12+(i+k+j)%3] for j in range(32)]+[v0[10+'AB'.index(sel[k])]]
                    seq.append(words)
            x,y=invoke(folder,[dict(kind='read',streams=seq),dict(kind='bound',cue=codec['cue'][0],streams=seq)])
            assert x['raw']==original['read_raw'] and y==original
            if y['result']is not None:
                other=dict(kind='calculate',left=y['read_left'],right=y['read_right'],op='+')
                assert invoke(folder,[other])[0]==y['result']
    for q in invalid:
        proc=sp.run([EXE,folder],input=lines([q]),capture_output=True)
        assert proc.returncode and not proc.stdout
    proof=dict(seed=s,method=m,task=taskname,budget=b,source=source.name,entry=entry+'final.ckpt',sha256=sha(state),
        bytes=len(state),exact=True,repeated=True,negative_tests=len(invalid),**counts)
    write(folder/'proof.json',dump(dict(**proof,outputs=output_hashes,cli=sha(EXE.read_bytes())))+b'\n')
    print(s,m,len(state),sum(counts.values()),'matched',flush=True)
    return proof
def publish(directory,batch):
    s=SEEDS[batch][0]
    source=RAW/batch/(str(s)+'.zip')
    z,idx,read=read_track(source)
    armset=[(t,x,x+primary(t))for t in TASKS for x in ('','Tf','TfPrior')]
    armset.extend([('math','Free','LongContrastFree'),('math','Quick','LongContrastScopeQuick'),
                   ('math','Post','LongContrastScopePost'),('math','Direct','TfLongFlatDirect'),('math','Locked','Locked-Trace')])
    with z,tempfile.TemporaryDirectory(dir=ROOT/'tmp')as box:
        root=Path(box)/'ready'
        rows=[]
        for t,x,m in armset:
            rows.append(export(s,source,root/t/(x or 'CRA'),'K',m,read))
        table(root/'checkpoints.csv',rows)
        assert not directory.exists()
        directory.parent.mkdir(parents=True,exist_ok=True)
        root.rename(directory)
if __name__=='__main__':
    verify_sources()
    for batch in (BATCHES if sys.argv[1]=='all' else [sys.argv[1]]):
        publish(Path(sys.argv[2])/batch,batch)

