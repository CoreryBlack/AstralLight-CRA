"""Independent checks on sealed predictions. Pure Python replay of the task,
with a second Rust check of position and internal-state masks."""
from data import *
from ledger import *
from statistics import mean
from itertools import chain

MATH=('H3','Legal3','L','Mixed','LegalLong')
def u32(k):return struct.pack('<I',k)
def blob(x):return u32(len(x))+x
def verify_packet(z,mapping,read):
    keys=set(z.namelist())
    assert len(keys)==len(z.namelist()) and keys=={'INDEX.json'}|{'b/'+x[0] for x in mapping.values()}
    assert all(len(read(k))==mapping[k][1]for k in mapping)
def event_rows(x):
    i=0
    while i<len(x):
        n=x[i];i+=1
        assert n in (5,6,7,9,13,21,37)
        for _ in range(16):
            yield x[i:i+n]
            i+=n
    assert i==len(x)
def target(seq,alphabet,held):
    assert len(seq)>=5 and seq[0]!=seq[2] and seq[-1] in seq[0:4:2]
    assert set(seq[0:4:2])==set(alphabet[10:12])
    assert set(seq[4:-1])<=set(alphabet[12:])
    assert tuple(sorted((alphabet.index(seq[1]),alphabet.index(seq[3])))) in held
    return seq[1 if seq[0]==seq[-1] else 3]
def check_data(s,d):
    world=World(s,'first',d)
    assert len(world.questions)==736 and world.steps==7472
    assert Counter(g for g,c,x in world.truth)==Counter(dict(enumerate([88,312,144,96,96])))
    for name0 in ['shuffled','bound']:
        get=lambda f:d(name0+'/'+f)
        assert all(get(k)==b for k,b in data(s,name0=='bound').items())
        a=json.loads(get('design'));code=a['code']
        assert sorted(code)==list(range(15))
        train=set(map(tuple,a['train']));held=set(map(tuple,a['exam']))
        assert not(train&held) and len(train)==32 and len(held)==8
        seq=list(event_rows(get('x')))
        assert len(seq)==512 and set(map(len,seq))=={5,6}
        assert get('y')==bytes(target(row,code,train)for row in seq)
        seq=list(event_rows(get('challenge')))
        assert len(seq)==448 and get('answer')==bytes(target(row,code,held) for row in seq)
        for j,(l,r) in enumerate(zip(seq[::2],seq[1::2])):
            assert l[:-1]==r[:-1] and l[-1]!=r[-1] and len(l)==DELAY[j//32]+5
    assert sorted(code[:10])==list(range(10))
    index=json.loads(d('bound/index'))
    assert index==[i for i,(g,_,_)in enumerate(world.truth)if g in (0,2)]
    x=d('bound/compose');i=0;rows=0
    for j in index:
        cue,frames=world.questions[j]
        c,n,k=x[i:i+3];i+=3
        assert c==cue and n==len(frames)and k==37
        for expected in chain.from_iterable(frames):
            query=x[i:i+k];i+=k
            assert target(query,code,held)==expected
            rows+=1
    assert i==len(x)and rows==5904
    return world,index
def gold(v,j):return bytes(v.k['glyph'][u[3]]for u in v.truth[j][2])
def mask_bits(actual,goal):
    assert len(actual)==len(goal)
    return sum(1<<u for u,(x,y)in enumerate(zip(actual,goal))if x!=y)
def bits(mask):return bin(mask).count('1')
def stats(total,correct):return {k:correct[k]/n for k,n in total.items()}
def counts():
    total,correct=Counter(),Counter()
    def add(k,x,n=1):
        total[k]+=n
        correct[k]+=x
    return total,correct,add
def graph_scores(v,raw,probes=None,errors=None):
    total,correct,add=counts()
    assert len(raw)==2*v.steps and max(raw[::2])<10
    digits=raw[::2];at=0
    for j,(g,c,x) in enumerate(v.truth):
        n=len(x);y=digits[at:at+n];at+=n
        mask=mask_bits(y,gold(v,j));hits=n-bits(mask);ok=not mask
        tag=MATH[g]
        add(tag,ok);add(tag+'_digits',hits,n)
        if g in (0,2):
            add(tag+('_sub' if c else '_add'),ok)
            if g==2:add('L'+str(n),ok)
        if probes is not None:
            wins,miss,states,prev,token,after,hit,whole,good=struct.unpack_from('<8BI',probes,j*12)
            assert good==((1<<n)-1)^mask and hits==wins
            assert miss==((mask&-mask).bit_length()-1 if mask else n)
            assert states<=n
            if g in (0,1):
                add('local_output',hit);add('local_state_and_output',whole)
                if not g:
                    add('held_digit',hit);add('held_digit_state',whole)
            if g==2:
                add('L_state',states,n)
                if mask:
                    add('L_first_at_0',miss==0)
                    add('L_first_at_1',miss==1)
        if errors is not None and mask:errors.append((0,j,mask,0))
    assert at==v.steps
    return stats(total,correct)
def memory_scores(y,expected,errors=None):
    assert len(y)==len(expected)==448 and max(y)<15
    total,correct,add=counts()
    for j,(x,z)in enumerate(zip(chunks(y,2),chunks(expected,2))):
        delay=DELAY[j//32];good=x==z
        add('R'+str(delay),good)
        add('Near' if delay<=1 else 'R',good)
        if delay>=2:
            add('R_one',sum(a==b for a,b in zip(x,z)),2)
            add('R_same',x[0]==x[1])
        if not good and errors is not None:errors.append((1,j,mask_bits(x,z),0))
    return stats(total,correct)
def composition_scores(v,index,y,mathout,errors=None):
    total,correct,add=counts()
    sizes=[len(x)for g,c,x in v.truth]
    offsets=[0]
    for n in sizes:offsets.append(offsets[-1]+2*n)
    i=0
    for j in index:
        g,c,x=v.truth[j];n=len(x)
        tokens=y[i:i+2*n];answer=y[i+2*n:i+4*n];i+=4*n
        assert len(tokens)==2*n and max(tokens)<15
        prior=bytes(chain.from_iterable(v.questions[j][1]))
        a=mask_bits(tokens,prior);b=mask_bits(answer[::2],gold(v,j))
        if max(tokens)>=10:assert set(answer)=={255}
        else:assert max(answer[::2])<10
        plain=mathout[offsets[j]:offsets[j+1]]
        if not a:assert answer==plain,('different graph for recalled and direct input',j)
        valid=not mask_bits(plain[::2],gold(v,j))
        key='CH'if g==0 else 'CL'
        add(key,not(a or b));add(key+'_answer',not b);add(key+'_all_read',not a)
        add(key+'_operand',2*n-bits(a),2*n)
        add(key+'_invalid',max(tokens)>=10)
        add(key+'_miss_read_only',bool(a)and valid)
        add(key+'_miss_math_only',not a and not valid)
        add(key+'_miss_both',bool(a)and not valid)
        add(key+'_cancel',bool(a)and not b)
        add(key+('_sub'if c else '_add'),not(a or b))
        if g==2:
            add('CL'+str(n),not(a or b));add('CL_read'+str(n),not a)
        if (a or b)and errors is not None:errors.append((2,j,b,a))
    assert i==len(y)
    assert total['CH']==88 and total['CL']==144
    return stats(total,correct)

import math
def rust_positions(v,oracle,runs):
    b=bytearray(u32(1)+bytes(v.k['glyph'])+blob(oracle)+u32(len(runs)))
    for y,alias,reset in runs:
        assert len(alias)==20
        b.extend(bytes([reset])+alias+blob(y))
    p=sp.run([str(ENGINE/'score')],input=b,capture_output=True,check=True)
    assert len(p.stdout)==len(runs)*12*736
    return list(chunks(p.stdout,12*736))
def verify_trace(f,get,item,seed):
    k,a,core,method,g=item
    assert f['seed']==initialization(seed,'first')and f['forced']is None
    assert tuple(f[x]for x in ('budget','arm','family','plan'))==item[:4]
    assert all(hash_==sha(get(file))for hash_,file in [(f['loss'],'loss'),(f['audit'],'audit')])
    peak=f['rss'];assert peak<=C['peak_rss']
    cap=C['K']*(1 if method in ['Graph','Recall'] else 2)
    if k=='K':assert cap*98//100<=f['cost']['inst']<=cap
    else:assert set(f['steps'])=={2048}
    curve=list(struct.iter_unpack('<9Q',get('audit')))
    assert curve and len(get('loss'))==40*sum(f['steps'])
    assert curve[0][4]>f['setup'] and curve[-1][4]<=f['cost']['inst']
    assert all(i[4]<j[4]for i,j in zip(curve,curve[1:]))
    assert len(f['steps'])==len(f['stages'])
    losses=list(struct.iter_unpack('<5d',get('loss')))
    assert all(math.isfinite(z) for t in losses for z in t)
    stats_curve=[]
    offset=0
    for jj,(stage,n) in enumerate(zip(f['stages'],f['steps'])):
        name0=stage['name']
        ck=get(name0+'.ckpt');state=get(name0+'.state')
        assert sha(ck)==stage['deploy']and sha(state)==stage['optimizer']
        assert stage['bytes']==len(ck)<=C['deployment']
        assert stage['active']==len(ck)+len(state)+f['support']-(2400 if name0=='mid'and method in ('Trace','NoTrace')else 0) <= C['state']
        ns,ng,nc=stage['sizes']
        assert ns==2175 and ns+ng+nc+f['archive_scalars']<=8478
        rows=[r for r in curve if r[0]==jj]
        assert rows[-1][1:4]==(n,stage['nt'],stage['nr']) and rows[-1][4]<=stage['inst']
        assert all(b[1]-a[1] in (1,16)for a,b in zip(rows,rows[1:]))
        batch=losses[offset:offset+n];offset+=n
        assert sum(t[4]<0 for t in batch)==stage['clashes']
        assert all(abs(sum(v)/n-z)<1e-12 for v,z in zip(zip(*batch),stage['means']))
        for u in range(0,n,128):
            part=batch[u:u+128]
            end=u+len(part)
            paid=next(r[4]for r in rows if r[1]>=end)
            stats_curve.append([jj,end,paid,*[mean(col)for col in zip(*part)]])
    last=f['stages'][-1]
    if method in ('GR','Trace','NoTrace'):
        assert f['stages'][0]['read']==last['read']and f['stages'][0]['weights']!=last['weights']
    if method=='Frozen':assert f['stages'][0]['weights']==last['weights']
    if method in ('Mean','Balance'):assert last['updates']==last['nt']==last['nr']
    if method in ('Alt','GR','RG','Trace','NoTrace'):assert last['updates']==last['nt']+last['nr']
    return stats_curve


