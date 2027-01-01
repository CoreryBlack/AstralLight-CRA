"""Read-only packet and count verification, independent of the report text."""
from publication import *
from metrics import verify_packet
from stability import person
def unique(records):
    index={r['seed']:r for r in records}
    assert len(index)==len(records)
    return index
def archive(path,digest=None):
    if digest is not None:assert sha(path.read_bytes())==digest,path
    z,idx,get=read_track(path)
    with z:verify_packet(z,idx,get)
def confirm(x,p):
    assert x and all(len(y)==p for y in x)
def bat(h):
    ref=ROOT/'review'
    def items(sub,name):return load(ref/sub/h/(name+'.csv'))
    seeds=list(map(str,SEEDS[h]));n=len(seeds)
    probes=unique(items('local','cost'));stories=unique(items('timeline','proof'));pieces=unique(items('parts','proof'))
    spans=unique(items('ranges','proof'));book=blocks(items('ranges','observed'),['seed'])
    direct=blocks(items('direct','proof'),['seed'])
    assert all(sorted(q)==sorted(seeds)for q in [probes,stories,pieces,spans])
    assert set(book)==set(direct)=={(s,)for s in seeds}
    goals=items('direct','by_seed');assert len(goals)==188*n
    assert all(int(r['lower'])<=int(r['observed'])<=int(r['upper'])<=int(r['total']) for r in goals)
    assert len(items('votes','votes'))==60*n
    assert len(items('timeline','trace'))==n*27 and len(items('timeline','stability'))==400*n
    assert len(items('parts','components'))==342*n and len(items('parts','local'))==1200*n
    assert len(items('ranges','pairs'))==288*n
    assert len(items('first','by_seed'))==n*44
    assert all(len(items('domain/'+a,'profiles'))==size*128*n for a,size in [('original',22),('meter',11)])
    assert sum(int(r['n'])for r in items('domain/original','streaks'))==sum(int(r['ticks'])for r in stories.values())
    assert sum(int(r['wrong'])for r in items('first','by_seed'))==sum(int(r['wrong'])for r in items('domain/original','by_seed'))
    assert len(items('timeline','examples'))==2*len(items('timeline','observations'))==2*sum(int(r['ticks'])for r in stories.values())
    for s in seeds:
        for k,m in [('local',probes),('parts',pieces),('timeline',stories),('span',spans)]:
            archive(ref/k/h/(s+'.zip'),m[s]['archive' if k=='span'else'sha256'])
        archive(ref/'direct'/h/(s+'.zip'))
        assert int(probes[s]['models'])==46 and int(probes[s]['probes'])==18400
        assert int(pieces[s]['probes'])==333 and int(stories[s]['groups'])==27
        assert len(direct[s,])==47 and sum(int(r['count'])for r in direct[s,])==6444400
        assert len(book[s,])==1520 and int(spans[s]['entries'])==380
        nums=gzip.decompress((ref/'ranges'/h/(s+'.bin.gz')).read_bytes())
        assert sha(nums)==spans[s]['counts'] and len(nums)==112*97280 and spans[s]['integers']=='97280'
        assert len({(r['key'],r['context'],r['domain'])for r in book[s,]})==len(book[s,])
        for j,r in enumerate(book[s,]):
            assert 1<=int(r['states'])<=10 and 0<=int(r['maxcode'])<=9
            assert (r['output_mask']=='0'and r['prior_mask']=='0')==(r['fallback']=='1')
            if r['fallback']=='1':assert r['constant_zero']=='1'
            hits=0
            for w in range(1,65):
                at=(64*j+w-1)*112
                a=int.from_bytes(nums[at:at+56],'little')
                den=int.from_bytes(nums[at+56:at+112],'little')
                assert 0<=a<=den and den>0
                if r['context']=='new':
                    assert den==(100 if r['domain']=='all'else 22)**w
                elif r['domain']=='all':
                    v=10**w;assert den==v*(v+1)//2
                if 'p'+str(w)in r:assert float(r['p'+str(w)])==a/den
                hits+=int(a==den)
            assert hits==int(r['widths_full'])and bool(hits==64)==bool(int(r['perfect']))
            assert int(r['good64'])==a and int(r['total64'])==den
    print(h,n,'seeds',n*5,'packets',n*97280,'range rows',n*188,'direct raw totals, local, component, timeline and vote counts verified',flush=True)
def audit(phase,path):
    for h in groups(phase):bat(h)
    if path:
        body=(Path(path)/'stability.html').read_text()
        assert 'https://' not in body
        cells=json.loads(body.split('const archive=',1)[1].split(';\n',1)[0])
        expected=[(h,s)for h in groups(phase)for s in SEEDS[h]]
        assert len(cells)==len(expected)
        for (h,s),x in zip(expected,cells):
            assert (x['h'],x['seed'])==(h,str(s))
            assert dump(x)==dump(person(h,s))
        print(len(cells),'people',sum(x['n']+1for x in cells),'chronological readouts consistent with offline viewer',flush=True)
if __name__=='__main__':audit(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else None)
