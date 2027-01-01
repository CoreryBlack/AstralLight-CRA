"""Independent consistency pass. No calls into the frozen Rust statistic code or stats.py.
Rebuild all paired tests from by_seed.csv, in the order of the registered seeds.
Small batches allow enumerating the two halves of a sign-swap distribution exactly.
"""
from common import ROOT,C,SEEDS,BATCHES,csv,json,sys,Path
from panel import primary
from legacy import table
from collections import defaultdict
from statistics import fmean,stdev
from bisect import bisect_left,bisect_right
from itertools import product
from math import fsum,isclose

def samples(n):
    s=C['stats_seed'];mod=2**64
    draws=[]
    for _ in range(C['bootstrap']):
        ix=[]
        for _ in range(n):
            s=(s+0x9e3779b97f4a7c15)%mod
            a=(s^(s>>30))*0xbf58476d1ce4e5b9%mod
            b=(a^(a>>27))*0x94d049bb133111eb%mod
            ix.append((b^(b>>31))%n)
        draws.append(tuple(ix))
    return draws

def interval(v,indices):
    if min(v)==max(v):return v[0],v[0]
    values=sorted(sum(v[j]for j in s)/len(v)for s in indices)
    # R-7 quantile at the registered 2.5 and 97.5 percentiles
    def q(p):
        a,k=divmod((len(values)-1)*p,40)
        return ((40-k)*values[a]+k*values[a+1])/40
    return q(1),q(39)
def randomization(v):
    y=abs(fsum(v))-1.e-12
    if y<=0:return 1.
    def half(a):return [fsum(j*k for j,k in zip(seq,a))for seq in product((-1.,1.),repeat=len(a))]
    a=half(v[:len(v)//2]);b=sorted(half(v[len(v)//2:]))
    at_least=sum(bisect_right(b,-y-i)+len(b)-bisect_left(b,y-i)for i in a)
    return at_least/(len(a)*len(b))
def load(p):
    with p.open()as f:return list(csv.DictReader(f))
def check(batch,source,target):
    idx=samples(len(SEEDS[batch]))
    src=source/batch
    by={(int(y['seed']),y['budget'],y['method']):y for y in load(src/'by_seed.csv')}
    pairs=load(src/'paired.csv');aggregate=load(src/'comparisons.csv')
    assert len(SEEDS[batch])==len(set(SEEDS[batch]))
    pairs_by_test=defaultdict(list)
    key=lambda e:tuple(e[k]for k in ('budget','group','task','metric','baseline'))
    for r in pairs:pairs_by_test[key(r)].append(r)
    tests=json.loads((ROOT/'cfg/tests.json').read_bytes())
    decisions=[(b,*row) for b in ('K','F') for row in tests if not(b=='F'and row[0]=='terminal')]
    assert len(aggregate)==len(decisions)==len(pairs_by_test)==316
    groups=defaultdict(list)
    output=[];cache={}
    for summary,t in zip(aggregate,decisions):
        b,g,name,k,baseline,margin,direct=t;assert key(summary)==t[:-2]
        assert float(summary['margin'])==margin and float(summary['direction'])==direct
        pairs=pairs_by_test[t[:-2]]
        assert [int(r['seed'])for r in pairs]==SEEDS[batch]
        y1=[];y2=[];change=[]
        for pair in pairs:
            s=int(pair['seed']);v=by[s,b,primary(name)]
            x=float(v[k])
            if g=='forecast':
                y=float(v[('fast'if baseline=='vote-Quick'else'post')+k[1:]])
            elif g=='terminal':y=float(v[baseline+'_'+k])
            else:y=float(by[s,b,baseline][k])
            assert float(pair['primary'])==x and float(pair['comparison'])==y
            y1.append(x);y2.append(y);change.append(direct*(x-y))
            assert change[-1]==float(pair['difference'])
        check_values=dict(difference=fmean(change),sd=stdev(change),
            primary=fmean(y1),comparison=fmean(y2),n=len(change),
            win=sum(y>1.e-12 for y in change),loss=sum(y< -1.e-12 for y in change),tie=sum(abs(y)<=1.e-12 for y in change))
        inputs=tuple(z+margin for z in change)
        if inputs not in cache:cache[inputs]=randomization(inputs),interval(change,idx)
        p,(lo,hi)=cache[inputs]
        check_values.update(p=p,lo=lo,hi=hi)
        for field,v in check_values.items():
            if not isclose(v,float(summary[field]),rel_tol=1.e-12,abs_tol=1.e-13):
                raise ValueError((t,field,summary[field],v))
        groups[b,g].append((p,len(output)))
        output.append(dict(budget=b,group=g,task=name,metric=k,baseline=baseline,margin=margin,**check_values))
    for (b,g),group in groups.items():
        ordered=sorted(p for p,_ in group)
        for p,i in group:
            adj=min(1.,max((len(group)-i)*q for i,q in enumerate(ordered)if q<=p))
            r=output[i];crit=-r['margin']
            status='open'
            if adj<.05:
                if r['lo']>crit:status='pass'
                elif r['hi']<crit:status='below'
            assert abs(adj-float(aggregate[i]['holm']))<1.e-13
            assert status==aggregate[i]['decision']
            r.update(holm=adj,decision=status)
    table(target/(batch+'.csv'),output)
    print(batch,len(output),'registered comparisons with independently verified tails, means, intervals, multiplicity and decisions')
if __name__=='__main__':
    for batch in BATCHES if sys.argv[1]=='all' else [sys.argv[1]]:
        check(batch,Path(sys.argv[2]),Path(sys.argv[3]))

