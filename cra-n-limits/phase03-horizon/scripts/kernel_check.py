from judge import *
def check(root,baseline,engine,dev="devD"):
    root.mkdir(parents=True)
    keys=['graph','events','compound','far','distant']
    cmds=[];rows=[]
    for s in SEEDS['dev']:
        loc=ROOT/'tmp'/str(s)/'data'
        for m in ['Temporal','Hold','Quick','Free']:
            src=ROOT/'tmp'/dev/f'{s}-K-{m}'
            ck=src/'final.ckpt'
            fast=root/f'{s}-{m}-new'
            cmds.append(apply(m,ck,loc,fast,engine))
            old=src/'test'
            if baseline is not None:
                old=root/f'{s}-{m}-original'
                cmds.append(apply(m,ck,loc,old,baseline))
            rows.append((s,m,old,fast))
    parallel(cmds)
    for s,m,old,fast in rows:
        a,b=(json.loads((x/'run.json').read_bytes())for x in [old,fast])
        assert a['checkpoint']==b['checkpoint'] and a['inputs']==b['inputs'] and a['output']==b['output']
        n=0
        for k in keys:
            x=(old/k).read_bytes();n+=len(x);assert x==(fast/k).read_bytes()
        x,y=map(lambda z:sum(v['inst']for v in z['cost']),[a,b])
        print(s,m,n,x,y,round(x/y,2),a['rss'],b['rss'],a['cache'][4],b['cache'][4],flush=True)
if __name__=='__main__':
    check(Path(sys.argv[1]),None if len(sys.argv)<3 else Path(sys.argv[2]),Path(os.environ['BIN']))
