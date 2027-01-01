"""Negative controls for the chronology of the selector, not used to optimize the model."""
from judge import *
def change(path,l,r,k):
    value=bytearray(path.read_bytes())
    for i in range(l,r):value[i]=(value[i]+1)%k
    # Work on an independent throwaway copy only.
    path.write_bytes(value)

def study(s,root):
    t=ROOT/'tmp'/str(s)/'late'
    m='LongContrastJointLateScopeDelayed'
    standard=root/'base'
    command(*launch(s,m,'K',t,standard))
    tail=json.loads((standard/'fit.json').read_bytes())['tail']
    variants=[]
    for k in ('current_b','current_a','future','before','resume','exact'):
        w=root/(k+'-learn');shutil.copytree(t,w)
        length={'current_a':(704,736,352,384),'current_b':(736,768,384,416),
                'future':(768,1024,416,512),'before':(0,4,0,1)}.get(k)
        if length:
            l,r,i,j=length
            change(w/'first/feedback',4*l,4*r,10)
            change(w/'course/y',i,j,15)
        forced={'tail':tail,'resume':str(standard/'r1/life.bin')} if k in ('before','resume') else tail
        args=launch(s,m,'K',w,root/k,forced)
        if k=='before':
            attempt=sp.run(list(map(str,args)),text=True,capture_output=True)
            assert attempt.returncode!=0 and 'incompatible individual' in attempt.stderr,attempt.stderr
        else:variants.append(args)
    parallel(variants)
    base=hashes(standard)
    for k in ['resume','exact','current_a','current_b','future']:
        got=hashes(root/k)
        same={i for i,h in got.items()if h==base[i]}
        if k in ['resume','exact']:
            assert sorted(set(got)-same)==(['fit.json','loss.json']if k=='resume'else['fit.json']),sorted(set(got)-same)
            assert 'final.life'in same and 'final.ckpt'in same and 'history.json'in same and 'r3/commit.json'in same
        else:
            assert all(i in same for i in base if i.startswith(('r0/','r1/')))
            assert 'r2/a.json'in same
            if k=='current_a':
                assert 'r2/commit.json' not in same
            else:
                assert 'r2/commit.json' in same and 'r2/b.json' in same
                if k=='current_b':assert 'r2/feedback.json'not in same
                else:assert 'r2/life.bin'in same
        print('PASS',s,k,len(same),'unchanged records among',len(got),flush=True)
    print('PASS changed prefix rejected',s)
if __name__=='__main__':
    root=ROOT/'tmp'/sys.argv[1]
    for s in SEEDS['dev']:
        w=root/str(s);w.mkdir(parents=True);study(s,w)

