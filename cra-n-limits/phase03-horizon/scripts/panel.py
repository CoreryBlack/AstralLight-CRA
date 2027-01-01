"""Append-only run plan. The training and inference processes never import this file."""
from judge import *
from postpone import teach_late,teach_switch
TASKS={'math':'','switch':'Joint','late':'JointLate'}
def label(task,name):
    r=name.replace('@',TASKS[task])
    assert '@' not in r
    return r
def primary(t):return label(t,C['primary'])
def family(method):
    if method in C['reference']:return 'legacy'
    if 'JointLate'in method:return 'late'
    if 'Joint'in method:return 'switch'
    return 'math'
def names(b,t):
    if t=='math':
        yield from C['reference']
        yield from C['math']
        if b=='K':yield from C['math_K']
    else:
        yield from (label(t,n)for n in C['transfer'])
    yield from (label(t,n)for n in C['shared'])
    if b=='K':
        yield from (label(t,n)for n in C['shared_K'])
        for i in range(C['rounds']):yield primary(t).replace('Scope','ScopeFlip'+str(i))
def jobs():
    for b in C['budgets']:
        for t in TASKS:
            for name in names(b,t):
                assert family(name)==t or family(name)=='legacy'and t=='math'
                yield b,name
def jobname(b,m):return b+'-'+m
def learn_dir(m):
    return {'math':'teach','legacy':'teach','switch':'transfer','late':'late'}[family(m)]
def lesson(m):
    return {'math':'course','legacy':'course','switch':'alternate','late':'later'}[family(m)]
def task(m):return 'math' if family(m)=='legacy' else family(m)
def diagnostic(m):
    return (m.endswith(('OnFree','Hindsight','Graph','Recall')) or 'Flip'in m or 'Home'in m or 'Away'in m or m in ('TapeTemporal','Temporal'))
def stages(m):
    # Every exported snapshot is evaluated. Intermediate snapshots are invisible to training.
    if m in C['reference']:
        if m.endswith('007'):
            yield 'mid','mid.ckpt'
            for i in range(7):yield f'point{i}',f'e{i:02}/end.ckpt'
        elif m.endswith('Trace'):yield 'mid','mid.ckpt'
    else:
        yield 'warm','warm.ckpt'
        for i in range(4):yield f'point{i}',f'point{i}.ckpt'
    yield 'final','final.ckpt'
def interventions(b,m):
    if b!='K':return []
    t=task(m)
    if m==primary(t):return ['plain','reset','nolink','hidden','short','cut']
    if m in ['Tf'+primary(t),'TfPrior'+primary(t)]:return ['plain','reset','short']
    if m in ('Adaptive007','Locked-Trace'):return ['reset','short','cut']
    return []
def probes(b,m):
    for k,checkpoint in stages(m):yield k,checkpoint,'normal'
    for probe in interventions(b,m):yield probe,'final.ckpt',probe
    if m not in C['reference'] and 'Direct'not in m:yield 'seen','final.ckpt','normal'
def inputs(m,d,k):
    if k=='seen':
        return [d/lesson(m)/'pool','-','-','-','-']
    if task(m)!='math':
        return [d/'alternate/challenge',d/'bound/challenge','-','-','-']
    calc=m!='Locked-Recall';memory=m!='Locked-Graph'
    full=k=='final'or k in ('plain','short','cut')
    return [d/'first/challenge' if calc else '-',d/'bound/challenge' if memory else '-',
        d/'bound/compose'if full and calc and memory else '-',
        d/'extension/q' if full and calc else '-',d/'extension/x' if full and memory else '-']
def inference(d,b,m,model,folder,engine=STUDY):
    for k,f,probe in probes(b,m):
        a,x,y,z,u=inputs(m,d,k)
        yield [engine/'assess',model/f,a,x,y,probe,folder/k,z,u]
def prepare_data(s,d,folder):
    assert create(s,d)==json.loads((ROOT/'cfg/tasks.json').read_bytes())[str(s)]
    teach(d,folder/'teach')
    teach_switch(s,d,folder/'transfer')
    teach_late(s,d,folder/'late')
    return {k:hashes(folder/k)for k in ('teach','transfer','late')}
def lock():
    jobslist=list(jobs())
    assert len(jobslist)==len(set(jobslist))
    assert all(len(list(probes(*j)))==len(set(k for k,_,_ in probes(*j))) for j in jobslist)
    return dump([[b,m,task(m),learn_dir(m),int(diagnostic(m)),list(probes(b,m))]for b,m in jobslist])
if __name__=='__main__':
    write(ROOT/'cfg/panel.json',lock())
    m=list(jobs())
    print('per seed',len(m),'fits',sum(len(list(probes(*j))) for j in m),'inference groups')
    for t in TASKS:
        print(t,primary(t),[sum(b==budget and task(w)==t for b,w in m) for budget in C['budgets']])
