#!/usr/bin/env python3
"""Small runner for the original Rust engines. It contains no prediction, training or scoring rules."""
from pathlib import Path
import argparse, csv, hashlib, json, os, platform, subprocess, sys

HOME=Path(__file__).resolve().parent
ALIAS={
    'CRA':'LongContrast@ScopeDelayed', 'Post':'LongContrast@ScopePost',
    'Quick':'LongContrast@ScopeQuick', 'Free':'LongContrast@Free',
    'Hold':'LongContrast@ScopeHold', 'Control':'Long@ScopeDelayed',
    'Tf':'TfLongContrast@ScopeDelayed', 'TfPrior':'TfPriorLongContrast@ScopeDelayed',
    'TfFree':'TfLongContrast@Free', 'TfPriorFree':'TfPriorLongContrast@Free',
    'TfPost':'TfLongContrast@ScopePost', 'TfPriorPost':'TfPriorLongContrast@ScopePost',
    'Direct':'TfLong@FlatDirect',
}
INFIX={'math':'','switch':'Joint','late':'JointLate'}
LEARN={'math':'course','switch':'alternate','late':'later'}
PROMPTS=['first/challenge','bound/challenge','bound/compose','extension/q','extension/x','alternate/challenge']
PAYLOAD=['graph','events','compound','far','distant']
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def counted(data):
    return len(data).to_bytes(4,'little')+data
def external(exe,files):
    # Use absolute paths. Never invoke a shell. Avoid passing the learning
    # program any score files, expected digests, or a test question path.
    cmd=[os.fspath(exe),*map(str,files)]
    subprocess.run(cmd,check=True,cwd=Path(files[0]).parent)
    return cmd
def grade(binary,answer,items):
    # This process starts only once ALL models for this seed have committed their outputs.
    base=answer/'exam'
    payload=bytearray((answer/'score/key').read_bytes())
    for key in PROMPTS:payload+=counted((base/key).read_bytes())
    for training,outputs,other,names in items:
        payload.append(other)
        for k in PAYLOAD:payload+=counted((outputs/k).read_bytes() if k in names else b'')
    out=subprocess.run([binary],input=payload,stdout=subprocess.PIPE,check=True)
    lines=out.stdout.decode().splitlines()
    assert len(lines)==len(items)
    for line in lines:
        v={}
        for word in line.split():
            k,n,d=word.split(',')
            assert 0<=int(n)<=int(d)and int(d)>0 and k not in v
            v[k]=(int(n),int(d))
        yield v
def one_seed(opts,destination,seed,binaries):
    s=HOME/'instances'/opts.batch/str(seed)
    runs=json.loads((s/'run.json').read_bytes())
    assert runs['seed']==seed
    study=s/'learn'/LEARN[opts.task]
    memory=s/'learn/course'
    base=s/'exam'
    version=opts.budget
    cmds=[];tests=[];ids=[]
    for name in opts.methods:
        m=ALIAS.get(name,name).replace('@',INFIX[opts.task])
        key=version+'-'+m
        if key not in runs['steps'] or runs['steps'][key][0]!=opts.task:
            raise ValueError('Method not available in this condition: '+m)
        if key in ids:raise ValueError('Duplicate method '+m)
        ids.append(key)
    here=destination/str(seed)
    here.mkdir()
    for key in ids:
        m=key[2:]
        cost=str(runs['steps'][key][1]) if opts.mode=='repeat'else '-'
        d=here/key
        d.mkdir()
        cmds.append(external(binaries/'horizon',[d/'fit',runs['init'],m,version,study,memory,cost]))
    for key in ids:
        k=here/key
        p=k/'prediction'
        q=[base/a for a in PROMPTS]
        other=opts.task!='math'
        args=[q[5],q[1],'-','-','-'] if other else q[:5]
        net=k/'fit/final.ckpt'
        cmds.append(external(binaries/'assess',[net,*args[:3],'normal',p,*args[3:]]))
        names=json.loads((p/'run.json').read_bytes())['output']
        assert set(names)==set(PAYLOAD[:2] if other else PAYLOAD)
        tests.append((k/'fit',p,other,names))
    (here/'commands.json').write_text(json.dumps(cmds,indent=2)+'\n')
    seals=json.loads((s/'score/hashes.json').read_text())
    result=list(grade(binaries/'exact',s,tests))
    for key,test,values,model in zip(ids,tests,result,opts.methods):
        root,p,_,names=test
        data=json.loads((root/'fit.json').read_text())
        ref=seals[key]
        hashes={k:sha(root/k)for k in ref['fit']}
        reads={k:sha(p/k)for k in names}
        match=hashes==ref['fit'] and reads==ref['out']
        if opts.mode=='repeat' and not match:
            raise ValueError(f'Exact trajectory mismatch for {key}. Check toolchain, architecture and input digests.')
        if opts.mode=='meter' and version=='K':
            assert 47_040_000_000<=data['cost']['inst']<=48_000_000_000
        if version=='F':
            assert data['cursor']['math']==data['cursor']['events']==2048
        assert data['peak_neural']<=2407
        receipt=dict(batch=opts.batch,seed=seed,task=opts.task,budget=version,method=key[2:],
                     same=int(match),instructions=data['cost']['inst'],tail=data['tail'],neural=data['peak_neural'])
        for metric,(ok,n) in values.items():
            receipt[metric]=ok/n
        (root.parent/'check.json').write_text(json.dumps(dict(receipt=receipt,training=hashes,prediction=reads,counts=values),indent=2)+'\n')
        print(f"{seed:10} {model:12} {'same' if match else 'changed':8} "+'  '.join(f'{name} {ok}/{n}'for name,(ok,n)in values.items()),flush=True)
        yield receipt
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=list(INFIX))
    p.add_argument('new_directory',type=Path)
    p.add_argument('--batch',default='main',choices=['main','replica'])
    p.add_argument('--budget',choices=['K','F'],default='K')
    p.add_argument('--mode',choices=['repeat','meter'],default='repeat')
    p.add_argument('--methods',nargs='+',default=['CRA','Free','Quick','Post','Tf','TfPrior'])
    p.add_argument('--engine',type=Path,default=HOME/'tmp'/'engine')
    sel=p.add_mutually_exclusive_group()
    sel.add_argument('--seed',type=int)
    sel.add_argument('--all-seeds',action='store_true')
    o=p.parse_args()
    if not __debug__:raise RuntimeError('run without Python optimization flags')
    if platform.system()!='Darwin':raise RuntimeError('requires macOS process instruction counters')
    seeds=json.loads((HOME/'cfg/seeds.json').read_text())[o.batch]
    if not o.all_seeds:seeds=[seeds[0] if o.seed is None else o.seed]
    if any(not (HOME/'instances'/o.batch/str(s)/'run.json').is_file()for s in seeds):
        p.error('seed not present in this batch')
    where=o.new_directory.resolve()
    where.mkdir(parents=True,exist_ok=False)
    binary=o.engine.resolve()
    (where/'run-info.json').write_text(json.dumps(dict(arguments=sys.argv,engine={k:sha(binary/k)for k in ('horizon','assess','exact')}),indent=2)+'\n')
    with (where/'results.csv').open('x')as f:
        writer=None
        for s in seeds:
            for row in one_seed(o,where,s,binary):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row);f.flush()
    print('Saved',where/'results.csv')
if __name__=='__main__':run()
