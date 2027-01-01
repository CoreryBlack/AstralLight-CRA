"""Restore one instance, from scratch or from the end of round two.
Only the four exposed streams are materialized as training data.
Use 'measured' to conduct an independent cost-limited run, in a NEW directory.
"""
import argparse
from panel import *

def train(s,source,method,b,mode,dest,binary):
    z,index,get=read_track(source)
    with z:
        case=jobname(b,method)
        assert (b,method)in jobs()and method not in C['reference']
        root=f'jobs/{case}/';q=lesson(method)
        archived=json.loads(get(root+'fit.json'))
        exposed={'first/'+k:get(f'data/{q}/{k}')for k in ('pool','feedback')}
        exposed.update({'course/'+k:get(f'data/course/{k}')for k in ('x','y')})
        dest.mkdir(parents=True,exist_ok=False)
        d=dest/'learn'
        for key,blob in exposed.items():write(d/key,blob)
        inputs=json.loads(get('exposure.json'))[learn_dir(method)]
        assert hashes(d)==inputs
        forced=None
        if mode=='replay':forced=archived['tail']
        elif mode=='resume':
            initial=dest/'after2.life'
            write(initial,get(root+'r1/life.bin'))
            forced=dict(tail=archived['tail'],resume=str(initial.absolute()))
        model=dest/'learner'
        call=launch(s,method,b,d,model,forced,engine=binary.absolute())
        print(' '.join(map(str,call)),flush=True)
        command(*call)
        assert hashes(d)==inputs
        proof=json.loads((model/'fit.json').read_bytes())
        matched={}
        for file in ['final.ckpt','final.life','history.json','final.state']:
            v=(model/file).read_bytes()
            matched[file]=v==get(root+file)
            if mode!='measured':assert matched[file]
        if mode=='measured' and b=='K':
            assert C['limit']>=proof['cost']['inst']>=C['limit']*.98
        if b=='F':assert proof['cursor']['math']==proof['cursor']['events']==2048
        out=dict(seed=s,budget=b,method=method,mode=mode,match=matched,
             checkpoint=sha((model/'final.ckpt').read_bytes()),init=initialization(s,'first'),
             local_instructions=proof['cost']['inst'],tail=proof['tail'])
        write(dest/'receipt.json',dump(out))
        print(out)
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('batch',choices=list(SEEDS))
    arg.add_argument('destination',type=Path)
    arg.add_argument('--seed',type=int)
    arg.add_argument('--method',default=primary('math'))
    arg.add_argument('--budget',choices=['K','F'],default='K')
    arg.add_argument('--mode',choices=['measured','replay','resume'],default='replay')
    arg.add_argument('--binary',type=Path,default=ENGINE,help='directory containing the horizon executable')
    a=arg.parse_args()
    verify_sources()
    s=a.seed if a.seed is not None else SEEDS[a.batch][0]
    assert s in SEEDS[a.batch]
    train(s,RAW/a.batch/f'{s}.zip',a.method,a.budget,a.mode,a.destination,a.binary)

