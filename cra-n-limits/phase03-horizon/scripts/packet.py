"""Extract ordinary files from a training ZIP's content-addressed index.
Example: python3 scripts/packet.py main first jobs/K-LongContrastScopeDelayed tmp/my-fit
Omit the destination to list matching files. Existing directories are never changed."""
import argparse
from common import RAW,SEEDS,Path,read_track,sha,write
def extract(batch,seed,prefix,destination):
    if seed=='first':seed=SEEDS[batch][0]
    if int(seed)not in SEEDS[batch]:raise ValueError('not a registered seed for this cohort')
    archive=RAW/batch/(str(int(seed))+'.zip')
    if not prefix or prefix=='.':prefix=''
    key=prefix.rstrip('/')
    z,index,get=read_track(archive)
    with z:
        matches=[f for f in index if not key or f==key or f.startswith(key+'/')]
        if not matches:raise KeyError(key)
        if not destination:
            for name in matches:print(*index[name],name)
            return
        destination.mkdir(parents=True,exist_ok=False)
        names=[]
        for name in matches:
            rel=name[len(key):].lstrip('/') if name!=key else Path(name).name
            if Path(rel).is_absolute()or any(v in ('','.','..')for v in rel.split('/')):
                raise ValueError(name)
            raw=get(name)
            write(destination/rel,raw)
            signature=sha((destination/rel).read_bytes())
            assert [signature,len(raw)]==index[name]
            names.append(f'{signature}  {rel}\n')
        write(destination/'EXTRACT.sha256',''.join(names).encode())
        print('verified',len(matches),'objects',destination)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',choices=list(SEEDS))
    parser.add_argument('seed',help='first or the exact seed ID')
    parser.add_argument('prefix',help='path within INDEX.json, or a dot to extract everything')
    parser.add_argument('destination',type=Path,nargs='?')
    a=parser.parse_args();extract(a.batch,a.seed,a.prefix,a.destination)

