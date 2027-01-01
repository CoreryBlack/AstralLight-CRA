"""Seal exploratory/aborted jobs separately from the two ranked cohorts."""
from common import *
def seal(source,tag):
    q=ROOT/'pilot'/'packs'/(tag+'.zip');q.parent.mkdir(exist_ok=True)
    if q.exists():
        z,idx,get=read_track(q)
        with z: assert idx==hashes(source)
    else:bundle(source,q)
    print(tag,len(hashes(source)),q.stat().st_size,sha(q.read_bytes()),flush=True)
def initial():
    for box in sorted((ROOT/'tmp').iterdir()):
        if not box.is_dir():continue
        if box.name.startswith(('dev','fast','preflight','legacy-')):seal(box,box.name)
        if box.name.startswith('trial'):
            seal(box/'fits',box.name)
            # Never dereference the symlink to the live vendor crate.
            seal(box/'core/src',box.name+'-driver')
if __name__=='__main__':
    initial()

