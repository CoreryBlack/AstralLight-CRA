"""Development only. No access to a formal seed or result via this program."""
from judge import *
import re
source=ROOT/'pilot/initial'
names=['TfDirect','TfFree','TfRolling']
for d,h,k,f in [(8,2,2,35),(8,4,3,35),(10,2,3,19),(12,3,3,7),(10,2,2,19),(12,3,2,7)]:
    tag=f"trial{d}-{h}-{k}"
    box=ROOT/'tmp'/tag
    original=source/'src/transformer.rs'
    v=original.read_text()
    for s,x in zip(('D','F','H','T'),(d,f,h,k)):
        v=re.sub('const '+s+':usize=[0-9]+;',f'const {s}:usize={x};',v)
    v=v.replace('&& HEAD==4','&& D%H==0').replace('dot*0.5','dot*(1.0/(HEAD as f64).sqrt())').replace('0.5*score','(1.0/(HEAD as f64).sqrt())*score')
    work=box/'core';work.mkdir(parents=True)
    for filename in ['Cargo.toml','Cargo.lock']:
        shutil.copy(ROOT/filename,work/filename)
    (work/'vendor').symlink_to(ROOT/'vendor')
    shutil.copytree(source/'src',work/'src')
    (work/'src/transformer.rs').write_text(v)
    for args in [['test','--lib'],['build','--bin','horizon','--bin','assess']]:
        sp.run(['cargo',*args,'--offline','--locked','--release','--quiet'],cwd=work,check=True,env={**os.environ,'CARGO_TARGET_DIR':str(ROOT/'tmp/tune-target')})
    print('development',tag,sha(v.encode()),flush=True)
    sp.run(['python3','scripts/judge.py',box/'fits',*names],check=True,env={**os.environ,'BIN':str(ROOT/'tmp/tune-target/release'),'FULL':'0'})
    sp.run(['python3','scripts/develop.py',box/'fits'],check=True)
