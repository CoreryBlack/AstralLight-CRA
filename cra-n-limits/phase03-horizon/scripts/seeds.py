"""Create public seed manifest once. Never skip an individual."""
from pathlib import Path
import hashlib,json
ID="CRAN-B-270101-001"
def generate():
    return {k:[int.from_bytes(hashlib.sha256(f'{ID}/{k}/{i}'.encode()).digest()[:4],'little') for i in range(n)]
            for k,n in [('dev',3),('main',20),('replica',20)]}
if __name__=='__main__':
    seeds=generate()
    flat=[s for a in seeds.values()for s in a]
    assert len(set(flat))==43
    for p in Path('..').glob('phase*/cfg/seeds.json'):
        if p.resolve().parent.parent==Path.cwd():continue
        def values(v):
            if isinstance(v,dict):
                for x in v.values(): yield from values(x)
            elif isinstance(v,list):
                for x in v:yield from values(x)
            elif type(v)==int: yield v
        assert not set(flat)&set(values(json.loads(p.read_text()))),p
    with open('cfg/seeds.json','x')as f:json.dump(seeds,f,indent=2);f.write('\n')
    print('dev',seeds['dev'])
