"""Experiment ledger. No score or label information is available to the model through this module."""
from pathlib import Path
import hashlib,io,json,csv,os,zipfile,struct,subprocess as sp,sys,tempfile,time,gzip
ROOT=Path(__file__).resolve().parents[1]
C=json.loads((ROOT/'cfg/design.json').read_bytes())
SEEDS=json.loads((ROOT/'cfg/seeds.json').read_bytes())
ENGINE=Path(os.environ.get('ENGINE',ROOT/'reproduce/arm64/horizon')).resolve()
RAW=Path(os.environ.get('SEPARATE_REPRODUCTION',ROOT/'raw/experiments/2027.01.01_长期选择_CRAN-B-270101-001')).absolute()
WORLDS=['first','machine']
BATCHES=('main','replica')
def sha(x):return hashlib.sha256(x).hexdigest()
def dump(x):return json.dumps(x,separators=(',',':'),sort_keys=True).encode()
def stream(x):
    m=2**64-1
    while True:
        x=(x+0x9E3779B97F4A7C15)&m;y=x
        y=((y^(y>>30))*0xbf58476d1ce4e5b9)&m
        y=((y^(y>>27))*0x94d049bb133111eb)&m
        yield y^(y>>31)
def initialization(seed,world):
    # Independent learner random stream, identical across all paired arms.
    return next(stream(0x726d33935e5841+seed*31+C['init_stream'][world]))
def command(*args):
    proc=sp.run(list(map(str,args)),capture_output=True,text=True)
    if proc.returncode:raise RuntimeError((proc.args,proc.stdout[-350:],proc.stderr[-950:]))
    return proc.stdout
def hashes(base):
    return {str(p.relative_to(base)):[sha(p.read_bytes()),p.stat().st_size] for p in sorted(base.rglob('*')) if p.is_file()}
def input_lock(path):return sha(dump(hashes(path)))
def read_track(file):
    files=zipfile.ZipFile(file)
    idx=files.read('INDEX.json')
    assert sha(idx).encode()==files.comment
    mapping=json.loads(idx)
    def read(k):
        h,n=mapping[k]
        s=files.read('b/'+h)
        assert len(s)==n and sha(s)==h
        return s
    return files,mapping,read
def bundle(d,archive):
    meta=hashes(d)
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        known=set()
        for name,(h,_) in meta.items():
            if h not in known:
                z.write(d/name,'b/'+h);known.add(h)
        idx=dump(meta);z.writestr('INDEX.json',idx);z.comment=sha(idx).encode()
    z,idx,read=read_track(archive)
    with z:
        assert idx==meta
        for k in meta:read(k)
    return archive.stat().st_size
def write(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb')as f:f.write(raw)
def verify_sources():
    assert __debug__
    command('shasum','-a','256','-c','--quiet','cfg/freeze.sha256')
    assert (ENGINE/'build.sha256').read_bytes()==(ROOT/'logs/engine.sha256').read_bytes()
    for line in (ENGINE/'build.sha256').read_text().splitlines():
        dig,name=line.split('  ')
        assert sha((ENGINE/name).read_bytes())==dig
def list_seeds(phase):
    assert phase in (*BATCHES,'dev','all')
    for p in (BATCHES if phase=='all' else [phase]):
        for s in SEEDS[p]:
            yield p,s,RAW/p/(str(s)+'.zip')
def chunks(buf,chunk):
    assert len(buf)%chunk==0
    for i in range(0,len(buf),chunk):yield buf[i:i+chunk]
def gzwrite(path,x):
    with Path(path).open('xb') as fp:
        with gzip.GzipFile(filename='',mode='wb',fileobj=fp,mtime=0,compresslevel=7) as z:z.write(x)
def csvwrite(path,keys,rows):
    f=io.StringIO();w=csv.writer(f,lineterminator='\n');w.writerow(keys);w.writerows(rows)
    (gzwrite if str(path).endswith('.gz') else write)(path,f.getvalue().encode())

