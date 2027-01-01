"""Verify cohort membership and checksums before unblinding.
This script never reads a prediction value or a metric."""
from common import *
from datetime import datetime, timezone
def close():
    verify_sources()
    for f in ('review/prefix.sha256','review/extension.sha256','review/influence.sha256','review/accounting.sha256','review/crossover.sha256'):
        command('shasum','-a','256','--quiet','-c',f)
    training=(ROOT/'logs/formal.log').read_text().splitlines()
    assert any(x.startswith('done all ')for x in training)
    items={}
    for line in training:
        parts=line.split()
        if len(parts)>5 and parts[1]=='verified':
            s,_,size,_,dg=parts[:5];assert s not in items
            items[s]=int(size),dg
    assert len(items)==40 and all(len(set(SEEDS[h]))==20 for h in BATCHES)
    assert len({s for v in SEEDS.values()for s in v})==43
    output=[];summary=[];plans=sha((ROOT/'cfg/panel.json').read_bytes())
    for h in BATCHES:
        dates=[]
        assert {f.name for f in (RAW/h).iterdir() if f.name!='.DS_Store'}=={str(s)+'.zip'for s in SEEDS[h]}
        for _,s,file in list_seeds(h):
            size,digest=items[str(s)]
            assert file.stat().st_size==size and sha(file.read_bytes())==digest
            z,idx,get=read_track(file)
            with z:
                x=json.loads(get('seed.json'));assert x['seed']==s and x['panel']==plans and len(x['jobs'])==219
                assert len([k for k in idx if k.startswith('readout/') and k.endswith('/run.json')])==1491
            output.append(f'{digest}  {file.relative_to(ROOT)}\n')
            dates.append(file.stat().st_mtime)
        stamp=lambda v:datetime.fromtimestamp(v,timezone.utc).isoformat(timespec='seconds')
        summary.append(dict(batch=h,first=stamp(min(dates)),last=stamp(max(dates)),count=len(dates)))
    assert not any((ROOT/'evidence'/b).exists()for b in BATCHES)
    assert not any((ROOT/'reports/analysis'/b).exists()for b in BATCHES)
    path=ROOT/'review/formal.sha256'
    write(path,''.join(output).encode())
    now=datetime.now(timezone.utc).isoformat(timespec='seconds')
    sealed=dict(utc=now,archive_list=sha(path.read_bytes()),cohorts=summary,inputs=sha((ROOT/'cfg/freeze.sha256').read_bytes()),
        training_log=sha((ROOT/'logs/formal.log').read_bytes()),panel=plans,archives=len(output))
    write(ROOT/'review/closed.json',dump(sealed))
    print(json.dumps(sealed,indent=2))
if __name__=='__main__':close()
