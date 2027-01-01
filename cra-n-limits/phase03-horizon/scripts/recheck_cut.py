"""A CPU cost regression in a development-only inference intervention."""
from panel import *
if __name__=='__main__':
    src=ROOT/'tmp/cohort-339926741-2yj54jnn/packet'
    d=src/'data'
    out=ROOT/'tmp/checked-intervention'
    out.mkdir()
    for p in sorted((src/'readout').glob('*/cut/run.json')):
        old=json.loads(p.read_bytes());job=p.parent.parent.name
        b,m=job.split('-',1)
        call=next(cmd for cmd in inference(d,b,m,src/'jobs'/job,out/job) if cmd[5]=='cut')
        call[6].parent.mkdir()
        command(*call)
        new=json.loads((call[6]/'run.json').read_bytes())
        assert all(new[k]==old[k]for k in ('inputs','checkpoint','output','weights','probe','window'))
        for k in new['output']:assert (p.parent/k).read_bytes()==(call[6]/k).read_bytes()
        paid=lambda r:sum(x['inst']for x in r['cost'])+r['load']['inst']
        print(job,old['rss'],new['rss'],paid(old),paid(new),flush=True)
        assert new['rss']<C['peak_rss']and paid(new)<C['inference']

