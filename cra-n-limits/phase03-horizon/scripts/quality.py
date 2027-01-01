"""Catch broken references, incomplete cohorts, inconsistent release data, and missing paired decisions."""
from publication import *
from pathlib import Path
import re,xml.etree.ElementTree as ET
from urllib.parse import unquote
from provenance import archive_check
from seal import EXTRA
from supplement_audit import audit
from set_report import verify as validate_sets
from set_view import collect
from legacy import load
from metrics import verify_packet
def links(files):
    n=0
    for f in files:
        content=f.read_text()
        assert "???"not in content and "NaN"not in content and '\ufffd'not in content,f
        for link in re.findall(r'\[[^\]\n]*\]\(([^)\n]*)\)',content):
            where,_,anchor=link.partition('#')
            if not where or '://'in where:continue
            sub=(f.parent/unquote(where)).resolve()
            if sub==ROOT/'SHA256SUMS' and not sub.exists() and sys.argv[3:]==['--before-manifest']:
                print('Final manifest link pending creation, will be rechecked once sealed')
                continue
            assert sub.exists(),(f,link)
            if anchor:
                assert ('id="'+anchor+'"') in sub.read_text(),(f,link)
            n+=1
        if f.parent.name=='reports':
            for line in content.splitlines():
                if line.startswith('| '):assert line.endswith('|') and ' None 'not in line
    return n
def deployments():
    from panel import jobs,task
    from deployments import BASE,what
    receipts=load(ROOT/'review/deployments.csv')
    assert len(receipts)==40*215
    seen=blocks(receipts,['batch','seed'])
    counts=0
    with zipfile.ZipFile(ROOT/'delivery/CRA-008-models.zip')as z:
        grab=lambda name:z.read(BASE+'/'+name)
        index=list(csv.DictReader(io.StringIO(grab('index.csv').decode())))
        assert len(index)==len(receipts) and len(z.namelist())==2*len(receipts)+86
        assert all(all(r[k]==v for k,v in sub.items())for r,sub in zip(receipts,index))
        assert grab('cra-horizon-demo')==(ROOT/'demo/cra-horizon-demo').read_bytes()
        assert grab('README.md')==(ROOT/'scripts/models.md').read_bytes()
        for h,s,file in list_seeds('all'):
            a,ix,read=read_track(file)
            with a:
                collection=seen[h,str(s)]
                assert [(r['budget'],r['arm'])for r in collection]==[(b,m)for b,m in jobs()if m not in ('Locked-Graph','Locked-Recall')]
                for r in collection:
                    m=r['arm'];t=task(m);name=r['directory']
                    assert name=='/'.join((h,str(s),r['budget'],t,what(t,m)))
                    codec=json.loads(grab(name+'/codec.json'))
                    model=grab(name+'/model.ckpt')
                    assert codec['checkpoint']==r['source_id']==r['sha256']==sha(model)
                    assert [r['source_id'],len(model)]==ix[r['path']]
                    assert codec['arithmetic_only']==(t=='math') and int(r['confirmed'])==4+int(r['witnesses'])
                    assert set(codec)=={'left','right','cue','symbols','glyph','arithmetic_only','checkpoint','shared_alphabet'}
                    counts+=int(r['confirmed'])
    print(len(receipts),'terminal model packages and',counts,'native test receipts aligned with frozen files')
def metrics_test(data):
    for h in data.batches:
        a=ROOT/'reports/analysis'/h
        require=SEEDS[h]
        rows=load(a/'paired.csv')
        assert len(rows)==len(require)*316
        assert len(data.by[h])==219
        assert len(load(a/'trajectories.csv'))==197*len(require)*6
        for (b,m),records in data.by[h].items():
            assert len(records)==len(require)
            for r in records:
                if m not in C['reference']:assert float(r['peak_neural'])<=2407
                if b=='K':
                    cap=C['K']if m in ('Locked-Graph','Locked-Recall')else C['limit']
                    assert .98*cap<=float(r['instructions'])<=cap
                if m not in C['reference']:
                    if r['method'].endswith('ScopeDelayed')and r['method'].startswith(('LongContrast','TfLongContrast','TfPriorLongContrast')):
                        assert float(r['search_steps'])==1504 and float(r['choices'])==4
                for k in ('H3','L','X','CL','R','old_L','new_Mixed','XR'):
                    if r.get(k):assert 0<=float(r[k])<=1
        assert len(load(ROOT/'review/packets'/f'{h}.csv'))==len(require)
        assert len(load(ROOT/'review/statistics'/f'{h}.csv'))==316
        assert len(load(ROOT/'review/history'/h/'observations.csv'))==36*len(require)
        assert len(load(ROOT/'review/account'/h/'opportunities.csv'))==3*len(require)
        assert len(load(ROOT/'review/account'/h/'question_changes.csv'))==12*len(require)
        assert len(load(ROOT/'review/dissection'/h/'contrasts.csv'))==36*len(require)
        assert len(load(ROOT/'review/coverage'/h/'results.csv'))==366
        for t in TASKS:
            k=base(t);direct=data.indiv(h,t,k)
            s0=data.summary(h,t,'terminal_gap','revision')
            assert int(s0['chosen_better'])+int(s0['chosen_mistakes'])+int(s0['ties'])==int(s0['decisions'])
            diag=[v for v in load(ROOT/'review/account'/h/'opportunities.csv')if v['task']==t]
            assert sum(int(v['revisions'])for v in diag)==int(s0['decisions'])
            for other in PEERS:
                v=data.indiv(h,t,k,other)
                pop=data.pair[h,'K','parity',t,k,label(t,other)]
                assert abs(mean(x-y for x,y in zip(direct,v))-float(pop['difference']))<1.e-10
    return True
def figures(d):
    doc=(d.dest/'explorer.html').read_text()
    obj=json.loads(doc.split('const archive=',1)[1].split(';\n',1)[0])
    assert tuple(obj['data'])==d.batches
    assert 'https://'not in doc and '/*ARCHIVE*/'not in doc
    for h in d.batches:
        table0=obj['data'][h]
        assert table0['seeds']==list(map(str,SEEDS[h]))
        for m in table0['curves']:
            b,t=m.split('-')
            for k,items in table0['curves'][m].items():
                for method,values in zip(PLOT_NAMES,items):
                    assert len(values)==len(SEEDS[h]) and all(len(z)==6 for z in values)
                    for i,single in enumerate(d.indiv(h,t,k,method,b)):
                        if k in ('L','H3','R','Near','new_Mixed','old_L','old_H3','new_H3','Mixed'):
                            assert single is not None and abs(single-values[i][-1])<=5.001e-9
            for k,items in table0['final'][m].items():
                for method,values in zip(PLOT_NAMES,items):
                    assert len(values)==len(SEEDS[h])
                    for ix,q in enumerate(d.indiv(h,t,k,method,b)):
                        assert q is not None and abs(q-values[ix])<=5.001e-9
        assert all(len(x)==len(SEEDS[h])*4 for x in table0['log'].values())
        for t,items in table0['log'].items():
            expected=144 if t=='math'else 48
            assert len({(a['s'],a['i'])for a in items})==4*len(SEEDS[h])
            for rec in items:
                count,before,after=rec['trials']
                assert count==expected and len(before)==len(after)==4
                for j,tick in enumerate([8,88,232,376]):
                    assert abs((after[j]-before[j])/count-rec[f'gap_{tick}'])<5.01e-9
                    assert 0<=before[j]<=count and 0<=after[j]<=count
                terminal=(rec['terminal_value']-rec['terminal_flipped'])*(2*rec['chosen']-1)
                assert abs(terminal-rec['terminal_gap'])<2.e-8
    svg=ET.parse(d.dest/'figures/learning.svg')
    assert svg.getroot().attrib['width']=='1392'
    return True
def check_tables(phase,target):
    d=Paper(phase,target);assert metrics_test(d)and figures(d)
    print(phase,'pass',d.n,'seeds with named methods and exact learning curves, archived tables match')
if __name__=='__main__':
    phase=sys.argv[1];p=Path(sys.argv[2])
    check_tables(phase,p)
    if phase=='all':
        docs=[ROOT/'README.md',*sorted(p.glob('*.md')),*sorted((ROOT/'实验日志').rglob('*.md')),*sorted((ROOT/'review').rglob('*.md'))]
        n=links(docs)
        print(len(docs),'documents',n,'valid links')
        for name in ['cfg/freeze.sha256','review/prefix.sha256','review/formal.sha256','review/extension.sha256','review/influence.sha256','review/accounting.sha256','review/crossover.sha256','review/meter.sha256']+EXTRA:
            command('shasum','-a','256','--quiet','-c',name)
        deployments()
        for kit in ('CRA-008','CRA-008-rust','CRA-008-models'):
            file=ROOT/'delivery'/(kit+'.zip')
            assert file.with_suffix('.zip.sha256').read_text().strip()==sha(file.read_bytes())+'  '+file.name
            with zipfile.ZipFile(file)as z:
                path=kit+'/'
                tags=z.read(path+'SHA256SUMS').decode().splitlines()
                assert len(tags)+1==len(z.namelist())
                for tag in tags:
                    expected,n=tag.split('  ',1)
                    assert sha(z.read(path+n))==expected
        audit(phase,p)
        for h in BATCHES:validate_sets(h)
        data=(p/'sets.html').read_text().split("const archive=",1)[1].split(";\n",1)[0]
        assert data.encode()==dump(collect(phase))
        print('Set explorer agrees with exact counts, questions, outcomes and native answers')
        closed=json.loads((ROOT/'review/closed.json').read_bytes())
        assert closed['training_log']==sha((ROOT/'logs/formal.log').read_bytes())
        assert closed['archive_list']==sha((ROOT/'review/formal.sha256').read_bytes())
        results=json.loads((ROOT/'review/rescore.json').read_bytes())
        for h in BATCHES:
            for category,subdir in [('evidence','evidence'),('statistics','reports/analysis')]:
                observed=hashes(ROOT/subdir/h)
                expect=results['checked'][h][category]
                assert len(observed)==expect['items']and sha(dump(observed))==expect['sha256']
            audit=load(ROOT/'review/remeter'/h/'individual.csv')
            assert len(audit)==36*len(SEEDS[h])
            groups0=blocks(audit,['seed','task'])
            for _,s,file in list_seeds(h):
                archive_check(h,s,file)
                for t in TASKS:
                    q=groups0[str(s),t]
                    packet=ROOT/'review/remeter'/h/str(s)/(t+'.zip')
                    assert len(q)==12 and {v['sha256']for v in q}=={sha(packet.read_bytes())}
            attempts=load(ROOT/'review/remeter'/h/'comparisons.csv')
            assert len(attempts)==72
            for entry in attempts:
                actual=(entry['group'],entry['task'],entry['metric'],entry['baseline'])
                earlier=next(p for p in load(ROOT/'reports/analysis'/h/'comparisons.csv')if p['budget']=='K'and (p['group'],p['task'],p['metric'],p['baseline'])==actual)
                assert entry['first_decision']==earlier['decision'] and float(entry['first'])==float(earlier['difference'])
        print('Both scored cohorts, full check, CLI, input manifests, replay signatures and second score receipts verified.')

