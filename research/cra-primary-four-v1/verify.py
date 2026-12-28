"""Independent read-only audit of saved Rust outputs. No model calls or updates."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'experiments/verification/cra-primary-four-v1'
RUN = ROOT / 'experiments/runs/cra-primary-four-v1'
MODELS = ['initial', 'sft', 'demo', 'rl']
SPLITS = {'train': 236, 'dev': 39, 'test': 47, 'transfer': 200}


def verify(seed):
    subdir = '' if seed == 11 else f'replica-{seed}'
    evidence, run_dir = EVIDENCE / subdir, RUN / subdir

    def read(name):
        return json.loads((evidence / name).read_text())

    def log(name):
        return [json.loads(s) for s in (evidence / (name + '.jsonl')).read_text().splitlines()]

    groups, seen, fingerprints = {}, set(), {}
    out = {}
    for part, size in SPLITS.items():
        neural = {k: read(f'{k}-{part}.json') for k in MODELS}
        rel = read(f'relations-{part}.json')
        assert rel['fingerprint'] == neural['rl']['fingerprint']
        assert rel['part'] == part and len(rel['examples']) == size
        scores = {k: [0]*4 for k in MODELS + ['zero','top1','verified_top5','relation_only','linear','permuted']}
        total = [0]*4
        corrections, losses = 0, 0
        for i, r in enumerate(rel['examples']):
            item = r['item']
            a, b, op, target = [item[k] for k in ('a','b','op','answer')]
            assert item['part'] == part and target == [a+b,a-b,a*b,a//b if b else None][op]
            assert op != 3 or (b > 0 and a % b == 0)
            family = (op//2, *sorted([target if op%2 else a,b]))
            assert family == tuple(item['group']) and groups.setdefault(family,part) == part
            assert (a,b,op) not in seen
            seen.add((a,b,op))
            total[op] += 1
            scores['zero'][op] += int(target == 0)
            hits = {}
            for k, data in neural.items():
                assert data['n'] == len(data['examples']) == size and data['part'] == part
                assert data['fingerprint'] == fingerprints.setdefault(k,data['fingerprint'])
                row = data['examples'][i]
                assert row['item'] == item
                d, u = row['generated']
                assert 0 <= d < 14 and 0 <= u < 14
                assert row['prediction'] == (10*d+u if d < 10 and u < 10 else None)
                hits[k] = row['prediction'] == target
                scores[k][op] += hits[k]
            corrections += hits['rl'] and not hits['sft']
            losses += hits['sft'] and not hits['rl']
            assert len(set(r['top5'])) == 5 and all(0 <= v < 100 for v in r['top5'])
            scores['top1'][op] += r['top5'][0] == target
            assert r['verified_top5'] is None or r['verified_top5'] in r['top5']
            for k in ['verified_top5','relation_only','linear','permuted']:
                scores[k][op] += r[k] == target
        for k, data in neural.items():
            assert scores[k] == data['hit'] and total == data['total']
            assert sum(scores[k]) == data['correct']
        out[part] = dict(total=total, families=sum(s == part for s in groups.values()),
                         hits=scores, rl_fixed=corrections, rl_lost=losses)
    train, demo, rl = log('train'), log('demo'), log('rl')
    assert train[0]['seed'] == seed
    assert train[-1]['train']['step'] == 1800
    assert train[1]['train']['fingerprint'] == fingerprints['initial']
    assert train[-1]['train']['fingerprint'] == fingerprints['sft']
    for name, run in [('demo',demo),('rl',rl)]:
        assert run[0]['parent'] == fingerprints['sft']
        assert run[-1]['train']['fingerprint'] == fingerprints[name]
        assert run[-1]['train']['step'] == 2250
    out['rl_sampling'] = {k:sum(t['samples'][k] for t in rl[1:])
                          for k in ('n','correct','mixed_prompts')}
    out['checkpoint_files_checked'] = run_dir.exists()
    if run_dir.exists():
        for line in (evidence/'checkpoints.sha256').read_text().splitlines():
            expected, name = line.split()
            assert hashlib.sha256((run_dir/name).read_bytes()).hexdigest() == expected
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions by running without -O.')
    print(json.dumps({s:verify(s) for s in (11,23,37)}, indent=2))

