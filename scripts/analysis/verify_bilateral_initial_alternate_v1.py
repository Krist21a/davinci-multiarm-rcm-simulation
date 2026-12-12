"""Match both controls to Phase 2.10, then score only the alternate development pair."""
import argparse
from pathlib import Path

import verify_bilateral_initial_cut_v1 as screen
from verify_bilateral_initial_cut_v1 import initial, read, require, sha
import run_bilateral_initial_alternate_v1 as run


def summarize(rows, original):
    index = {r['name']:r for r in rows}
    require(len(rows)==4 and set(index)=={'nominal','unchanged',run.PLUS,run.MINUS}, 'diagnostic slots')
    for key, source in [('nominal','nominal'), ('unchanged',run.MINUS)]:
        row, ref = index[key], original[source]
        require(all(row.get(k)==ref.get(k) for k in ('support_sha256','centre_sha256','prefix','phase',
                    'outcome','rejection','closures','stop','released','both_pass')), 'different control')
    require(index['nominal']['completed'] and index['unchanged']['phase']=='align_9'
            and index['unchanged']['rejection']=='stale before advance', 'historical stop missing')
    a,b = index[run.PLUS],index[run.MINUS]
    require(a['prefix']==b['prefix'] and a['prefix']['steps']==285 and a['offset_v_mm']==-b['offset_v_mm']==.4
            and a['placement_mm']==b['placement_mm']==run.SPEC['offset_mm']
            and all(r['prefix']!=original[r['name']]['prefix'] for r in [a,b]), 'incorrect paired diagnostic')
    counts = screen.tally([a,b])
    return dict(controls_reproduced=2, alternate=counts, target_met=counts['both_pass']==2)


def verify(root):
    batch = run.manifest()
    _,pin = initial.sources(root,batch)
    path = run.main.RESULTS/'summary.json'
    parent = read(path)
    require(parent['evidence_verified'] and parent['id']==run.SPEC['source']
            and parent['batch_sha256']==batch['comparison_sha256']
            and parent['verifier_sha256']==sha(Path(screen.__file__))
            and parent['pilot_verifier_sha256']==sha(Path(initial.__file__)), 'different comparison')
    original = {r['name']:r for r in parent['cases']}
    rows = []
    for name in batch['cases']:
        source = batch['placements'][name]['source']
        selected = batch['selected_mm']
        if name in (run.PLUS,run.MINUS):
            selected = dict(selected,deep=run.SPEC['offset_mm'])
        # The registered slot and batch digest stay intact. Supply the per-slot
        # offset for the independent interpolation check only.
        # The shared scorer accepts the earlier, flat pre-window reference.
        previous = original[source]
        counts = {a: previous['pre'][a]['below_two_steps'] for a in initial.ARMS}
        reference = {name: dict(previous, pre_below_two=counts)}
        row = screen.score(root/name,dict(batch,selected_mm=selected),pin,reference,None)
        row['group'] = 'alternate' if name in (run.PLUS,run.MINUS) else 'control'
        rows.append(row)
    return dict(id=run.SPEC['id'],batch_sha256=pin,comparison_sha256=sha(path),evidence_verified=True,
                verifier_sha256=sha(Path(__file__)),**summarize(rows,original),cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = verify(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        run.base.write(args.out,report)
    print({k:v for k,v in report.items() if k!='cases'})
