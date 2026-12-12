"""Frozen bilateral policy on previously unused, signed test conditions."""
from pathlib import Path

import run_bilateral_demo_v2 as demo
from run_bilateral_demo_v2 import audit, base, check, motion, parent, pilot, study

SPEC = study.ROOT/'config/task/bilateral_holdout_v1.json'
RESULT = study.ROOT/'validation/task/bilateral_holdout_v1/summary.json'


def manifest():
    spec = base.load(SPEC)
    ref = base.load(demo.RESULT)
    check(base.sha256(demo.RESULT) == spec['milestone_sha256'] and ref['milestone_verified']
          and ref['batch_sha256'] == parent.digest(demo.manifest('milestone')), 'milestone drift')
    batch = motion.manifest()
    cases, offsets, placements = {}, {}, {}
    for pair, slot in spec['pairs'].items():
        layer = slot['layer_mm']*.001
        depth = slot['depth_mm']
        shift = motion.prior.previous.shift(layer, depth, batch['selected_mm'])
        for sign, suffix in [(1, 'plus'), (-1, 'minus')]:
            name = pair+'_'+suffix
            case = dict(fault='slip', layer_m=layer, friction=slot['friction'], depth_mm=depth,
                        offset_v_mm=sign*slot['slip_mm'])
            check(case not in batch['cases'].values() and name not in batch['cases'], 'development overlap')
            cases[name] = case
            offsets[name] = batch['offsets']['nominal']
            placements[name] = dict(source=name, offset_mm=shift, perturb_mm=0, variant='reserve',
                                    group='fresh', flags=[True, False])
    check(len(cases) == 4 and len({tuple(c.values()) for c in cases.values()}) == 4, 'holdout grid')
    batch.update(stage='holdout', cases=cases, offsets=offsets, placements=placements, holdout=spec,
                 holdout_pins={p.name: base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch


def summarize(rows, batch):
    check([r['name'] for r in rows] == list(batch['cases']), 'holdout replaced or incomplete')
    counts, pairs = {}, {}
    for r in rows:
        slot = batch['cases'][r['name']]
        check(r['fault'] == slot['fault'] and r['offset_v_mm'] == slot['offset_v_mm']
              and abs(r['layer_mm']-1000*slot['layer_m']) < 1.e-9 and r['depth_mm'] == slot['depth_mm']
              and r['friction'] == slot['friction'], 'different disturbance')
        counts[r['name']] = audit.v1.valid_row(r)
    by_name = {r['name']: r for r in rows}
    for key in batch['holdout']['pairs']:
        a, b = [by_name[key+'_'+suffix] for suffix in ('plus', 'minus')]
        check(a['setup'] == b['setup'] and a['prefix'] == b['prefix']
              and a['offset_v_mm'] == -b['offset_v_mm'] > 0, 'non-matching preparation')
        pairs[key] = int(counts[a['name']])+int(counts[b['name']])
    return dict(scheduled=len(rows), qualified=sum(counts.values()), by_pair=pairs, target_met=all(counts.values()))


def verify(root):
    batch = manifest()
    _, pin = audit.v1.initial.sources(root, batch)
    rows = [audit.score(root/name, batch, pin) for name in batch['cases']]
    return dict(id=batch['holdout']['id'], batch_sha256=pin, evidence_verified=True,
                **summarize(rows, batch), cases=rows)


if __name__ == '__main__':
    parser = pilot.parser()
    parser.description = __doc__
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    if not args.summary:
        pilot.collect(args, manifest(), motion.worker)
    else:
        proof = verify(args.out)
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        base.write(args.summary, proof)
        print({k: proof[k] for k in ('scheduled', 'qualified', 'by_pair', 'target_met')})
        raise SystemExit(0 if proof['target_met'] else 1)
