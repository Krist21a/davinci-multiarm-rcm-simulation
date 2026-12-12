"""Factorial test of a measured PSM1 reserve trigger and late unloading rate."""
from pathlib import Path

import numpy as np

import run_bilateral_reseat_v1 as prior
from run_bilateral_reseat_v1 import ROOT, base, check, parent, pilot, policy

SPEC = ROOT/'config/task/bilateral_reserve_v1.json'
REFERENCE = ROOT/'validation/task/bilateral_reseat_v1/summary.json'
RESULT = ROOT/'validation/task/bilateral_reserve_v1/summary.json'


def marginal(margins, layer_m):
    check(np.isfinite(layer_m) and layer_m > 0 and np.isfinite(margins).all()
          and all(0 < x < 500*layer_m for x in margins), 'invalid reserve')
    return len(margins) >= 2 and sorted(margins)[-2] < .10*(1000*layer_m)


def unloading(active, closures, tick, pull, strain, cfg):
    check(np.isfinite([pull, strain]).all(), 'nonfinite state')
    if (active and closures == 3 and tick in (25, 28) and pull <= .050
            and strain-cfg['target'] > cfg['deadband']):
        return min(.0125, cfg['max_step_mm'])
    return cfg['max_step_mm']


def score_key(cases):
    """Each candidate must clear both criteria on all four development cases."""
    if len(cases) != 4 or not all(c['reserve_pass'] for c in cases):
        return None
    worst = max(max(c['fourth'][key] for key in ('after_open_mm', 'residual_mm', 'tip_error_mm'))
                for c in cases)
    check(np.isfinite(worst) and 0 <= worst < .05, 'invalid endpoint score')
    return worst


def select(rows, modes):
    ranking = []
    for index, (name, flags) in enumerate(modes.items()):
        group = [r for r in rows if r['group'] == name]
        check(len(group) == 4 and len({r['source'] for r in group}) == 4, 'incomplete group')
        error = score_key(group)
        if error is not None and name != 'baseline':
            ranking.append((sum(flags), error, index, name))
    return min(ranking)[-1] if ranking else None


def manifest(evidence=None):
    spec, ref = base.load(SPEC), base.load(REFERENCE)
    batch = prior.manifest()
    check(base.sha256(REFERENCE) == spec['parent_sha256'] and ref['id'] == spec['parent']
          and ref['evidence_verified'] and ref['batch_sha256'] == parent.digest(batch), 'parent drift')
    modes = spec['modes']
    check(spec['threshold_fraction'] == .10 and spec['late_step_mm'] == .0125
          and spec['goal_margin_mm'] == .05, 'unregistered limits')
    selected = 'combined'
    if evidence is not None:
        report = base.load(evidence)
        check(report['id'] == spec['id'] and report['stage'] == 'factorial' and report['evidence_verified']
              and report['batch_sha256'] == parent.digest(manifest()) and report['reproduced'] == 8
              and report['selected'] == select(report['cases'], modes), 'unverified development comparison')
        selected = report['selected'] or 'reserve'
        batch['development_sha256'] = base.sha256(evidence)
    cases, offsets, placements = {}, {}, {}

    def add(name, source, mode, group, delta=0.):
        check(name not in cases and abs(delta) <= .025, 'invalid slot')
        cases[name] = batch['cases'][source]
        offsets[name] = batch['offsets'][source]
        pos = batch['placements'][source]['offset_mm']
        placements[name] = dict(source=source, offset_mm=round(pos+delta, 9), perturb_mm=delta,
                                variant=mode, group=group, flags=modes[mode])

    for name in spec['controls']:
        add(name, name, selected, 'control')
    if evidence is None:
        for mode in ('reserve', 'rate', 'combined', 'baseline'):
            for key in spec['pairs']:
                for sign in ('plus', 'minus'):
                    source = key+'_'+sign
                    add(mode+'_'+source, source, mode, mode)
    else:
        for pair in spec['challenge_pairs']:
            for suffix, sign in [('plus', 1), ('minus', -1)]:
                name = pair['name']+'_'+suffix
                layer = pair['layer_mm']*.001
                check(name not in batch['cases'] and layer >= .00055, 'invalid challenge')
                batch['cases'][name] = dict(fault='slip', layer_m=layer, friction=pair['friction'],
                                            depth_mm=pair['depth_mm'], offset_v_mm=sign*pair['slip_mm'])
                batch['offsets'][name] = batch['offsets']['nominal']
                shift = prior.previous.shift(layer, pair['depth_mm'], batch['selected_mm'])
                batch['placements'][name] = dict(offset_mm=shift)
                add(name, name, selected, 'near' if pair['extra_shift_mm'] else 'fresh', pair['extra_shift_mm'])
    check(len(cases) == (20 if evidence is None else 12), 'missing scheduled cases')
    batch.update(cases=cases, offsets=offsets, placements=placements, reserve_study=spec,
                 stage='factorial' if evidence is None else 'stress',
                 reserve_pins={p.name: base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch


class Trial(prior.Trial):
    def qualify_depth(self):
        super().qualify_depth()
        entry = self.r['checkpoints']['entry']
        with np.load(self.w.args.out/'psm1_entry.npz', allow_pickle=False) as z:
            data = policy.supports(z['nodes'].reshape(14, 24, 3), entry['contacts'],
                                   z['u'], z['v'], self.grip['layer_m'])
        points = data['psm1']
        low = marginal([p['margin_mm'] for p in points], self.grip['layer_m'])
        reposition, rate = self.r['placement']['flags']
        self.rate_active = low and rate
        self.r['reserve'] = dict(points=points, marginal=low, rate_active=self.rate_active,
                                 correction=low and reposition)
        if not low or not reposition:
            return
        check(not self.log['actions'], 'depth correction already used')
        plan = policy.correction(self.w.args.out/'psm1_entry.npz', self.grip['arms']['psm1'],
                                 self.grip['layer_m'], self.adapt['depth_increment_mm'])
        self.log['reseat'] = plan
        check(len(plan['projected_ids']) >= 2, 'insufficient forecast coverage')
        self.reseat(plan)

    def update(self, frame):
        cfg = self.cfg
        ceiling = unloading(self.rate_active, self.port.closures, self.tick, self.pull, frame['strain'], cfg)
        self.cfg = dict(cfg, max_step_mm=ceiling)
        try:
            super().update(frame)
        finally:
            self.cfg = cfg
        self.r['decisions'][-1]['reserve_limit_mm'] = ceiling


def worker(port, jobs):
    original = parent.Trial
    try:
        parent.Trial, prior.previous.endpoint = Trial, prior.endpoint
        return parent.worker(port, jobs)
    finally:
        parent.Trial, prior.previous.endpoint = original, prior.old_endpoint


if __name__ == '__main__':
    parser = pilot.parser()
    parser.add_argument('--development', type=Path)
    args = parser.parse_args()
    pilot.collect(args, manifest(args.development), worker)
