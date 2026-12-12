"""Phase 2.13: check lateral support and first-step transfer without extra probe motion."""
from pathlib import Path
import shutil

import numpy as np

import bilateral_adaptive_policy as adaptive
import run_bilateral_reserve_guard_v1 as guard
from run_bilateral_reserve_guard_v1 import base, check, parent, pilot, prior, study

SPEC = study.ROOT/'config/task/bilateral_transfer_v1.json'
RESULT = study.ROOT/'validation/task/bilateral_transfer_v1/summary.json'


def manifest():
    config = base.load(SPEC)
    batch = study.manifest(study.RESULT)
    check(base.sha256(guard.STRESS) == config['stress_sha256']
          and parent.digest(batch) == base.load(guard.STRESS)['batch_sha256'], 'source study mismatch')
    names = config['cases']
    check(len(set(names)) == len(names) == 8 and set(config['controls']) < set(names), 'invalid pilot')
    for key in ('cases', 'offsets', 'placements'):
        batch[key] = {n: batch[key][n] for n in names}
    batch.update(stage='uncut', transfer=config, transfer_pins={
        src.name: base.sha256(src) for src in (SPEC, Path(guard.__file__), Path(__file__))})
    return batch


def one_sided(values):
    check(all(np.isfinite(x) for x in values), 'invalid support position')
    return len(values) >= 2 and (min(values) > 0 or max(values) < 0)


def probe_action(attempt, first, final, mm, fraction):
    check(attempt in (0, 1) and mm == .05 and fraction == .9, 'unexpected probe schedule')
    check(set(first) == {'psm1', 'psm3'} and all(np.isfinite(x) for x in first.values()), 'invalid first step')
    side = adaptive.deficient(final, mm*.8)
    return 'psm3' if (attempt == 0 and side is None and first['psm3'] < mm*fraction and final['psm3'] < mm) else side


class Trial(guard.Trial):
    def qualify_depth(self):
        super().qualify_depth()
        points = self.r['reserve']['points']
        with np.load(self.w.args.out/'psm1_entry.npz', allow_pickle=False) as z:
            ids = [p['node'] for p in points]
            offsets = (z['nodes'][ids]-z['tcp'][:, 3])@z['v']*1000
        recenter = one_sided(offsets) and not self.log['actions']
        self.r['transfer'] = dict(edge_mm=offsets.tolist(), recenter=recenter, observations=[])
        if recenter:
            plan = study.policy.correction(self.w.args.out/'psm1_entry.npz', self.grip['arms']['psm1'],
                                           self.grip['layer_m'], self.adapt['depth_increment_mm'])
            check(len(plan['projected_ids']) >= 2, 'insufficient projected support')
            self.log['reseat'] = plan
            self.reseat(plan)

    def probe(self, attempt):
        # Keep the original two physical steps. A retry never inherits the first candidate's samples.
        name = f'candidate_{attempt}'
        self.sample(name, True, 0)
        candidate = self.r['checkpoints'][name]
        self.reference(candidate['contacts'])
        before = pilot.live.grip.sheet(self.w)
        self.phase('preload')
        self.w.on_step = self.track
        self.edges_pose(1., self.r['pull_m']/4)
        self.positions(self.adapt['probe_mm'])
        self.interlock()
        first, final = {}, {}
        for arm, sign in parent.cut.SIDES.items():
            ids = sorted(self.refs[arm].keys() & {c['node'] for c in self.r['monitor'][0]['contacts'][arm]})
            first[arm] = adaptive.transport(before, self.raw[0][0], ids, sign*self.w.u)
            final[arm] = adaptive.transport(before, self.raw[1][0], sorted(self.common[arm]), sign*self.w.u)
        check(self.spec['transport_min_fraction'] == .8, 'transport gate changed')
        side = probe_action(attempt, first, final, self.adapt['probe_mm'],
                            self.adapt['coordination']['margin_fraction'])
        self.r['transfer']['observations'].append(first)
        self.log['probes'].append(dict(name=name, moved_mm=final, deficient=side))
        if not side:
            self.r['checkpoints']['closed'] = candidate
            for arm in parent.cut.SIDES:
                shutil.copyfile(self.w.args.out/f'{arm}_{name}.npz', self.w.args.out/f'{arm}_closed.npz')
            return before
        self.w.on_step = None
        check(attempt == 0, 'repeat probe transfer failed')
        self.log['rejected_probe'] = dict(monitor=self.r['monitor'], tracking=self.r['tracking'])
        self.log['steps'].extend(dict(stage='probe', t=f['time_s']) for f in self.r['monitor'])
        self.extra.extend(self.raw)
        self.r['monitor'], self.r['tracking'], self.raw, self.frames = [], [], [], []
        self.adjust(side, 'probe')
        return None


def worker(port, jobs):
    original = parent.Trial
    try:
        parent.Trial = Trial
        return pilot.worker(port, jobs)
    finally:
        parent.Trial = original


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), manifest(), worker)
