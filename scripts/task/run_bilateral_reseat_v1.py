"""Phase 2.11. One budgeted pre-probe reseat and fourth-cut return-motion evaluation."""
from pathlib import Path

import numpy as np

import bilateral_reseat_policy as policy
import run_bilateral_initial_cut_v1 as previous
from run_bilateral_initial_cut_v1 import ROOT, base, check, parent, pilot

SPEC = ROOT/'config/task/bilateral_reseat_v1.json'
REFERENCE = previous.RESULTS/'summary.json'
DIAGNOSTIC = previous.RESULTS/'alternate.json'
grip = parent.previous.grip
old_endpoint = previous.endpoint


def manifest():
    spec = base.load(SPEC)
    ref, alternate = base.load(REFERENCE), base.load(DIAGNOSTIC)
    batch = previous.manifest()
    check(base.sha256(REFERENCE) == spec['parent_sha256'] and ref['id'] == spec['parent']
          and ref['batch_sha256'] == parent.digest(batch) and ref['evidence_verified']
          and base.sha256(DIAGNOSTIC) == spec['diagnostic_sha256'] and alternate['target_met']
          and alternate['comparison_sha256'] == spec['parent_sha256'], 'unverified parent')
    cases = batch['cases']
    for group in spec['new_pairs']:
        for sign, suffix in ((1, 'plus'), (-1, 'minus')):
            name = group['name']+'_'+suffix
            check(name not in cases, 'duplicate slot')
            cases[name] = dict(fault='slip', layer_m=group['layer_mm']*.001, friction=group['friction'],
                               depth_mm=group['depth_mm'], offset_v_mm=sign*group['slip_mm'])
            batch['offsets'][name] = batch['offsets']['nominal']
    check(len(cases) == 32, 'wrong grid')
    order = ['nominal', 'test_d_plus', 'test_d_minus', 'test_c_minus']
    batch['cases'] = {name: cases[name] for name in order+[n for n in cases if n not in order]}
    for name in batch['cases']:
        setting, _ = parent.settings(batch, name)
        choices = dict(batch['selected_mm'], deep=-.25-.05*float(np.clip(11-20000*setting['layer_m'], 0., 1.)))
        offset = previous.shift(setting['layer_m'], setting['arms']['psm1']['depth_mm'], choices)
        batch['placements'][name] = dict(source=name, offset_mm=offset)
    batch.update(stage='reseat', reseat=spec, reseat_pins={p.name: base.sha256(p)
                 for p in (SPEC, Path(__file__), Path(policy.__file__))})
    return batch


def endpoint(first, before, after, v, limit):
    return policy.lead(first, before, after, v, limit, *old_endpoint(first, before, after, v, limit))


class Trial(previous.Trial):
    def inspect_contacts(self, stage):
        snapshot = self.w.args.out/('psm1_'+stage+'.npz')
        contacts = self.r['checkpoints'][stage]['contacts']
        ids = policy.deep_ids(snapshot, contacts, self.grip['layer_m'])
        self.log.setdefault('deep_observations', []).append(dict(stage=stage, ids=ids))
        return ids

    def qualify_depth(self):
        # The original depth gate consumes the same single retry for shallow entries.
        super().qualify_depth()
        ids = self.inspect_contacts('entry')
        if self.log['actions']:
            return
        if not policy.needs_reseat(ids, False):
            return
        p = self.grip['arms']['psm1']
        plan = policy.correction(self.w.args.out/'psm1_entry.npz', p, self.grip['layer_m'],
                                 self.adapt['depth_increment_mm'])
        self.log['reseat'] = plan
        check(len(plan['projected_ids']) >= 2, 'no opposed reseat footprint')
        self.reseat(plan)

    def reseat(self, plan):
        w, arm = self.w, 'psm1'
        p = self.grip['arms'][arm]
        self.interlock()
        check(not self.log['actions'] and self.adapt['depth_retries'] == 1, 'no depth retry left')
        self.adjust_arm = arm
        event = dict(kind='reseat', arm=arm, start=len(self.extra), previous=p['depth_mm'],
                     previous_shift=p['shift_mm'], target=plan['depth_mm'], target_shift=plan['shift_mm'])
        self.log['actions'].append(event)
        print('Reseat', self.r['scenario'], event, flush=True)
        w.on_step = self.record_transition
        try:
            self.adjust_stage = 'open'
            self.aperture_one(arm, self.grip['open_rad'])
            w.steps(2)
            self.adjust_stage = 'advance'
            origin = grip.matrix(w, arm+'_tcp')[:, 3]
            self.edge[arm] = self.edge[arm]+.001*(plan['shift_mm']-p['shift_mm'])*w.v
            p.update(depth_mm=plan['depth_mm'], shift_mm=plan['shift_mm'])
            goal = self.target(arm, 0.)
            check(np.linalg.norm(goal-origin) <= .00070+1e-10, 'reseat beyond budget')
            for point in np.linspace(origin, goal, 3)[1:]:
                grip.pose(w, arm, point, self.axis[arm], self.normal)
                check(np.linalg.norm(grip.matrix(w, arm+'_tcp')[:, 3]-point) < 1e-5, 'reseat readback')
                w.steps(2)
            self.adjust_stage = 'close'
            for angle in (.035, .020, .016, p['close_rad']):
                self.aperture_one(arm, angle)
                w.steps(2)
            event['end'] = len(self.extra)
            self.positions(0.)
        finally:
            w.on_step = None

    def sample(self, name, holding, expected=None):
        result = super().sample(name, holding, expected)
        if name.startswith('candidate_'):
            policy.needs_reseat(self.inspect_contacts(name), True)
        return result

    def track(self):
        super().track()
        if self.r['phase'] == 'preload':
            observed = policy.supports(self.raw[-1][0], self.r['monitor'][-1]['contacts'],
                                       self.w.u, self.w.v, self.grip['layer_m'])
            check(all(len(points) >= 2 for points in observed.values()), 'two deep points lost during preload')


def worker(port, jobs):
    # Only this worker's fourth approach uses the supplemental decision.
    original = parent.Trial
    try:
        parent.Trial, previous.endpoint = Trial, endpoint
        return parent.worker(port, jobs)
    finally:
        parent.Trial, previous.endpoint = original, old_endpoint


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), manifest(), worker)
