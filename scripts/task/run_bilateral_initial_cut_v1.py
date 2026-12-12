"""Cutting evaluation of the frozen uncut initial placements and opening observations."""
from copy import deepcopy
from pathlib import Path

import numpy as np

import run_bilateral_initial_reverse_v1 as reverse
import run_bilateral_initial_v1 as pilot
from run_bilateral_initial_v1 import ROOT, base, check, parent

SPEC = ROOT/'config/task/bilateral_initial_cut_v1.json'
RESULTS = ROOT/'validation/task/bilateral_initial_v1'
original_endpoint = parent.previous.policy.endpoint


def selected(spec):
    choices = {}
    for key, source in (('pilot',pilot), ('reverse',reverse)):
        path = RESULTS/(key+'.json')
        evidence = base.load(path)
        batch = source.manifest()
        check(base.sha256(path) == spec[key+'_sha256'] and evidence['evidence_verified']
              and evidence['id'] == batch['initial_study']['id']
              and evidence['batch_sha256'] == parent.digest(batch), 'uncut evidence mismatch')
        for family, offset in evidence['selected_mm'].items():
            if offset is not None:
                check(family not in choices and offset in batch['initial_study']['families'][family]['offsets_mm'],
                      'unregistered placement')
                choices[family] = offset
    check(set(choices) == {'thin','deep'}, 'incomplete pilot')
    return choices


def shift(layer_m, depth_mm, choices):
    check(np.isfinite([layer_m,depth_mm]).all() and min(layer_m,depth_mm)>0, 'invalid placement input')
    thin = np.clip((.55-layer_m*1000)/.05, 0., 1.)*choices['thin']
    blend = np.clip((depth_mm-3.4)/.2, 0., 1.)
    return round(float(thin+(choices['deep']-thin)*blend), 9)


def manifest():
    spec = base.load(SPEC)
    choices = selected(spec)
    batch = pilot.baseline()
    cases = batch['cases']
    for group in spec['holdouts']:
        for sign, suffix in ((1,'plus'),(-1,'minus')):
            name = group['name']+'_'+suffix
            check(name not in cases, 'reused name')
            cases[name] = dict(fault='slip',layer_m=group['layer_mm']*.001, friction=group['friction'],
                               depth_mm=group['depth_mm'],offset_v_mm=sign*group['slip_mm'])
            batch['offsets'][name] = batch['offsets']['nominal']
    check(len(cases)==28, 'incomplete trial grid')
    slots = {}
    for name in cases:
        grip,_ = parent.settings(batch,name)
        delta = shift(grip['layer_m'],grip['arms']['psm1']['depth_mm'],choices)
        slots[name] = dict(source=name,offset_mm=delta)
    paths = [SPEC,Path(__file__),Path(pilot.__file__),Path(reverse.__file__),pilot.SPEC]
    batch.update(stage='initial_cut',initial_study=spec,placements=slots,selected_mm=choices,
                 initial_pins={p.name:base.sha256(p) for p in paths})
    return batch


def endpoint(initial, before, after, v, advance_mm):
    # The original check rejects stale material before any new selection.
    target, record = original_endpoint(initial,before,after,v,advance_mm)
    remaining = after-initial
    if (record['refreshed'] and np.linalg.norm(remaining) < np.linalg.norm(before-initial)
            and remaining@(after-before) < 0):
        target = initial
        record.update(refreshed=False,returning=True,target_m=initial.tolist())
    return target,record


class Trial(parent.Trial):
    def guard(self, entry):
        if (self.failed == 'psm1' and self.stage == 'withdraw'
                and len(self.raw)-1 == self.r['events'][-1]['start']+16):
            check(not entry['contacts']['psm1'], 'still holding before relocation')
            self.grip = deepcopy(self.grip)
            self.grip['arms']['psm1']['shift_mm'] = 1.4
        super().guard(entry)

    def cut(self):
        # Bind the fourth endpoint in this simulator child only. Preserve the
        # frozen path, FK commands, measured tip checks and detailed logging.
        policy = parent.previous.policy

        def choose(*args):
            return (endpoint if self.port.closures == 3 else original_endpoint)(*args)

        try:
            policy.endpoint = choose
            return super().cut()
        finally:
            policy.endpoint = original_endpoint


def worker(port,jobs):
    original = parent.Trial
    try:
        parent.Trial = Trial
        return parent.worker(port,jobs)
    finally:
        parent.Trial = original


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(),manifest(),worker)
