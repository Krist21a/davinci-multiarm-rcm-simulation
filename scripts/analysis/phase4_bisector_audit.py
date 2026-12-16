"""Reconstruct every closed decision and separately score the optical and fixture conventions."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_near_stage_audit as parent
from phase4_near_stage_audit import (verify,emit,sha,check,archive,shutter,host,window,CLOSE,
                                     SLOTS,geo,stage)
import phase4_bisector as control
import phase4_bisector_observer as eye
import phase4_near_sweep as fixture

original = parent.grade_point


def grade_point(tag,decision,ref,frame,model,actual=None):
    out = original(tag,decision,ref,frame,model,actual)
    out['chord_deg'] = decision['disagreement_deg']
    if tag in CLOSE:
        pose = geo.array(actual,(3,4))
        angles = control.alignment(model,pose,ref,*frame[:2])
        compare = fixture.directions(model,pose,*frame[:2])
        out.update(angles=angles,fixture=compare,observed=decision['image_angles'],
                   accurate=bool(out['accurate'] and angles['admissible'] and compare['tool']
                                 and decision['image_angles']['admissible']
                                 and decision['fk_angles']['admissible']))
    return out


def summarize(grades):
    stats = parent.summarize(grades)
    held = [r for run in grades.values() for tag,r in run['observations'].items()
            if tag in CLOSE and 'angles' in r]
    angles = ('shaft_deg','hinge_deg','blade_deg','lateral_mm')
    peaks = {k:max((r['angles'][k] for r in held),default=None) for k in angles}
    stats.update(optical=sum(r['angles']['admissible'] for r in held),
                 fixture=sum(r['fixture']['blade'] for r in held),
                 q5_directions=sum(r['fixture']['tool'] for r in held),
                 physical_max=peaks,open_checks=0,advance_authority=False,
                 max_chord_deg=max((max(r['chord_deg']) for slot in grades.values()
                                    for r in slot['observations'].values() if 'chord_deg' in r),default=None))
    stats['passed'] = bool(stats['passed'] and stats['optical']==stats['q5_directions']==8
                           and stats['max_chord_deg']<=2.)
    return stats


def score(experiment,pin):
    batch = verify(experiment,pin)
    out = experiment.OUT/'audit'
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          patch.object(parent,'Sequence',control.Sequence),patch.object(parent,'grade_point',grade_point),
          eye.channel(archive.constants()) as camera):
        grades = {k:parent.audit(experiment.OUT/k,batch,camera) for k in SLOTS}
    stats = summarize(grades)
    verify(experiment,pin)
    out.mkdir(exist_ok=False)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(stats,scores=sha(out/'scores.json'),lock=pin,
                                 start=sha(experiment.OUT/'registration.json'),audit=sha(Path(__file__))))
    print(stats,flush=True)
