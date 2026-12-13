"""Registered ECM-facing print on the negative side of the bilateral coupon."""
from hashlib import sha256
from pathlib import Path

import run_phase3_bilateral_vision_v2 as second
from run_phase3_bilateral_vision_v2 import ROOT, base, check, first, optics, pilot, write

SPEC = first.SPEC.with_name('phase3_bilateral_vision_v3.json')
FACE = ROOT/'src/tissue/bilateral_marked_face_v3.lua'


def renderer():
    rim = second.RIM.read_text(encoding='ascii')
    start, end = '            for i=top+1,#surface do', '            local rim=#indices+1'
    check(rim.count(start) == rim.count(end) == 1, 'unexpected rim layout')
    return rim[:rim.index(start)]+FACE.read_text(encoding='ascii')+rim[rim.index(end):]


def registration():
    batch, change = second.registration(), base.load(SPEC)
    check(optics.digest(batch) == change['previous_registration_sha256'], 'second screen drift')
    batch['joint'].update(change)
    batch['joint_sources'].update({p.name: base.sha256(p) for p in (SPEC, FACE, Path(__file__))})
    batch['print_sha256'] = sha256((first.overlay()+'\n'+renderer()).encode()).hexdigest()
    return batch


def worker(port, jobs):
    plain = first.overlay
    try:
        first.overlay = lambda: plain()+'\n'+renderer()
        return first.worker(port, jobs)
    finally:
        first.overlay = plain


if __name__ == '__main__':
    args = pilot.parser().parse_args()
    plan = registration()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    write(root/'registration.json', plan)
    for mode in plan['joint']['modes']:
        args.out = root/mode
        pilot.collect(args, dict(plan, mode=mode), worker)
