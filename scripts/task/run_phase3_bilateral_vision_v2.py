"""Apply a passive thick-sheet print fix to a fresh, identical paired screen."""
from hashlib import sha256
from pathlib import Path

import run_phase3_bilateral_vision as first
from run_phase3_bilateral_vision import ROOT, base, check, optics, pilot, write

SPEC = first.SPEC.with_name('phase3_bilateral_vision_v2.json')
RIM = ROOT/'src/tissue/bilateral_marked_rim_v2.lua'


def registration():
    batch, change = first.registration(), base.load(SPEC)
    check(optics.digest(batch) == change['previous_registration_sha256'], 'initial screen drift')
    batch['joint'].update(change)
    batch['joint_sources'].update({p.name: base.sha256(p) for p in (SPEC, RIM, Path(__file__))})
    batch['print_sha256'] = sha256((first.overlay()+'\n'+RIM.read_text(encoding='ascii')).encode()).hexdigest()
    return batch


def worker(port, jobs):
    # Confined to this worker. The v1 launcher and native scene remain pinned.
    plain = first.overlay
    try:
        first.overlay = lambda: plain()+'\n'+RIM.read_text(encoding='ascii')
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
