"""Contiguous binary packet fix for the stopped, zero-inference visibility study."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_hold_visibility as first
from phase4_hold_visibility import ROOT,read,sha,require,optics,summarize,stage,check,inspect,color

ID = 'phase4_hold_visibility_v2'
OUT = first.OUT.parent/ID
HOME = ROOT/'validation/task'/first.ID
PIN = 'b71d88b08f3c2ae8aca5948ddccf2d54c987d151f4a029462ef17c385b9c2b36'
original = first.registration
previous = first.OUT


def packet(frame,lens,blank):
    meta,pixels = frame
    rgb,z = lens.sample(pixels,None)
    require(z is pixels[1],'changed depth')
    if blank:
        z = np.zeros_like(z)
    crop = tuple(np.ascontiguousarray(a[224:736,384:896]) for a in (rgb,z))
    return crop,dict(stamp=meta['stamp'],source=meta['sha256'],digest=optics.fingerprint(crop))


def registration():
    plan = original()
    require(sha(HOME/'start.json')==PIN==sha(previous/'start.json')
            and list(previous.iterdir())==[previous/'start.json'] and plan==read(HOME/'start.json'),
            'changed failed start')
    paths = [Path(__file__),HOME/'start.json']
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(plan,id=ID,failed_start=PIN,
                repair='First attempt stopped at the first crop hash before transmission. Copy each '
                       'unmodified crop to contiguous memory for the digest and transport. Same protocol.')


def run(pin=None):
    with patch.multiple(first,OUT=OUT,registration=registration,packet=packet):
        if pin is None:
            first.acquire()
        else:
            first.score(pin)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    run(cli.parse_args().lock)
