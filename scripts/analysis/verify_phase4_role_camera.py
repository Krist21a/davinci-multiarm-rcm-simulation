"""Preserve the tested camera-only copy and add the original full narrow resolution."""
from pathlib import Path
from unittest.mock import patch

import verify_phase4_hold_camera as base
from verify_phase4_hold_camera import ROOT,DATA,read,sha,check,local,WORK

ID = 'phase4_role_stream_v1'
BUILD = DATA/(ID+'_build')
AUX = ROOT/'scripts/task/phase4_role_capture.lua'
COMBINED = BUILD/'combined.lua'
SIZES = (*base.SIZES,(2560,1920))


def source():
    raw = base.source()
    token = b'n != 1280*960)'
    check(raw.count(token)==1,'unexpected size predicate')
    return raw.replace(token,b'n != 1280*960 && n != 2560*1920)')


def script():
    return WORK.read_bytes()+b'\n'+AUX.read_bytes()


def plan():
    design,compiler,lib = base.plan()
    check(BUILD.drive.upper()=='F:' and BUILD.resolve()==BUILD
          and SIZES==((1152,1088),(1280,960),(2560,1920)),'wrong camera registration')
    for p in (Path(__file__),AUX):
        design['sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    design.update(id=ID,sizes=[list(s) for s in SIZES],acceptance='Require byte-exact RGB and depth at '
                  'all three fixed resolutions. Reject wrong nonce, short RGB, short depth and duplicate '
                  'publication at each size. One retained WORK script plus the ordered role shutter.')
    return design,compiler,lib


def verify(pin):
    start,summary = [BUILD/(k+'.json') for k in ('start','summary')]
    check(sha(summary)==pin and read(start)==plan()[0] and (BUILD/local.SOURCE.name).read_bytes()==source()
          and COMBINED.read_bytes()==script(),'changed native transfer')
    binary = sha(BUILD/local.DLL)
    expected = [dict(width=w,height=h,bytes=7*w*h,exact=True,rejected=4) for w,h in SIZES]
    check(read(summary)==dict(start=sha(start),binary=binary,script=sha(COMBINED),cases=expected),
          'unverified transfer')
    return binary


if __name__=='__main__':
    design = plan()
    raw = source()
    with patch.multiple(base,BUILD=BUILD,COMBINED=COMBINED,SIZES=SIZES,source=lambda:raw,
                        plan=lambda:design,script=script):
        base.build()
    verify(sha(BUILD/'summary.json'))
