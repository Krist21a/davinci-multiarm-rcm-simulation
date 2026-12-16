"""A size-restricted sensor transport for the two native windows and retained WORK lens."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_station_packet as stage
from run_phase4_station_packet import ROOT,HOME,DATA,read,sha,check
import phase4_wide_window as window
import verify_phase4_narrow_window_camera as previous
from verify_phase4_narrow_window_camera import base,local

ID = 'phase4_wide_window_v1'
BUILD = DATA/(ID+'_build')
COMBINED = BUILD/'combined.lua'
SIZES = (previous.SIZES[0],window.VIEW[:2],previous.SIZES[2])
ORIGINAL = stage.script
OPTICAL = 'c333d3b1a5b066e499a35b2bdcaf7db2e8580e3f901fd70519333da0ca4324cc'


def script():
    source = ORIGINAL()
    old = b'local wide = {width=1280,height=960,angle=math.rad(70),omit=true}'
    new = f'local wide = {{width=512,height=512,angle={window.ANGLE!r},omit=true}}'.encode('ascii')
    check(source.count(old)==1,'wide shutter changed')
    return source.replace(old,new)


def source():
    raw = previous.source()
    old = b'n != 1280*960'
    check(raw.count(old)==1,'size predicate changed')
    return raw.replace(old,b'n != 512*512')


def plan():
    design,compiler,lib = previous.plan()
    window.verify_camera(*window.VIEW)
    proof = HOME/ID/'summary.json'
    check(SIZES==((1152,1088),(512,512),(1728,1280)) and BUILD.resolve()==BUILD and BUILD.drive.upper()=='F:'
          and sha(proof)==OPTICAL and read(proof)['passed'] and read(proof)['matched']==378,
          'unverified geometry or prior replay')
    files = [Path(__file__),Path(stage.__file__),Path(stage.AFTER.__file__),Path(previous.__file__),
             Path(window.__file__),proof,stage.SPEC,HOME/stage.ID/'registration.json']
    design['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    design.update(id=ID,sizes=[list(s) for s in SIZES],view=list(window.VIEW),angle=window.ANGLE,
                  acceptance='Require exact transfer of every RGB and depth byte at all three sizes. '
                  'Reject wrong nonce, shortened color or depth and repeated publication. Change only '
                  'the wide sensor size and its field of view, preserving central rays at native pitch.')
    return design,compiler,lib


def verify(pin):
    start,summary = BUILD/'start.json',BUILD/'summary.json'
    check(sha(summary)==pin and read(start)==plan()[0] and (BUILD/local.SOURCE.name).read_bytes()==source()
          and COMBINED.read_bytes()==script(),'changed camera')
    binary = sha(BUILD/local.DLL)
    cases = [dict(width=w,height=h,bytes=7*w*h,exact=True,rejected=4) for w,h in SIZES]
    check(read(summary)==dict(start=sha(start),binary=binary,script=sha(COMBINED),cases=cases),
          'unverified transport')
    return binary


if __name__=='__main__':
    design = plan()
    raw = source()
    sealed = script()
    with patch.multiple(base,BUILD=BUILD,COMBINED=COMBINED,SIZES=SIZES,source=lambda:raw,
                        plan=lambda:design,script=lambda:sealed):
        base.build()
    verify(sha(BUILD/'summary.json'))
