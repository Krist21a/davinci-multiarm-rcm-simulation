"""Size-limited camera transport for the central narrow REVIEW window."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_entry_bind as previous
from run_phase4_entry_bind import DATA,ROOT,read,sha,check
import phase4_narrow_window as roi
from verify_phase4_role_camera import base,local

ID = 'phase4_entry_window_v1'
BUILD = DATA/(ID+'_build')
COMBINED = BUILD/'combined.lua'
SIZES = (*base.SIZES,roi.VIEW[:2])
original = previous.script


def script():
    source = original()
    old = b'width=2560,height=1920,angle=math.rad(20)'
    new = f'width={roi.VIEW[0]},height={roi.VIEW[1]},angle={roi.ANGLE!r}'.encode('ascii')
    check(source.count(old)==1,'changed REVIEW optics')
    return source.replace(old,new)


def source():
    raw = base.source()
    token = b'n != 1280*960)'
    check(raw.count(token)==1,'changed size check')
    return raw.replace(token,b'n != 1280*960 && n != 1728*1280)')


def plan():
    design,compiler,lib = base.plan()
    check(SIZES==((1152,1088),(1280,960),(1728,1280)) and BUILD.resolve()==BUILD
          and BUILD.drive.upper()=='F:','wrong camera or volume')
    paths = (Path(__file__),Path(roi.__file__),Path(previous.__file__),Path(previous.build.__file__),
             previous.build.AUX,previous.SPEC)
    design['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    design.update(id=ID,sizes=[list(s) for s in SIZES],view=list(roi.VIEW),angle=roi.ANGLE,
                  acceptance='Exact native colour and depth bytes for all three sizes. Reject wrong nonce, '
                  'shortened colour, shortened depth and repeated publication. Only change the size predicate '
                  'and the camera intrinsics of the second post-WORK lens. No image generation or inference.')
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
