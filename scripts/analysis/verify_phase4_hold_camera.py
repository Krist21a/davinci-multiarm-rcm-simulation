"""Verify two fixed native HOLD and WORK buffers before enabling the simulation."""
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import verify_phase4_window_camera as prior
from verify_phase4_window_camera import ROOT,DATA,local,read,write,sha,check,fixture,LuaRuntime

ID = 'phase4_hold_transport_v1'
BUILD = DATA/(ID+'_build')
WORK = ROOT/'scripts/task/phase4_retained_work.lua'
WIDE = ROOT/'scripts/task/phase4_hold_shutter.lua'
COMBINED = BUILD/'paired.lua'
SIZES = (prior.SIZE,(1280,960))


def source():
    raw = prior.source()
    match = b'(n != 1152*1088)'
    check(raw.count(match)==1,'changed size test')
    return raw.replace(match,b'(n != 1152*1088 && n != 1280*960)')


def plan():
    design,compiler,lib = prior.plan()
    check(BUILD.drive.upper()=='F:' and BUILD.resolve()==BUILD and SIZES==((1152,1088),(1280,960)),
          'wrong drive or camera')
    for p in (WORK,WIDE,Path(__file__)):
        design['sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    design.update(id=ID,sizes=[list(s) for s in SIZES],
                  acceptance='Both exact RGB and depth payloads. Reject wrong nonce, short depth, '
                             'short RGB and repeated publication for each resolution.')
    return design,compiler,lib


def script():
    return WORK.read_bytes()+b'\n'+WIDE.read_bytes()


def verify(pin):
    check(pin==sha(BUILD/'summary.json') and read(BUILD/'start.json')==plan()[0]
          and (BUILD/local.SOURCE.name).read_bytes()==source()
          and COMBINED.read_bytes()==script(),'changed transport')
    report = read(BUILD/'summary.json')
    expected = [dict(width=w,height=h,bytes=7*w*h,exact=True,rejected=4) for w,h in SIZES]
    check(report==dict(start=sha(BUILD/'start.json'),binary=sha(BUILD/local.DLL),
                       script=sha(COMBINED),cases=expected),'unverified buffer')
    return report['binary']


def build():
    design,compiler,lib = plan()
    check(fixture.capacity()>512.,'insufficient space')
    BUILD.mkdir(exist_ok=False)
    write(BUILD/'start.json',design)
    src,path = BUILD/local.SOURCE.name,BUILD/local.DLL
    for p,raw in ((src,source()),(COMBINED,script())):
        with p.open('xb') as f:
            f.write(raw)
    env = dict(os.environ,TEMP=str(BUILD),TMP=str(BUILD),TMPDIR=str(BUILD))
    subprocess.run([str(compiler),*design['flags'],str(src),str(lib),'-o',str(path)],check=True,env=env)
    binary = sha(path)
    with patch.object(local,'SIZES',SIZES):
        cases = [prior.previous.exercise(LuaRuntime(),path,*s) for s in SIZES]
    write(BUILD/'summary.json',dict(start=sha(BUILD/'start.json'),binary=binary,script=sha(COMBINED),cases=cases))
    pin = sha(BUILD/'summary.json')
    check(verify(pin)==binary,'build drift')
    print('seal',pin,cases)


if __name__=='__main__':
    build()
