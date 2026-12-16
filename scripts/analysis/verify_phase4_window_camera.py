"""Build a size-restricted camera transport for the fixed-pitch WORK window only."""
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

import verify_phase4_camera_local as previous
from verify_phase4_camera_local import (ROOT,DATA,PROJECTION,FLAGS,local,check,read,write,sha,fixture,LuaRuntime)

ID = 'phase4_window_work_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '9a35380c790bc417964cd88d7226d956efd8572818b2773062ceb5340657ad56'
BUILD = DATA/(ID+'_build')
LUA = ROOT/'scripts/task/phase4_window_shutter.lua'
SIZE = (1152,1088)


def source():
    control = ROOT/'validation/task/phase4_camera_local_v1/start.json'
    old = read(control)['sources']
    check(sha(SPEC) == PIN and read(SPEC)['work_size'] == list(SIZE)
          and sha(local.SOURCE) == old[local.SOURCE.relative_to(ROOT).as_posix()],'changed copy operation')
    raw = local.SOURCE.read_bytes()
    match = b'(n != 1920*1440 && n != 2560*1920)'
    check(raw.count(match) == 1,'unrecognized size predicate')
    return raw.replace(match,b'(n != 1152*1088)')


def plan():
    compiler = Path(shutil.which('g++'))
    lib = Path(LuaRuntime().description)
    baseline = read(PROJECTION)
    check(sha(SPEC) == PIN and sha(compiler) == baseline['compiler_sha256']
          and lib.name == 'lua.dll' and sha(lib) == baseline['lua_sha256'] and FLAGS == baseline['flags']
          and BUILD.drive.upper() == 'F:' and BUILD.resolve() == BUILD,'changed build or volume')
    files = (SPEC,Path(__file__),Path(previous.__file__),local.SOURCE,local.LUA,LUA,
             Path(local.__file__),PROJECTION,ROOT/'scripts/tests/test_lua_safety.py')
    return dict(sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},compiler=sha(compiler),
                runtime=sha(lib),flags=[*FLAGS,'-Werror'],protocol=PIN),compiler,lib


def verify(pin):
    check(pin == sha(BUILD/'summary.json') and read(BUILD/'start.json') == plan()[0]
          and (BUILD/local.SOURCE.name).read_bytes() == source(),'unverified window transport')
    report = read(BUILD/'summary.json')
    check(report['start'] == sha(BUILD/'start.json') and report['binary'] == sha(BUILD/local.DLL)
          and report['case'] == dict(width=SIZE[0],height=SIZE[1],bytes=7*SIZE[0]*SIZE[1],
                                    exact=True,rejected=4),'failed module check')
    return report['binary']


def build():
    design,compiler,lib = plan()
    raw = source()
    check(fixture.capacity() > 512.,'insufficient space')
    BUILD.mkdir(exist_ok=False)
    write(BUILD/'start.json',design)
    src,path = BUILD/local.SOURCE.name,BUILD/local.DLL
    with src.open('xb') as f:
        f.write(raw)
    env = dict(os.environ,TEMP=str(BUILD),TMP=str(BUILD),TMPDIR=str(BUILD))
    subprocess.run([str(compiler),*design['flags'],str(src),str(lib),'-o',str(path)],check=True,env=env)
    binary = sha(path)
    with patch.object(local,'SIZES',(SIZE,)):
        case = previous.exercise(LuaRuntime(),path,*SIZE)
    write(BUILD/'summary.json',dict(start=sha(BUILD/'start.json'),binary=binary,case=case))
    pin = sha(BUILD/'summary.json')
    check(verify(pin) == binary,'build drift')
    print(pin,case)


if __name__ == '__main__':
    build()
