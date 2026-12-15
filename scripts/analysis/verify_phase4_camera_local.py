"""Build and test the camera-only copy operation outside the simulator first."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','tests')]
import phase4_camera_local as local
from run_phase4_pixel_pipe import DATA,check,sha,read,write,fixture
from test_lua_safety import LuaRuntime
from phase4_projection import FLAGS

ID = 'phase4_camera_local_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'e3eb1087dd335cbece57005f8391879797cffb14a3f21b0c1622f7d2ec6e2f9a'
BUILD = DATA/(ID+'_build')
PROJECTION = ROOT/'validation/task/phase4_projection_v1/registration.json'


def exercise(rt,path,width,height):
    page = local.Buffer(width,height)
    try:
        name,nonce = page.request()
        n = width*height
        wrong = ('a' if nonce[0] != 'a' else 'b')+nonce[1:]
        rt.run(f"""
local publish=assert(package.loadlib('{path.as_posix()}','phase4_camera_local'))
local rgb=string.rep(string.char(0,129,254),{n})
local z=string.rep(string.char(17,0,141,252),{n})
local key,token='{name}','{nonce}'
assert(not publish(key,'{wrong}',rgb,z))
assert(not publish(key,token,rgb,z:sub(2)))
assert(not publish(key,token,rgb:sub(2),z))
assert(publish(key,token,rgb,z))
assert(not publish(key,token,rgb,z))
""")
        rgb,z = page.receive()
        check(rgb == bytes([0,129,254])*n and z == bytes([17,0,141,252])*n,'byte mismatch')
        return dict(width=width,height=height,bytes=7*n,exact=True,rejected=4)
    finally:
        page.close()


def sources():
    files = [Path(__file__),SPEC,PROJECTION,Path(local.__file__),local.SOURCE,local.LUA,
             ROOT/'scripts/task/phase4_projection.py',ROOT/'scripts/tests/test_lua_safety.py']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def build(out):
    compiler = Path(shutil.which('g++'))
    rt = LuaRuntime()
    lib = Path(rt.description)
    approved = read(PROJECTION)
    check(sha(SPEC) == PIN and read(SPEC)['id'] == ID and not BUILD.exists() and out.resolve() == BUILD
          and BUILD.resolve() == BUILD and BUILD.drive.upper() == 'F:' and fixture.capacity() > 160.
          and rt.lib is not None and lib.name == 'lua.dll' and sha(lib) == approved['lua_sha256']
          and sha(compiler) == approved['compiler_sha256'] and FLAGS == approved['flags'],'build drift')
    plan = dict(sources=sources(),compiler=sha(compiler),runtime=sha(lib),flags=[*FLAGS,'-Werror'],protocol=PIN)
    BUILD.mkdir(exist_ok=False)
    write(BUILD/'start.json',plan)
    path = BUILD/local.DLL
    env = dict(os.environ,TEMP=str(BUILD),TMP=str(BUILD),TMPDIR=str(BUILD))
    subprocess.run([str(compiler),*FLAGS,'-Werror',str(local.SOURCE),str(lib),'-o',str(path)],check=True,env=env)
    digest = sha(path)
    cases = [exercise(rt,path,w,h) for w,h in local.SIZES]
    check(digest == sha(path) and plan['sources'] == sources(),'module changed')
    write(BUILD/'summary.json',dict(start=sha(BUILD/'start.json'),binary=digest,cases=cases))
    print(sha(BUILD/'summary.json'),cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    build(parser.parse_args().out)
