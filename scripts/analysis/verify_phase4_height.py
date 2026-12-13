"""Check the optional height function against the canonical Lua, including near-edge cases."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from verify_phase4_projection import LuaRuntime, ROOT, base, check
import phase4_height as height

TEST = ROOT/'scripts/tests/phase4_height_fixture.lua'


def registration():
    rt = LuaRuntime()
    runtime = Path(rt.description)
    compiler = Path(shutil.which('g++'))
    check(rt.lib is not None and runtime.name=='lua.dll','wrong interpreter')
    files = [Path(__file__),TEST,Path(height.__file__),height.CPP,height.LUA,height.CONTACT]
    return dict(sources={p.relative_to(ROOT).as_posix():base.sha256(p) for p in files},
                compiler_sha256=base.sha256(compiler),lua_sha256=base.sha256(runtime),flags=height.FLAGS,
                gate='10008 signed comparisons of bins up to 2500 triangles plus malformed inputs. '
                     'Require exact binary64 equality or both missing. No live or optical claim.')


def build(out):
    out.mkdir(parents=True,exist_ok=False)
    base.write(out/'registration.json',registration())
    rt = LuaRuntime()
    binary = out/height.DLL
    subprocess.run([shutil.which('g++'),*height.FLAGS,str(height.CPP),rt.description,'-o',str(binary)],check=True)
    pin = base.sha256(binary)
    staged = height.stage(height.original(),Path(os.path.relpath(binary)),True)
    rt.run(staged+TEST.read_text(encoding='ascii'))
    check(pin==base.sha256(binary),'changed binary')
    base.write(out/'summary.json',dict(registration_sha256=base.sha256(out/'registration.json'),
                                      exact=True,comparisons=10008,dll_sha256=pin))
    print('Signed triangle height arithmetic verified',pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    build(parser.parse_args().out)
