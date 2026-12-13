"""Build the numerical plugin locally and check bitwise projected states in isolated Lua."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task', 'tests')]
from test_lua_safety import LuaRuntime, SOURCES, FIXTURE
from phase4_projection import base, check, plain, FLAGS, DLL, KERNEL, SYMBOL, split
import phase4_projection as kernel

TEST = ROOT/'scripts/tests/phase4_projection_fixture.lua'


def compare(directory, rt):
    canonical = '\n'.join(p.read_text(encoding='utf8') for p in (FIXTURE, *SOURCES))
    head, loop, tail = split(plain.stage(canonical, 'stock'))
    path = Path(os.path.relpath(directory/DLL)).as_posix()
    check(path.isascii() and "'" not in path and '\n' not in path, 'unsupported Lua module path')
    preface = f"local useFast=false\nlocal proj=assert(package.loadlib('{path}','{SYMBOL}'))\n"
    branch = '    if useFast then proj(T,guideKeys,guideAxis,guideOrigin,guideBand,contactProject) else\n'
    script = preface+head+branch+loop+'    end\n'+tail+'\n'+TEST.read_text(encoding='ascii')
    rt.run(script)


def build(out):
    compiler = Path(shutil.which('g++'))
    rt = LuaRuntime()
    runtime = Path(rt.description)
    check(rt.lib is not None and runtime.name == 'lua.dll', 'requires CoppeliaSim Lua 5.3')
    pins = [Path(__file__), Path(kernel.__file__), Path(plain.__file__), KERNEL, TEST, FIXTURE, *SOURCES,
            plain.BEND, plain.cut.RIM, plain.cut.grip.CONTACT]
    plan = dict(compiler_sha256=base.sha256(compiler), flags=FLAGS, lua_sha256=base.sha256(runtime),
                sources={p.relative_to(ROOT).as_posix():base.sha256(p) for p in pins},
                gate='Per band compare 12 states of all nodes and edge bits and 144 intermediate samples '
                     'byte for byte under paired commanded sweeps. No live/optical or grasp claim.')
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', plan)
    subprocess.run([str(compiler), *FLAGS, str(KERNEL), str(runtime), '-o', str(out/DLL)], check=True)
    binary = base.sha256(out/DLL)
    begin = perf_counter()
    compare(out, rt)
    check(binary == base.sha256(out/DLL), 'changed build')
    result = dict(registration_sha256=base.sha256(out/'registration.json'), dll_sha256=binary,
                  checked_steps=48, callbacks=576, exact=True, elapsed_s=perf_counter()-begin)
    base.write(out/'summary.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
