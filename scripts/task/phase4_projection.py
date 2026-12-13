"""Stage a numerically checked optional CPU solver, without changing the scene file."""
from pathlib import Path

import phase4_specimen as plain
from phase4_specimen import ROOT, base, check

KERNEL = ROOT/'src/tissue/phase4_projection.cpp'
FLAGS = ['-std=c++17', '-Wall', '-Wextra', '-O3', '-ffp-contract=off', '-fno-fast-math',
         '-shared', '-static-libgcc', '-static-libstdc++']
DLL = 'phase4projection.dll'
SYMBOL = 'phase4_project'


def split(source):
    begin, end = '    for _=1,T.p.iterations do', '    contactEnd()'
    check(source.count(begin) == source.count(end) == 1 and 'phase4_project' not in source,
          'unexpected projection staging')
    i, j = source.index(begin), source.index(end)
    check(i < j and source[i:j].count('contactProject()') == source[i:j].count('bendTransverse()') == 1,
          'missing native callback')
    return source[:i], source[i:j], source[j:]


def stage(source, path):
    path = Path(path).as_posix()
    check(path.isascii() and "'" not in path and '\n' not in path and Path(path).name == DLL,
          'invalid local solver path')
    before, _, after = split(source)
    anchor = 'local function tissueStep()'
    call = f"local projectP4=assert(package.loadlib('{path}','{SYMBOL}'))\n"
    return (plain.replace(before, anchor, call+anchor)
            +'    projectP4(T,guideKeys,guideAxis,guideOrigin,guideBand,contactProject)\n'+after)
