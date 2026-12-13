"""Optional arithmetic-only jaw triangle kernel in a disposable native stage."""
from pathlib import Path
from phase4_projection import ROOT, base, check, plain, FLAGS

CPP = ROOT/'src/tissue/phase4_height.cpp'
LUA = ROOT/'src/tissue/phase4_height.lua'
CONTACT = plain.cut.grip.CONTACT
DLL = 'phase4height.dll'


def source(path,compare):
    location = Path(path).as_posix()
    check(location.isascii() and "'" not in location and '\n' not in location
          and Path(path).name==DLL,'unexpected height module')
    return (f"local phase4Height=assert(package.loadlib('{location}','phase4_height'))\n"
            +f"local compareHeight={str(compare).lower()}\n"+LUA.read_text(encoding='ascii')+'\n')


def original():
    code = CONTACT.read_text(encoding='ascii')
    return code[code.index('    local function height('):code.index('    local function span(')]


def stage(code,path,compare=False):
    native = original()
    return plain.replace(code, native, native.replace('function height(', 'function originalHeight(')
                         +source(path,compare))
