"""Small Lua 5.3/5.4 binding for trusted offline solver fixtures."""

import ctypes as ct
import ctypes.util
import os
from pathlib import Path


def _candidates():
    if path := os.environ.get("LUA_LIBRARY"):
        yield path
        return
    for var in ("COPPELIASIM_ROOT", "COPPELIASIM_HOME"):
        if path := os.environ.get(var):
            for name in ("lua.dll", "liblua.so", "liblua.dylib"):
                yield str(Path(path) / name)
    if path := os.environ.get("ProgramFiles"):
        yield from map(str, (Path(path) / "CoppeliaRobotics").glob("CoppeliaSim*/lua.dll"))
    for name in ("lua5.4", "lua54"):
        if found := ctypes.util.find_library(name):
            yield found


class NativeLua:
    def __init__(self, version):
        ptr, string, integer = ct.c_void_p, ct.c_char_p, ct.c_int
        for candidate in _candidates():
            try:
                lib = ct.CDLL(candidate)
                lib.luaL_newstate.restype = ptr
                lib.luaL_openlibs.argtypes = [ptr]
                lib.lua_getglobal.argtypes = [ptr, string]
                lib.lua_tolstring.argtypes = [ptr, integer, ptr]
                lib.lua_tolstring.restype = string
                lib.lua_close.argtypes = [ptr]
                state = lib.luaL_newstate()
                if not state:
                    raise MemoryError("Lua state allocation failed")
                try:
                    lib.luaL_openlibs(state)
                    lib.lua_getglobal(state, b"_VERSION")
                    if lib.lua_tolstring(state, -1, None) == f"Lua {version}".encode():
                        break
                finally:
                    lib.lua_close(state)
            except (AttributeError, OSError):
                continue
        else:
            raise FileNotFoundError(f"Lua {version} library unavailable. Set LUA_LIBRARY.")
        self.lib = lib
        for name, args, result in (
            ("luaL_newstate", [], ptr), ("luaL_openlibs", [ptr], None),
            ("luaL_loadbufferx", [ptr, string, ct.c_size_t, string, string], integer),
            ("lua_pcallk", [ptr, integer, integer, integer, ct.c_ssize_t, ptr], integer),
            ("lua_tolstring", [ptr, integer, ptr], string), ("lua_close", [ptr], None),
        ):
            func = getattr(lib, name)
            func.argtypes, func.restype = args, result

    def run(self, source):
        lib = self.lib
        state = lib.luaL_newstate()
        if not state:
            raise MemoryError("Lua state allocation failed")
        try:
            lib.luaL_openlibs(state)
            data = source.encode("utf-8")
            status = lib.luaL_loadbufferx(state, data, len(data), b"offline", b"t")
            if status or lib.lua_pcallk(state, 0, 0, 0, 0, None):
                err = lib.lua_tolstring(state, -1, None) or b"Lua runtime error"
                raise RuntimeError(err.decode("utf-8", "replace"))
        finally:
            lib.lua_close(state)
