// Local, single-producer transfer of a complete CoppeliaSim RGB-D exposure.
// The host alone creates the mapping. No simulator API access and no retained handles.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstddef>
#include <cstring>

extern "C" {
struct lua_State;
int lua_gettop(lua_State*);
int lua_type(lua_State*, int);
const char* lua_tolstring(lua_State*, int, std::size_t*);
void lua_pushboolean(lua_State*, int);
}

namespace {
bool token(const char* s, std::size_t length) {
    if (length != 32) return false;
    for (std::size_t i = 0; i < length; ++i) {
        if (!((s[i] >= 'a' && s[i] <= 'f') || (s[i] >= '0' && s[i] <= '9'))) return false;
    }
    return true;
}

bool transfer(lua_State* L) {
    if (lua_gettop(L) != 4) return false;
    const char* data[4];
    std::size_t size[4];
    for (int i = 0; i < 4; ++i) {
        if (lua_type(L, i+1) != 4) return false; // LUA_TSTRING, includes embedded nulls
        data[i] = lua_tolstring(L, i+1, &size[i]);
        if (!data[i]) return false;
    }
    if (!token(data[0],size[0]) || !token(data[1],size[1]) ||
        std::memcmp(data[0],data[1],32) == 0) return false;
    const std::size_t n = size[2]/3;
    if ((n != 1920*1440 && n != 2560*1920) || size[2] != n*3 || size[3] != n*4) return false;
    char name[41] = "P4_RGBD_";
    std::memcpy(name+8,data[0],32);
    HANDLE section = OpenFileMappingA(FILE_MAP_WRITE | FILE_MAP_READ,FALSE,name);
    if (!section) return false;
    auto* view = static_cast<char*>(MapViewOfFile(section,FILE_MAP_WRITE | FILE_MAP_READ,
                                                  0,0,64+7*n));
    bool ok = view && std::memcmp(view,data[0],32) == 0 && std::memcmp(view+32,data[1],32) == 0;
    if (ok) {
        std::memcpy(view+64,data[2],size[2]);
        std::memcpy(view+64+size[2],data[3],size[3]);
        std::memcpy(view+32,data[0],32);
        std::memcpy(view,data[1],32);
    }
    if (view && !UnmapViewOfFile(view)) ok = false;
    if (!CloseHandle(section)) ok = false;
    return ok;
}
}

extern "C" __declspec(dllexport) int phase4_camera_local(lua_State* L) {
    lua_pushboolean(L,transfer(L));
    return 1;
}
