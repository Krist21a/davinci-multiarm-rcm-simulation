// Evaluate the same list of jaw triangles that the original Lua bin selected.
// Inputs are an immutable packed list of doubles, local X, local Z and sign.
#include <cmath>
#include <cstddef>
#include <cstring>

extern "C" {
struct lua_State;
int lua_gettop(lua_State*);
int lua_type(lua_State*, int);
const char* lua_tolstring(lua_State*, int, std::size_t*);
double lua_tonumberx(lua_State*, int, int*);
int luaL_error(lua_State*, const char*, ...);
void lua_pushnumber(lua_State*, double);
}

extern "C" __declspec(dllexport) int phase4_height(lua_State *L) {
    if (lua_gettop(L)!=4 || lua_type(L,1)!=4 || lua_type(L,2)!=3 ||
        lua_type(L,3)!=3 || lua_type(L,4)!=3) return luaL_error(L,"invalid height packet");
    std::size_t n=0;
    const char* input=lua_tolstring(L,1,&n);
    const double px=lua_tonumberx(L,2,nullptr), pz=lua_tonumberx(L,3,nullptr);
    const double sign=lua_tonumberx(L,4,nullptr);
    constexpr std::size_t width=10*sizeof(double);
    if (!input || n==0 || n%width || n>2500*width ||
        (sign!=1. && sign!=-1.) || !std::isfinite(px) || !std::isfinite(pz))
        return luaL_error(L,"invalid triangle bin");
    double y=0.;
    bool found=false;
    for (std::size_t i=0; i<n; i+=width) {
        double t[10];
        std::memcpy(t,input+i,width);
        const double x=px-t[0], z=pz-t[2];
        const double r=(x*t[8]-z*t[6])*t[9];
        const double s=(z*t[3]-x*t[5])*t[9];
        if (r>=-1e-9 && s>=-1e-9 && r+s<=1+1e-9) {
            const double h=t[1]+r*t[4]+s*t[7];
            if (!found || sign*h<sign*y) y=h;
            found=true;
        }
    }
    if (!found) return 0;
    if (!std::isfinite(y)) return luaL_error(L,"invalid height");
    lua_pushnumber(L,y);
    return 1;
}
