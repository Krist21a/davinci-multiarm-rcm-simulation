// Optional numerical kernel for the unmarked bilateral 24 x 14 coupon.
// Keep the exact Lua traversal and floating-point order. The original Lua
// routines still perform jaw projection, sweeping, tearing and rendering.
#include <cmath>
#include <cstddef>

extern "C" {
struct lua_State;
int lua_gettop(lua_State*);
void lua_settop(lua_State*, int);
int lua_getfield(lua_State*, int, const char*);
int lua_rawgeti(lua_State*, int, long long);
void lua_rawseti(lua_State*, int, long long);
std::size_t lua_rawlen(lua_State*, int);
double lua_tonumberx(lua_State*, int, int*);
int lua_toboolean(lua_State*, int);
void lua_pushnumber(lua_State*, double);
void lua_pushvalue(lua_State*, int);
void lua_callk(lua_State*, int, int, std::ptrdiff_t, void*);
int lua_type(lua_State*, int);
int luaL_error(lua_State*, const char*, ...);
}

namespace {
constexpr int nodes = 336, bonds = 1219, hinges = 276;
struct Vec { double x, y, z; };
Vec operator+(Vec a, Vec b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
Vec operator-(Vec a, Vec b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
Vec operator*(Vec a, double k) { return {a.x*k, a.y*k, a.z*k}; }
double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

struct Edge { int a,b; double rest; bool alive; };
struct Hinge { int a,b,c,d; };
struct State {
    Vec x[nodes];
    bool fixed[nodes];
    Edge edges[bonds];
    Hinge active[hinges];
    int count;
    void project() {
        for (const auto& edge : edges) {
            if (!edge.alive) continue;
            Vec& a = x[edge.a];
            Vec& b = x[edge.b];
            Vec delta = b-a;
            double len = std::sqrt(dot(delta,delta));
            int w = !fixed[edge.a] + !fixed[edge.b];
            if (len > 1e-12 && w) {
                Vec correction = delta*((len-edge.rest)/(len*w));
                if (!fixed[edge.a]) a = a+correction;
                if (!fixed[edge.b]) b = b-correction;
            }
        }
        for (int i=0; i<count; ++i) {
            const auto h = active[i];
            Vec p=x[h.b]-x[h.a], q=x[h.c]-x[h.a], r=x[h.d]-x[h.a];
            Vec gb=cross(q,r), gc=cross(r,p), gd=cross(p,q);
            int ids[] = {h.a,h.b,h.c,h.d};
            Vec g[] = {(gb+gc+gd)*-1,gb,gc,gd};
            double denom=0;
            for (int j=0; j<4; ++j)
                if (!fixed[ids[j]]) denom+=dot(g[j],g[j]);
            if (denom > 1e-28) {
                double lambda = -.08*dot(p,gb)/denom;
                for (int j=0; j<4; ++j)
                    if (!fixed[ids[j]]) x[ids[j]]=x[ids[j]]+g[j]*lambda;
            }
        }
    }
};

// The host owns the Lua state and the projection callback. No process,
// filesystem or simulator interfaces are used in the numerical kernel.
struct Stack {
    lua_State* L;
    void check(bool valid) {
        if (!valid) luaL_error(L,"unexpected Phase 4 solver inputs");
    }
    void pop() { lua_settop(L,-2); }
    void table(int t) { check(lua_type(L,t)==5); }
    double number(int t) {
        int ok=0;
        double d=lua_tonumberx(L,t,&ok);
        check(ok && std::isfinite(d));
        return d;
    }
    double field(int t, const char* name) {
        lua_getfield(L,t,name);
        double d=number(-1);
        pop();
        return d;
    }
    double at(int t, int i) {
        lua_rawgeti(L,t,i);
        double d=number(-1);
        pop();
        return d;
    }
    int id(double x, int n) {
        check(x>=1 && x<=n && std::floor(x)==x);
        return int(x)-1;
    }
    Vec point(int t) {
        table(t);
        return {at(t,1),at(t,2),at(t,3)};
    }
    void read(int t, State& state) {
        for (int k=0; k<nodes; ++k) {
            lua_rawgeti(L,t,k+1);
            state.x[k]=point(-1);
            pop();
        }
    }
    void write(int t, const State& state) {
        for (int k=0; k<nodes; ++k) {
            if (state.fixed[k]) continue;
            lua_rawgeti(L,t,k+1);
            table(-1);
            Vec x=state.x[k];
            lua_pushnumber(L,x.x); lua_rawseti(L,-2,1);
            lua_pushnumber(L,x.y); lua_rawseti(L,-2,2);
            lua_pushnumber(L,x.z); lua_rawseti(L,-2,3);
            pop();
        }
    }
    bool live(int t, int i, const State& state) {
        lua_rawgeti(L,t,i);
        table(-1);
        bool alive=true;
        for (int j=4; j<=6; ++j)
            alive=alive && state.edges[id(at(-1,j),bonds)].alive;
        pop();
        return alive;
    }
};
}

extern "C" __declspec(dllexport) int phase4_project(lua_State* L) {
    Stack s{L};
    s.check(lua_gettop(L)==6 && lua_type(L,6)==6);
    s.table(1);
    s.check(s.field(1,"nu")==24 && s.field(1,"nv")==14);
    lua_getfield(L,1,"p"); s.table(-1);
    s.check(s.field(-1,"iterations")==12);
    s.pop();
    State state{};
    lua_getfield(L,1,"x");
    s.table(7);
    s.check(lua_rawlen(L,7)==nodes);
    lua_getfield(L,1,"pinned");
    s.table(-1);
    for (int k=0; k<nodes; ++k) {
        lua_rawgeti(L,-1,k+1);
        state.fixed[k]=lua_toboolean(L,-1);
        s.pop();
    }
    s.pop();
    lua_getfield(L,1,"springs"); s.table(-1);
    s.check(lua_rawlen(L,-1)==bonds);
    for (int i=0; i<bonds; ++i) {
        lua_rawgeti(L,-1,i+1); s.table(-1);
        Edge& e=state.edges[i];
        e.a=s.id(s.field(-1,"a"),nodes);
        e.b=s.id(s.field(-1,"b"),nodes);
        e.rest=s.field(-1,"rest");
        s.check(e.rest>0);
        lua_getfield(L,-1,"alive");
        e.alive=lua_toboolean(L,-1);
        s.pop(); s.pop();
    }
    s.pop();
    lua_getfield(L,1,"tri"); s.table(-1);
    s.check(lua_rawlen(L,-1)==598);
    for (int j=1; j<=12; ++j) for (int i=0; i<=22; ++i) {
        if (s.live(-1,2*((j-1)*23+i)+2,state) && s.live(-1,2*(j*23+i)+1,state)) {
            int a=j*24+i;
            state.active[state.count++]={a,a+1,a-24,a+25};
        }
    }
    s.pop();
    int keys[130], size=0;
    Vec normal{}, origin{};
    double band=0;
    if (lua_type(L,2)!=0) {
        s.table(2);
        s.check(lua_rawlen(L,2)==130);
        normal=s.point(3); origin=s.point(4); band=s.number(5);
        s.check(band==.0001 || band==.0005 || band==.0015);
        for (int i=1; i<=130; ++i) keys[size++]=s.id(s.at(2,i),nodes);
    } else {
        s.check(lua_type(L,5)==0);
    }
    for (int iter=0; iter<12; ++iter) {
        s.read(7,state);
        state.project();
        for (int i=0; i<size; ++i) {
            int k=keys[i];
            if (state.fixed[k]) continue;
            Vec& p=state.x[k];
            double d=dot(p-origin,normal);
            double e=d-(d < -band ? -band : (d > band ? band : d));
            if (e!=0) p=p-normal*e;
        }
        s.write(7,state);
        lua_pushvalue(L,6);
        lua_callk(L,0,0,0,nullptr);
    }
    return 0;
}
