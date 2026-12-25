"""Non-anatomical, flat 24 x 14 PBD coupon. All measurements are simulation quantities."""

from functools import cache

import numpy as np

from ..kinematics.rcm import unit

NU, NV, H = 24, 14, 0.001


def sheet_spec(tcp, shaft, jaw_axis):
    v = unit(shaft)
    u = unit(jaw_axis - np.dot(jaw_axis, v) * v)
    return dict(origin=(np.asarray(tcp) + 0.002 * v).tolist(), u=u.tolist(), v=v.tolist(),
                nu=NU, nv=NV, spacing=H, pretension=0.08, anchor_sides=False)


@cache
def _edges():
    result = {}
    for j in range(NV - 1):
        for i in range(NU - 1):
            a = NU * j + i
            b, c, d = a + 1, a + NU, a + NU + 1
            for edge in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
                result[edge] = j + 1
    return result


def centre_band(row):
    """Centre horizontal spring and both diagonals of the next cell."""
    a = row * NU + NU // 2 - 1
    return (a, a + 1), (a, a + NU + 1), (a + 1, a + NU)


def constraint_table(broken):
    """Build a complete zero-based fixture table with real coupon connectivity."""
    if not set(broken).issubset(_edges()):
        raise ValueError("Unknown constraint")
    return tuple(item for edge in _edges() for item in (*edge, int(edge not in broken)))


def broken_edges(triples):
    """Validate the entire table before interpreting any damage."""
    edges = _edges()
    if len(triples) != 3 * len(edges):
        raise ValueError("Incomplete constraint table")
    seen = set()
    broken = set()
    for a, b, alive in zip(*[iter(triples)] * 3, strict=True):
        if type(a) is not int or type(b) is not int or type(alive) is not int or alive not in (0, 1):
            raise ValueError("Invalid constraint")
        edge = (a, b) if a < b else (b, a)
        if edge not in edges or edge in seen:
            raise ValueError("Unknown or duplicate edge")
        seen.add(edge)
        if not alive:
            broken.add(edge)
    return broken


def damage_extent(triples):
    """Conservative farthest incident row, including isolated partial cuts on a flat grid."""
    return max(map(_edges().__getitem__, broken_edges(triples)), default=0) * H


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected Lua source anchor: {old[:40]}")
    return text.replace(old, new)


def tissue_source(assets, *, bilateral=False):
    """Compose a private Lua chunk in memory. Abort if an upstream hook changes."""
    src = assets.lua("tissue/tissue.lua")
    if not bilateral:
        return src
    contact = assets.lua("tissue/bilateral_contact_v1.lua")
    rim = assets.lua("tissue/bilateral_cut_rim_v1.lua")
    # A rollback can render between contact registration and the first solver tick.
    contact = _replace(contact, "T.layer=h", "T.layer=h; T.offsets=T.offsets or {}")
    # Preserve the jaw solver state in the same transaction as the PBD springs.
    contact = _replace(contact, "local grips={}", """local grips={}
    contactState=function(value)
        if value then grips=value end
        return grips
    end""")
    start = "        for i=0,T.nu-2 do side"
    stop = "        indices[2]=rim"
    contact = _replace(contact, contact[contact.index(start):contact.index(stop)], rim + "\n")
    start, stop = "function tissueGrasp(index)", "local function tissueStep()"
    src = _replace(src, src[src.index(start):src.index(stop)], contact + "\n")
    hooks = (
        ("local function render()", "local expandLayer,resetContacts,contactState\nlocal function render()"),
        ("    if #T.shapes>0 then sim.removeObjects(T.shapes) end",
         "    expandLayer(verts,indices)\n    if #T.shapes>0 then sim.removeObjects(T.shapes) end"),
        ("T=nil;cutArmed={}", "resetContacts();T=nil;cutArmed={}"),
        ("guideKeys,guideOrigin,guideAxis,guideBand=nil", """guideKeys,guideOrigin,guideBand=nil
        local u,v=spec.u,spec.v
        local n={u[2]*v[3]-u[3]*v[2],u[3]*v[1]-u[1]*v[3],u[1]*v[2]-u[2]*v[1]}
        assert(vlen(n)>1e-12)
        guideAxis=vmul(n,1/vlen(n))"""),
        ("for i,arm in ipairs(arms) do if not jawsClosed(arm) then tissueRelease(i) end end", "contactBegin()"),
        ("    end\n    local m=0\n    for _,s in ipairs(T.springs) do",
         "        contactProject()\n    end\n    contactEnd()\n    local m=0\n    for _,s in ipairs(T.springs) do"),
        ("for _,p in pairs(T.pinned) do if p.arm then local a=arms[p.arm].arm;grasped[a]=(grasped[a] or 0)+1 end end",
         "grasped=contactStats()"),
        ("if not jawsClosed(arm) then tissueRelease(index) end",
         "if math.abs(after-before)>1e-9 then invalidateAperture(index) end"),
    )
    for old, new in hooks:
        src = _replace(src, old, new)
    return src
