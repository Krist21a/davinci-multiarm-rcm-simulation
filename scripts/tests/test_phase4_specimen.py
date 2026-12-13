"""Verify the real sweep, face release and both closed surfaces in a Lua fixture."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
from test_lua_safety import FIXTURE, SOURCES, LuaRuntime
import phase4_specimen as coupon
from seam_damage_v2 import KEYS, DamageBaseline, exact_endpoint, within_envelope


def crossing(j):
    a = 24*j+11
    return [(a, a+1), (a, a+25)]


def example(full, half=False):
    removed = {edge for j in range(full) for edge in crossing(j)}
    if half:
        removed.add(crossing(full)[0])
    return np.array([(a, b, int((a, b) not in removed)) for a, b in KEYS])


BODY = """
sysCall_init()
auto=false
local original=sim.createMeshShape
local raw={}
function sim.createMeshShape(opt,angle,verts,idx)
    local h=original()
    raw[h]={verts,idx}
    return h
end
function sim.getShapeMesh(h) return raw[h][1],raw[h][2] end
local function proof(holes,station,full,half,band)
    tissueCreate{nu=24,nv=14,spacing=.001,origin={0,0,0},
                 u={0,0,1},v={1,0,0},seam_mode='surface',guide_band_m=band}
    T.layer=.000575
    T.offsets={}
    stub.positions.a2_j1={-.002,0,0}
    stub.positions.a2_j2={-.002,0,0}
    stub.positions.a2_tcp={.001*station,0,0}
    if station>0 then
        assert(setGrip(2,.5))
        assert(setGrip(2,0))
    else
        render()
    end
    local bits=surfaceSeamFaces()
    local live=26-2*full-half
    assert(#bits==26 and #T.springs==1219)
    for i,bit in ipairs(bits) do
        assert(bit==(i<=26-live and 0 or 1),'face '..i..' at '..station)
    end
    for _,s in ipairs(T.springs) do
        local a,b=math.min(s.a,s.b)-1,math.max(s.a,s.b)-1
        local row=math.floor(a/24)
        local loss=a%24==11 and (b-a==1 or b-a==25) and
                   (row<full or (row==full and b-a==1 and half==1))
        assert(loss~=s.alive,'unexpected spring state')
    end
    local size=phase4SkinCounts()
    assert(size[1]==2*(572+live*(holes and 6 or 1)))
    local edges={}
    for _,h in ipairs(T.shapes) do
        local v,idx=sim.getShapeMesh(h)
        for j=1,#idx,3 do
            for k=0,2 do
                local a,b=idx[j+k],idx[j+(k+1)%3]
                assert(a~=b and a>=0 and a<#v/3)
                local key=math.min(a,b)*1000+math.max(a,b)
                local z=edges[key] or {0,0}
                z[1]=z[1]+1
                z[2]=z[2]+(a<b and 1 or -1)
                edges[key]=z
            end
        end
    end
    for _,z in pairs(edges) do assert(z[1]==2 and z[2]==0,'open or inverted surface') end
    -- Every surviving centre constraint must be an actual material edge.
    for _,s in ipairs(T.springs) do
        local a,b=math.min(s.a,s.b)-1,math.max(s.a,s.b)-1
        if a%24==11 and b%24==12 then
            assert(s.alive==(edges[a*1000+b]~=nil))
        end
    end
end
for _,band in ipairs({.0001,.0005,.0015,false}) do
    proof(HOLES,0,0,0,band or nil)
    proof(HOLES,8.00,8,1,band or nil)
    proof(HOLES,8.125,9,0,band or nil)
    proof(HOLES,9.00,9,1,band or nil)
    proof(HOLES,10.125,11,0,band or nil)
end
"""


class SpecimenTest(unittest.TestCase):
    def test_surfaces_and_native_blade(self):
        rt = LuaRuntime()
        original = '\n'.join(p.read_text(encoding='utf8') for p in (FIXTURE, *SOURCES))
        for variant in coupon.SPECIMENS:
            with self.subTest(variant=variant):
                source = coupon.stage(original, variant)
                rt.run(source+'\nlocal HOLES='+str(variant == 'ligament').lower()+'\n'+BODY)

    def test_independent_topology(self):
        baseline = DamageBaseline(example(0))
        partial = baseline.score(example(8, True))
        self.assertEqual((partial['prefix_rows'], partial['farthest_partial_row_end']), (8, 9))
        self.assertEqual(partial['faces'][8], (False, True))
        self.assertFalse(exact_endpoint(partial, 9))
        self.assertTrue(exact_endpoint(baseline.score(example(9)), 9))
        self.assertFalse(exact_endpoint(baseline.score(example(9, True)), 9))
        self.assertFalse(within_envelope(baseline.score(example(11)), 9))
        orphan = example(9)
        orphan[(orphan[:, :2] == crossing(8)[0]).all(1), 2] = 1
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            baseline.score(orphan)


if __name__ == '__main__':
    unittest.main()
