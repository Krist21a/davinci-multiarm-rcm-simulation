"""Validate the rendered film section after native sweeps across four guide bands."""
import unittest
from test_phase4_specimen import LuaRuntime, FIXTURE, SOURCES, BODY, coupon
import run_phase4_film_uncut as study

MEASURE = """
    for _,h in ipairs(T.shapes) do
        local v=sim.getShapeMesh(h)
        for i=1,336 do
            local thickness=math.abs(v[3*i-1]-v[3*(336+i)-1])
            local j=(i-1)%24
            j=math.min(j,23-j)
            assert(math.abs(thickness-filmThickness(i,T.layer))<1e-12)
            if j<=5 then assert(math.abs(thickness-T.layer)<1e-12)
            elseif j>=9 then assert(math.abs(thickness-.000100)<1e-12)
            else assert(thickness>.000100 and thickness<T.layer) end
        end
    end
"""


class FilmTest(unittest.TestCase):
    def test_midsurface_thickness_topology_and_sweeps(self):
        rt = LuaRuntime()
        original = '\n'.join(p.read_text(encoding='utf8') for p in (FIXTURE,*SOURCES))
        source = study.taper(coupon.stage(original,'stock'))
        body = coupon.replace(BODY,'    local bits=surfaceSeamFaces()',MEASURE+'    local bits=surfaceSeamFaces()')
        for layer in ('.000575','.000685'):
            rt.run(source+'\nlocal HOLES=false\n'+coupon.replace(body,'T.layer=.000575','T.layer='+layer))


if __name__=='__main__':
    unittest.main()
