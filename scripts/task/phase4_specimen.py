"""Staged, unprinted bilateral coupons. No changes to the canonical scene."""
from hashlib import sha256

from run_phase3_bilateral_vision import ROOT, base, check, cut

TISSUE = ROOT/'src/tissue'
SURFACE = TISSUE/'phase4_ligament_surface_v1.lua'
BEND = TISSUE/'markerless_stage2_hinge_v1.lua'
BANDS = (.0001, .0005, .0015, None)
SPECIMENS = ('stock', 'ligament')
replace = cut.grip.replace_once


def stage(native, specimen):
    check(specimen in SPECIMENS, 'unknown specimen')
    source = cut.stage(native)
    source = replace(source, cut.grip.bend.HINGE.read_text(encoding='ascii'),
                     BEND.read_text(encoding='ascii'))
    # Unconfined sheets still have a thickness direction. Do not install a
    # guide or constrain their motion when the guide is absent.
    source = replace(source, 'guideKeys,guideOrigin,guideAxis,guideBand=nil',
                     '''guideKeys,guideOrigin,guideAxis,guideBand=nil
        local axis={spec.u[2]*spec.v[3]-spec.u[3]*spec.v[2],
                    spec.u[3]*spec.v[1]-spec.u[1]*spec.v[3],
                    spec.u[1]*spec.v[2]-spec.u[2]*spec.v[1]}
        guideAxis=vmul(axis,1/vlen(axis))''')
    if specimen == 'ligament':
        source = replace(source, 'local half=vmul(guideAxis,T.layer/2)',
                         'local back={}\n        local half=vmul(guideAxis,T.layer/2)')
        source = replace(source, 'verts[3*(n+k)-3+d]=x[d]-offset[d]', 'back[3*k-3+d]=x[d]-offset[d]')
        key = '        local idx=indices[1]\n'
        source = replace(source, key, key+SURFACE.read_text(encoding='ascii')+
                         '        for _,x in ipairs(back) do verts[#verts+1]=x end\n')
    return source+'''
function phase4SkinCounts()
    assert(T.layer and #T.shapes==2)
    local out={}
    for _,h in ipairs(T.shapes) do
        local _,idx=sim.getShapeMesh(h)
        out[#out+1]=#idx/3
    end
    return out
end
'''


def configure(cfg):
    cfg['perception'].update(mode='off', markers=False, exclude_tcp_marker=True,
                             material_pattern=False, local_material_chart=False, ray_marker_fit=False)


class PlainWorld(cut.CutWorld):
    def start(self):
        s = self.sim
        check(self.controller_sha256 == cut.grip.bend.NATIVE and self.args.band in BANDS
              and self.cfg['perception']['markers'] is False, 'scene or input drift')
        code = stage(s.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n'), self.args.specimen)
        s.setStringProperty(self.ctrl, 'code', code)
        check(s.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n') == code, 'staging mismatch')
        self.physics_sha256 = self.controller_sha256 = sha256(code.encode()).hexdigest()
        self.removed = []
        # The URDF tool_tip_visual is also an RCM collision proxy. Preserve
        # its handle and all non-optical properties. Remove the separate
        # pick-and-place beacon and never construct the three axis markers.
        for name in ('psm2_TipMarker',):
            handle = self.by[name]
            check(s.getObjectType(handle) == s.object_shape_type and s.getObjectChild(handle, 0) == -1
                  and s.getObjectInt32Param(handle, s.shapeintparam_respondable) == 0,
                  'refuse non-passive tool marker '+name)
            s.removeObjects([handle])
            check(s.getObject('/'+name, {'noError': True}) == -1, 'marker still present')
            del self.by[name]
            self.removed.append(name)
        cut.SimWorld.start(self)

    def call(self, name, *args):
        if name == 'tissueCreate':
            sheet = dict(args[0])
            check(set(sheet) == {'origin', 'u', 'v', 'nu', 'nv', 'spacing', 'pretension',
                                'anchor_sides', 'anchor_from_row', 'grasp_radius', 'seam_mode', 'guide_band_m'}
                  and sheet['seam_mode'] == 'surface', 'unregistered material')
            if self.args.band is None:
                del sheet['guide_band_m']
            else:
                sheet['guide_band_m'] = self.args.band
            self.sheet_input = sheet
            args = (sheet,)
        return super().call(name, *args)

    def audit_plain(self):
        check(not self.markers and not self.material_pattern and not self.local_material_chart
              and self.perc_mode == 'off' and self.truth.strict, 'optical contamination')
        s = self.sim
        for arm in (*cut.SIDES, self.cutter):
            h = self.by[arm+'_tool_tip_visual']
            check(s.getObjectInt32Param(h, s.objintparam_visibility_layer) == 0
                  and not s.getObjectSpecialProperty(h) & s.objectspecialproperty_renderable,
                  'visible TCP proxy')
        return dict(removed=self.removed, axis_spheres=len(self.markers),
                    tcp_proxy=self.tip_marker_optics, sheet=self.sheet_input, skins=self.call('phase4SkinCounts'))
