"""No-closure optical rehearsal with one registered yellow marker relocation."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import run_phase3_first_closure as live
from run_phase3_first_closure import ROOT, base, check, first, optics, pilot
import phase3_marker_layout as design

SPEC = ROOT/'config/task/phase3_marker_preview_v1.json'
LAYOUT = ROOT/'validation/task/phase3_marker_layout_v1'
STOP = 'preview complete before closure'


def registration():
    batch, spec = live.registration(), base.load(SPEC)
    result = base.load(optics.verify(LAYOUT/'summary.json', spec['layout_sha256']))
    reg = base.load(optics.verify(LAYOUT/'registration.json', spec['layout_registration_sha256']))
    chosen = result['selected']
    check(chosen and result['registration_sha256'] == spec['layout_registration_sha256']
          and reg['plan'] == base.load(design.SPEC)
          and chosen['center_m'] == reg['candidates'][chosen['index']]
          and chosen['index'] in result['eligible'] and chosen['worst_fraction'] >= .5
          and chosen['min_pixels'] >= design.colors.MIN_MARKER_PX
          and base.sha256(design.SCREEN) == reg['plan']['screen_sha256'], 'layout drift')
    sources = (design.SPEC, Path(design.__file__), design.SCREEN,
               Path(design.colors.__file__), Path(live.reader.__file__))
    check(reg['sources'] == {p.name: base.sha256(p) for p in sources}, 'layout sources changed')
    batch.update(stage=spec['id'], preview=spec, center_m=chosen['center_m'],
                 preview_sources={p.name: base.sha256(p) for p in (SPEC, Path(__file__))})
    return batch


class CalibratedWorld(first.JointWorld):
    def _create_markers(self):
        super()._create_markers()
        s = self.sim
        check(len(self.markers) == 3, 'missing yaw-frame markers')
        parent = self.by[self.cutter+'_dvrk_yaw_frame']
        marker = self.markers[1]
        check(s.getObjectParent(marker) == parent and
              s.getObjectInt32Param(marker, s.shapeintparam_respondable) == 0 and
              s.getObjectInt32Param(marker, s.shapeintparam_static) == 1, 'nonpassive marker')
        s.setObjectPosition(marker, parent, list(self.yellow))
        self._marker_offsets_used[1] = list(self.yellow)
        for handle, xyz in zip(self.markers, self._marker_offsets_used, strict=True):
            check(np.allclose(s.getObjectPosition(handle, parent), xyz, atol=1.e-8, rtol=0),
                  'marker placement changed')


class NoClosure(live.Port):
    def verb(self, value):
        check(value == .5 and not self.closures, 'no closure command in preview')
        return super().verb(value)

    def cut(self):
        check(self.safe() and not self.closed() and not self.closures, 'invalid stop state')
        raise ValueError(STOP)


@contextmanager
def calibration(center):
    """Limit the alternative calibration to one isolated collector or replay process."""
    old_world, reader = first.JointWorld, first.visual.reader_for
    mount = np.array(center, dtype=float)
    check(mount.shape == (3,) and np.isfinite(mount).all() and
          np.linalg.norm(mount[[0, 2]]) <= np.sqrt(41)*.001+1.e-12
          and -.024 <= mount[1] <= -.018, 'invalid marker mount')

    class Stage(CalibratedWorld):
        yellow = tuple(float(x) for x in mount)

    def calibrated(model, f, far):
        decoder = reader(model, f, far)
        decoder.marker_offsets = decoder.marker_offsets.copy()
        decoder.marker_offsets[1] = mount
        return decoder

    try:
        first.JointWorld, first.visual.reader_for = Stage, calibrated
        yield
    finally:
        first.JointWorld, first.visual.reader_for = old_world, reader


def worker(port, jobs):
    previous = live.Port
    try:
        live.Port = NoClosure
        with calibration(registration()['center_m']):
            return live.worker(port, jobs)
    finally:
        live.Port = previous


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), registration(), worker)
