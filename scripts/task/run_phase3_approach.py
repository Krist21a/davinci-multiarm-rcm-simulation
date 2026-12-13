"""A guarded change of the closed alignment waypoint, with a fresh pre-open image."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase3_series_v2 as prior
from run_phase3_series_v2 import ROOT, base, check, optics, path_reader, series
from run_phase3_series import align, five

FAILED = ROOT/'validation/task/phase3_reserve_third_v1'


def registration(path):
    batch, refs = prior.registration(path)
    spec = batch['series']
    grid = base.load(optics.verify(FAILED/'summary.json', spec['failed_grid_sha256']))
    reg = base.load(optics.verify(FAILED/'registration.json', grid['registration_sha256']))
    check(not grid['passing'] and reg['plan']['prefix'] == 5 and spec['approach_mm'] == {'5': .8},
          'unregistered approach study')
    for key, pin in reg['sources'].items():
        optics.verify(ROOT/key, pin)
    for p in (Path(__file__), FAILED/'summary.json', FAILED/'registration.json'):
        batch['series_sources'][p.relative_to(ROOT).as_posix()] = base.sha256(p)
    return batch, refs


class World(series.World):
    def solve(self, p, axis, opening):
        data, phase = self.io.report, self.io.optics.phase
        meta = data['captures'][phase]
        key = str(meta.get('work_prefix'))
        if key in self.io.study['approach_mm'] and data['clearances'][-1]['tick'] != self.tick:
            check(self.io.closed() and meta['closed'] and meta['tick'] == self.tick,
                  'invalid closed waypoint')
            with align.camera.file_for(self.io.optics.a.out, phase, meta) as frame:
                g, _ = align.camera.parent.observe(frame['rgb'], frame['depth'], float(frame['focal']),
                                                    float(frame['far']), 0., int(key))
                check(g is not None and np.array_equal(frame['q'], self.q()), 'unbound approach')
                front = frame['cam_R']@g.front+frame['cam_t']
                direction = align.unit(frame['cam_R']@g.direction)
            check(np.allclose(p, front-.001*direction, atol=1e-12, rtol=0)
                  and np.allclose(axis, direction, atol=1e-12, rtol=0), 'unexpected waypoint')
            distance = .001*self.io.study['approach_mm'][key]
            p = front-distance*direction
            data.setdefault('approaches', {})[phase] = distance
        return super().solve(p, axis, opening)


def worker(port, jobs):
    with patch.object(series, 'registration', registration), patch.object(series, 'World', World), \
            patch.object(series.wall, 'transverse', path_reader.spanning_path):
        return prior.original_worker(port, jobs)


if __name__ == '__main__':
    with patch.object(series, 'registration', registration), patch.object(series, 'worker', worker):
        series.main()
