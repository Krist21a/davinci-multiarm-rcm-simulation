"""Add stationary closed WORK views to the registered P1 mechanical fixture."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_plain_pairs as pairs
from run_phase4_plain_pairs import ROOT, base, check, joint, pilot, sensor

SPEC = ROOT/'config/task/phase4_work_capture_v1.json'
GATE = ROOT/'validation/task/phase4_plain_read_v1/summary.json'


def registration():
    spec = base.load(SPEC)
    check(base.sha256(GATE) == spec['screen_sha256'] and base.load(GATE)['review_screen']
          and spec['aim_before_diagonal_mm'] == .1, 'missing primary screen')
    batch = pairs.registration()
    previous = pairs.screen.registration()
    probes = {}
    for i, (split, source, band) in enumerate(spec['groups']):
        key = f'{split}_{i}'
        probes[key] = dict(band=band, offset_mm=spec['aim_before_diagonal_mm'], seed=spec['seed_base']+i,
                           split=split, source=source)
    for k in ('cases', 'placements', 'offsets'):
        batch[k] = {n:previous[k][p['source']] for n, p in probes.items()}
    batch['joint']['preload_sha256'] = {
        n:previous['joint']['preload_sha256'][p['source']] if p['band'] == .0001 else None
        for n, p in probes.items()}
    batch.update(stage=spec['id'], probes=probes, work_spec=spec)
    for path in (Path(__file__), SPEC, GATE):
        batch['acquisition_sources'][path.relative_to(ROOT).as_posix()] = base.sha256(path)
    return batch


class WorkTrial(pairs.PairTrial):
    def handoff(self, data):
        w, port = self.w, self.port
        saved = port.move
        path = w.args.out
        aux = data['aux'] = dict(captures={}, scoring_sidecars={}, bindings={})
        (path/'aux'/'scoring').mkdir(parents=True)
        rng = np.random.default_rng(w.args.probe['seed']+100)
        spec = base.load(pairs.SPEC)

        def move(q):
            accepted = saved(q)
            index = len(self.r['moves'])-1
            if accepted and index and port.closed():
                check(np.allclose(port.q(), q, atol=1e-6, rtol=0), 'pose drift')
                with patch.object(w.args, 'out', path/'aux'):
                    key = sensor.capture(self, aux, 'work', rng, spec)
                aux['bindings'][key] = index
            return accepted

        with patch.object(port, 'move', move):
            super().handoff(data)
        check(list(aux['bindings'].values()) == [k for k in range(1, 17) if k%4 != 2],
              'missing stationary work exposures')


def worker(port, jobs):
    with patch.object(pairs, 'PairTrial', WorkTrial):
        return pairs.worker(port, jobs)


if __name__ == '__main__':
    args = pilot.parser().parse_args()
    pilot.collect(args, registration(), worker)
