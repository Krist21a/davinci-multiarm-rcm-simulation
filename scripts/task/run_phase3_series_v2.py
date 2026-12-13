"""Use depth-connected upstream background evidence on the registered series."""
from pathlib import Path
from unittest.mock import patch

import run_phase3_series as series
from run_phase3_series import ROOT, base, check, optics
import phase3_wall_path as path_reader

SCREEN = ROOT/'validation/task/phase3_wall_path_v1'
parent = series.registration


def registration(path):
    batch, refs = parent(path)
    screen = base.load(optics.verify(SCREEN/'summary.json', batch['series']['path_sha256']))
    prior = base.load(optics.verify(SCREEN/'registration.json', screen['registration_sha256']))
    check(screen['passed'] and len(screen['trials']) == 8, 'missing path controls')
    for key, pin in prior['sources'].items():
        optics.verify(ROOT/key, pin)
    for p in (Path(__file__), SCREEN/'summary.json', SCREEN/'registration.json'):
        batch['series_sources'][p.relative_to(ROOT).as_posix()] = base.sha256(p)
    return batch, refs


def worker(port, jobs):
    with patch.object(series, 'registration', registration), patch.object(
            series.wall, 'transverse', path_reader.spanning_path):
        return original_worker(port, jobs)


original_worker = series.worker


if __name__ == '__main__':
    with patch.object(series, 'registration', registration), patch.object(series, 'worker', worker):
        series.main()
