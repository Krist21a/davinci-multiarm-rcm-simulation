"""Reapply the locked P1 calibration to the separately registered camera matrix."""
from pathlib import Path
import argparse
import sys
from unittest.mock import patch

import phase4_work_transfer as old
from phase4_work_transfer import ROOT, read, write, require, sha
import phase4_optical_tip_v2 as revised

sys.path.insert(0, str(ROOT/'scripts/task'))
import run_phase4_work_capture as original
import run_phase4_work_capture_v2 as fresh

SPEC = ROOT/'config/learn/phase4_work_transfer_v2.json'


def registration(root):
    reg = read(root/'registration.json')
    require(reg == fresh.registration() and list(reg['cases']) == read(SPEC)['transfer'],
            'camera registration drift')
    files = [SPEC, old.SPEC, Path(__file__), Path(old.__file__), Path(revised.__file__),
             Path(old.lock.reader.__file__), Path(old.lock.work.__file__), Path(revised.first.__file__)]
    return dict(plan=read(SPEC), gates=read(old.SPEC)['gates'], sources={
        p.relative_to(ROOT).as_posix():sha(p) for p in files},
        acquisition_sha256=sha(root/'registration.json'))


def offsets(root, out):
    fit = fresh.V1/'fit.json'
    require(sha(fit) == read(fresh.SPEC)['fit_sha256'] == read(out/'seal.json')['fit_sha256']
            and sha(root/'registration.json') == read(out/'registration.json')['acquisition_sha256']
            and sha(out/'registration.json') == read(out/'seal.json')['registration_sha256'],
            'unbound transfer or calibration')
    return read(fit)['offsets']


def predict(root, out):
    reg = registration(root)
    out.mkdir(parents=True, exist_ok=False)
    write(out/'registration.json', reg)
    write(out/'seal.json', dict(fit_sha256=sha(fresh.V1/'fit.json'),
                                registration_sha256=sha(out/'registration.json')))
    with patch.object(old, 'frozen', offsets), patch.object(old, 'optics', revised), patch.object(old, 'SPEC', SPEC):
        old.predict(root, out)


def score(root, out):
    require(registration(root) == read(out/'registration.json'), 'unsealed reader')
    # Let the original scorer check the already verified camera registration
    # while keeping the underlying P1 mechanics and thresholds identical.
    registered = fresh.registration()
    with patch.object(old, 'frozen', offsets), patch.object(original, 'registration', lambda: registered):
        old.score(root, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict','score'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    {'predict':predict, 'score':score}[args.stage](args.root, args.out)
