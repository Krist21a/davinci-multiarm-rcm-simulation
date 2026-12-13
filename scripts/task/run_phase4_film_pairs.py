"""New native P1 film cases, matched strokes at four guide bands."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_film_uncut as film
import run_phase4_tilt_transfer as wide
from run_phase4_film_uncut import ROOT,base,check,pilot,plain,snap,EVIDENCE

SPEC = ROOT/'config/task/phase4_film_pairs_v1.json'
PRIOR = EVIDENCE/'phase4_film_uncut_v1/summary.json'


def registration(build):
    plan = film.registration(build)
    spec = base.load(SPEC)
    proof = base.load(PRIOR)
    check(base.sha256(PRIOR)==spec['prior'] and proof['passed']
          and plan['mechanical_sources']==proof['sources']
          and spec['primary']==['original_correlated_dropout']*2
          and spec['control']==['native_independent','original_correlated_dropout'],'unqualified film')
    batch = snap.pairs.registration()
    batch.update(stage=spec['id'], cross_section=plan['cross_section'], build=plan['build'],
                 transfer_optics=spec,mechanical_sources=proof['sources'])
    for i,job in enumerate(batch['probes'].values()):
        job.update(seed=spec['seed_base']+10*i)
    files = [SPEC,PRIOR,Path(__file__),Path(wide.__file__),Path(wide.station.__file__),
             Path(wide.station.stereo.__file__),ROOT/'scripts/learn/phase4_film_check.py']
    for f in files:
        batch['acquisition_sources'][f.relative_to(ROOT).as_posix()] = base.sha256(f)
    return batch


def worker(port,jobs):
    native = plain.stage
    def stage(code,kind):
        return film.taper(native(code,kind))
    results = {}
    with patch.object(plain,'stage',stage),patch.object(wide,'Trial',snap.pairs.PairTrial):
        for job in jobs:
            results.update(wide.worker(port,[job]))
    return results


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build),worker)
