"""One last controlled P1 test of the joint effects of surface albedo and rim thickness."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_film_pairs as light
import run_phase4_material as dark
from run_phase4_material import pilot,base,check,ROOT

PRIOR = ROOT/'validation/task/phase4_consistent_depth_v1/summary.json'
SPEC = dict(id='phase4_dim_film_v1',primary=['original_correlated_dropout']*2,
            control=['native_independent']*2,
            scope='Four fixed film controls with dark stock albedo. Same 4/12/2 preflight, 200 ms, '
                  'no authorization. Require matched mechanics and unchanged sensor depth. '
                  'Known P1 inputs only. No new samples.')


def registration(build,height):
    batch = dark.registration(build,height)
    ref = light.registration(build)
    check(base.sha256(PRIOR)=='763d4e7bed3f63b24be6aa02aa58e785d24b250dcd94d098d5da3a11d3ad6b72'
          and not any(v['passed'] for v in base.load(PRIOR)['scores'].values()),'changed baseline')
    batch.update(stage=SPEC['id'],transfer_optics=SPEC,cross_section=ref['cross_section'])
    for name,p in batch['probes'].items():
        q = ref['probes'][name]
        check(q['offset_mm']==p['offset_mm'] and q['band']==p['band'],'unmatched controls')
        p.update(seed=q['seed'],paired_wide_seed=q['seed']+1)
    pins = batch['acquisition_sources']
    for f in (PRIOR,Path(__file__),Path(light.__file__),ROOT/'scripts/learn/phase4_dim_film_check.py'):
        pins[f.relative_to(ROOT).as_posix()] = base.sha256(f)
    pins.update(ref['mechanical_sources'])
    return batch


def worker(port,jobs):
    original = dark.shade
    with patch.object(dark,'shade',lambda src:light.film.taper(original(src))):
        return dark.worker(port,jobs)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--height',type=Path,required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build,a.height),worker)
