"""Single-shutter choice between two calibrated profiles. Ambiguity blocks measurement."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

from phase4_open_rotation import blade,base,work,wall,window,check,fit,unique

PROFILE = Path(__file__).resolve().parents[2]/'validation/task/phase4_open_station_v1/calibration/profile.json'
PIN = '3658318a8b21265b9f2b3415674e6f3808def81f3a99f892d8beee1fcd2fe261'


def calibration():
    raw = PROFILE.read_bytes()
    check(sha256(raw).hexdigest()==PIN)
    model = np.asarray(json.loads(raw),dtype=float)
    check(model.shape==(23,4) and np.isfinite(model).all() and np.max(abs(model))<12.
          and np.array_equal(model[:,0],np.linspace(-4.3,.1,23)) and (model[:,1]>model[:,2]).all())
    model.flags.writeable = False
    return model


def measure(inputs,constants,geometry,calibrated):
    reports = {}
    def observe(rgb,depth,valid,offsets,config):
        check(set(config)=={'flanks','profile'})
        prior = blade.flanks.observe(rgb,depth,valid,offsets,config['flanks'])
        check(prior['observed'] and prior['jaw']=='open')
        rows = blade.sections(rgb,depth,valid,blade.datum(rgb,depth,valid,36))
        profile = np.asarray(config['profile'])
        choices = []
        for mode in ('original','station'):
            report = reports[mode] = dict(updates_mm=[],valid=False)
            try:
                if mode=='original':
                    # Keep the frozen solver as a separate check on the diagnostic iteration trace.
                    tip,rms = fit(profile,rows,prior['tip_m'],report,blade.project)
                    check((tip,rms)==blade.register(profile,rows,prior['tip_m']))
                else:
                    tip,rms = fit(calibrated,rows,prior['tip_m'],report,blade.project)
                vector = np.subtract(prior['edge_m'],tip)*1000.
                along = float(vector@prior['axes'][1])
                check(1.<along<12.5)
                report['valid'] = True
                choices.append(dict(prior,rough_m=prior['tip_m'],tip_m=tip,profile_rms=rms,
                                    samples=int(rows[blade.FIT,4].sum()),vector_mm=vector.tolist(),along_mm=along))
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                pass
        return unique(choices)

    with patch.object(blade,'observe',observe):
        item = base.measure(inputs,constants,geometry)
    return dict(item,profiles=reports)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = base.model.calibration()
    calibrated = calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed,calibrated)):
        work.worker()
