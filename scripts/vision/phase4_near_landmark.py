"""A dedicated uncut entrance hypothesis. The camera process has no encoder or control access."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_bisector_observer as near
from phase4_bisector_observer import window,work,require
from phase4_entry_direction import surface

sensor = surface.sensor


def measure(inputs,constants,geometry):
    entry = near.measure(inputs,constants,geometry)
    require(entry.get('observed') is True and entry.get('state')=='near' and entry['jaw']=='closed'
            and entry['samples']>=24 and 10.5<entry['length_mm']<12.)
    arrays = tuple(window.Window(a) for a in inputs)
    base = surface.previous.BASE(arrays,constants)
    mark = base.get('landmark')
    require(base['jaw']=='closed' and mark and type(mark['prefix']) is int and mark['prefix']==0
            and not mark['cross_checked'] and base['chart']['state']=='near')
    tip = np.asarray(entry['tip_m'])
    front = np.asarray(entry['front_m'])
    require(tip.shape==front.shape==(3,) and np.isfinite([tip,front]).all()
            and .10<front[2]<.16 and .10<tip[2]<.16
            and np.linalg.norm(front-base['front_m'])<=.0004)
    ref = sensor.datum(*arrays,36)
    far,axes,half,error = sensor.reference_frame(arrays,ref,geometry['rim'],geometry['bearing'])
    require(np.allclose(axes[:2],[entry['u'],entry['v']],rtol=0.,atol=1.e-9))
    lateral = geometry['lateral']
    along = float(sensor.design(mark['prefix'])@geometry['along'])
    require(abs(lateral)<.15 and -10.<along<-3. and abs(geometry['bias_mm'])<.05)
    normal,count = sensor.surface(arrays,ref,far,axes,lateral,along,half)
    local = [lateral,along-sensor.DISTANCE,normal+geometry['bias_mm']]
    point = far+.001*(np.asarray(local)@axes)
    chart = dict(axes=axes.tolist(),far_m=far.tolist(),depth_check_mm=error,half_mm=half,
                 local_mm=local,samples=count)
    landmark = dict(prefix=mark['prefix'],point_m=point.tolist(),displacement_m=(point-tip).tolist(),
                    cross_checked=False)
    return dict(mode='measured',jaw='closed',chart=chart,landmark=landmark,tip_m=tip.tolist(),
                front_m=front.tolist(),entry=entry,uncut_hypothesis=True)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    fixed = surface.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(a,c,fixed)):
        work.worker()
