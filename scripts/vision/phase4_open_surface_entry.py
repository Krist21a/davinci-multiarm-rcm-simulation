"""Simulated unprinted stock. Fit the open blade and proposed uncut entrance in one exposure."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_station as station
from phase4_open_station import work,window,check
import phase4_wall_fit as wall
import phase4_closed_surface as chart


def measure(inputs,constants,geometry,calibrated):
    result = station.measure(inputs,constants,geometry,calibrated)
    result.update(entrance=None,failed_at='blade')
    if not result.get('observed') or not result['profiles']['station']['valid']:
        return result
    views = tuple(window.Window(a) for a in inputs)
    try:
        result['failed_at'] = 'datum'
        ref = chart.datum(*views,36)
        far,axes,half,error = chart.reference_frame(views,ref,geometry['rim'],geometry['bearing'])
        check(np.linalg.norm(far-result['edge_m'])<1.e-9)
        result['failed_at'] = 'wall'
        front,quality = wall.bilateral(*views,ref)
        length = float((far-front['front_m'])@axes[1])*1000.
        result['failed_at'] = 'length'
        check(10.5<length<12.)
        result['failed_at'] = 'surface'
        lateral = geometry['lateral']
        along = float(chart.design(0)@geometry['along'])
        check(abs(lateral)<.15 and -10.<along<-3. and abs(geometry['bias_mm'])<.05)
        normal,count = chart.surface(views,ref,far,axes,lateral,along,half)
        local = [lateral,along-chart.DISTANCE,normal+geometry['bias_mm']]
        point = far+.001*(np.asarray(local)@axes)
        result.update(failed_at=None,entrance=dict(uncut_hypothesis=True,front_m=front['front_m'],
            axes=axes.tolist(),depth_check_mm=error,half_mm=half,local_mm=local,samples=count,
            wall=quality,point_m=point.tolist(),length_mm=length))
    except (ValueError,KeyError,IndexError,TypeError,ArithmeticError,np.linalg.LinAlgError):
        pass
    return result


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = station.base.model.calibration()
    calibrated = station.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed,calibrated)):
        work.worker()
