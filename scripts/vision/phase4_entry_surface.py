"""Single-exposure P1 surface geometry. This worker cannot see joint data or grant motion."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_work_channel as work
from phase4_work_chart_v2 import datum,face,far_axis,lift,tip,unit,require,Unreadable


def exposed_wall(rgb,z,valid,a):
    u,d = np.meshgrid(np.arange(-25,30),np.arange(155,-1,-1))
    x,y = a.pixels(u,d)
    require(x.min()>=0 and x.max()<1920 and y.min()>=0 and y.max()<1440)
    skin = face(rgb[y,x])
    edge = 155-skin.argmax(0)
    centre = abs(u[0]-2)<8
    level = float(np.median(edge[centre]))
    require(85<=level<=110 and np.ptp(edge[centre])<=3)
    require(np.all(skin[(d<level-3)&(d>=level-10)&(abs(u-2)<=24)]))
    try:
        return tip.first.current_front(rgb,z,valid,a)
    except Unreadable:
        # Bilateral depth is permitted only with a visible central metal shadow.
        return tip.exposed_sides(rgb,z,valid)


def measure(inputs,_constants):
    rgb,z,valid = inputs
    stage = 'far_edge'
    try:
        a = datum(rgb,z,valid,36)
        u = far_axis(rgb,z,valid,a)
        stage = 'wall'
        obs = exposed_wall(rgb,z,valid,a)
        stage = 'chord'
        front = np.array(obs['front_m'])
        far = np.array(lift(a.x,a.y,a.depth))
        normal = unit(np.cross(u,far-front))
        half = .0005*obs['rim_px']/a.scale
        require(.00015<=half<=.00045 and 8<=obs['rim_px']<=18 and obs['wall_samples']>=24)
        chord = far+half*normal-front
        v = unit(np.cross(normal,u)+half/np.linalg.norm(chord)*normal)
        length = float(1000*(v@chord))
        require(abs(chord@u)<.0004 and 10.5<length<12.)
        return dict(observed=True,front_m=front.tolist(),u=u.tolist(),v=v.tolist(),
                    length_mm=length,samples=obs['wall_samples'],bilateral='sides' in obs)
    except (Unreadable,np.linalg.LinAlgError):
        return dict(observed=False,reason=stage)


@contextmanager
def channel(constants):
    with patch.object(work,'__file__',__file__),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    with patch.object(work,'observe',measure):
        work.worker()
