"""P1 surface localization with a complete strip parallel to the measured near edge."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_entry_surface as original
from phase4_entry_surface import face,tip,require,Unreadable,work


def continuous(skin):
    require(skin.shape==(156,49) and skin.dtype==bool and skin.any(0).all())
    edge = 155-skin.argmax(0)
    u = np.arange(-24,25)
    centre = edge[abs(u)<8]
    require(85<=np.median(centre)<=110 and np.ptp(centre)<=3)
    # Bound kinks, and reject a notch even if it leaves seven good rows behind it.
    line = np.polyval(np.polyfit(u,edge,1),u)
    require(np.max(np.abs(np.diff(edge)))<=3 and np.max(abs(line-edge))<=3)
    idx = 155-edge+np.arange(4,11)[:,None]
    require(idx.max()<len(skin) and skin[idx,np.arange(49)].all())


def exposed_wall(rgb,z,valid,a):
    u,d = np.meshgrid(np.arange(-22,27),np.arange(155,-1,-1))
    x,y = a.pixels(u,d)
    require(x.min()>=0 and x.max()<1920 and y.min()>=0 and y.max()<1440)
    continuous(face(rgb[y,x]))
    try:
        return tip.first.current_front(rgb,z,valid,a)
    except Unreadable:
        return tip.exposed_sides(rgb,z,valid)


@contextmanager
def channel(constants):
    with patch.object(work,'__file__',__file__),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    with patch.object(original,'exposed_wall',exposed_wall),patch.object(work,'observe',original.measure):
        work.worker()
