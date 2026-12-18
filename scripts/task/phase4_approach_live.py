"""Measure a closed approach before the third adjustment, not just before opening."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_early_wall as early
from phase4_wall_live import geo,tags,visible,measurement

ORIGINAL = visible.near


def near(d,n,station,*args):
    if n!=2:
        return ORIGINAL(d,n,station,*args)
    cycle = d['cycles']['2']
    R = geo.orthogonal(station['cam_R'])

    def corrected(views,ref):
        shots = [measurement(cycle['images'][key],o,R)
                 for key,o in zip(tags(2)[:2],views,strict=True)]
        return early.estimate(cycle['approach'],views,ref,shots)

    with patch.object(visible.local,'estimate',corrected):
        return visible.local.near(d,n,station,*args)


@contextmanager
def development():
    with patch.object(visible,'near',near):
        yield
