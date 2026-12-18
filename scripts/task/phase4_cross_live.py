"""Cross-check two near frames against both parked frames before the third adjustment."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_pair_heading as paired
from phase4_approach_live import ORIGINAL,visible

MODE = 'cross'


def near(d,n,*args):
    if n!=2:
        return ORIGINAL(d,n,*args)
    return paired.near(d,n,*args,mode=MODE)


@contextmanager
def development():
    with patch.object(visible,'near',near):
        yield
