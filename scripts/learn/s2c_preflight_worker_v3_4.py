"""Blank channel smoke and independent ready replay. No study paths or scorer in worker."""
import sys

import s2c_online_perception_v3_4 as optics
import s2c_preflight_worker_v3 as frozen
from s2c_preflight_worker_v3_2 import bind


if __name__=='__main__':
    assert sys.argv[2] in ('ready','timing','pair')
    bind(frozen.main,v3=optics)(*sys.argv[1:])
