"""Export the verified dVRK geometry using the repository's build environment."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'build'))
import instruments

MODELS = ('420179','420172','420093')


def export(out):
    arrays = {}
    for model in MODELS:
        g = instruments.geometry(model)
        p = model+'_'
        jaw_max = instruments.descriptor(model)['kinematics']['jaw_limits_rad'][1]
        if g['hinge_jaw_range_rad'] is not None:
            jaw_max = min(jaw_max,g['hinge_jaw_range_rad'][1])
        for key in ('hinge_Y','tip_Y','T_PY','T_Y_tip','hinge_slope_m_per_rad'):
            arrays[p+key] = np.asarray(g[key])
        arrays[p+'jaw_max'] = np.asarray(jaw_max)
        for part in ('yaw_mesh','pitch_mesh','jaw_plus','jaw_minus'):
            arrays[p+part+'_V'],arrays[p+part+'_F'] = g[part]
    with out.open('xb') as f:
        np.savez_compressed(f,**arrays)


if __name__=='__main__':
    export(Path(sys.argv[1]))
