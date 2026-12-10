"""Staging and deterministic split assignment helpers for stage-2 world B."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BANDS = (.0001, .0005, .0015, None)
HINGE = ROOT/'src/tissue/markerless_stage2_hinge_v1.lua'
PROTO = ROOT/'config/learn/markerless_stage2_d2_v1.json'


def sheet(band):
    if band is not None and (type(band) is not float or band not in BANDS):
        raise ValueError('unregistered guide')
    return dict(seam_mode='surface', ruler_print=False, indexed_print=False,
                **({} if band is None else {'guide_band_m': band}))


def stage(source):
    if 'drawTemporalMaterial' in source or 'local function bendTransverse()' in source:
        raise ValueError('not canonical input')
    for anchor, addition in [('local function tissueStep()', HINGE.read_text(encoding='ascii')),
                             ('        if guideKeys then', '        bendTransverse()')]:
        if source.count(anchor) != 1:
            raise ValueError(anchor)
        source = source.replace(anchor, addition+'\n'+anchor)
    return source


def assignments(split):
    if split not in ('D2_train', 'D2_cal', 'D2_val'):
        raise PermissionError('unrecognised or locked split')
    n, base = {'D2_train': (160, 210000),
               'D2_cal': (80, 220000),
               'D2_val': (60, 230000)}[split]
    scenarios = ('nominal', 'relax_large', 'view_bias', 'occlusion_fixed', 'occlusion_moving')
    return [dict(index=i, seed=base+i, guide_band_m=BANDS[i%4], scenario=scenarios[(i//4)%5])
            for i in range(n)]
