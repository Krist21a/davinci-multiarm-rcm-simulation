"""Record the native floating-point entry boundary and its mathematical bin index."""
import argparse
from decimal import Decimal
from pathlib import Path

import numpy as np

import audit_m5_guided_short_gap_attribution_v1 as attribution
from replay_cell_v2 import digest, load, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    cp = attribution.cp
    lock,d = a.out/'registration.json',a.out/'diagnosis.json'
    reg,diag = load(lock),load(d)
    if (diag['registration_sha256']!=digest(lock)
            or digest(Path(attribution.__file__))!=reg['code_sha256']
            or digest(Path(cp.__file__))!=reg['sources']['scripts/vision/cut_perception.py']
            or cp.GAP_BIN_M!=.0005):
        raise ValueError('unregistered diagnostic')
    # The grid starts 1 mm before the apparent entry; the guard extends 1 mm past it.
    exact = (2*Decimal('0.001'))/Decimal('0.0005')
    if exact!=exact.to_integral_value():
        raise ValueError('unexpected native entry geometry')
    ideal = int(exact)
    rays = [tuple(r['uv']) for r in diag['veto_rays']]
    rows = []
    original = cp.CutPerception._gap_scan
    frames = {r['tick']:r for r in diag['native_frames']}
    for tick in reg['plan']['ticks']:
        f = a.frames/(attribution.PRIOR+'_slip_regrasp')/f'{tick:03d}_estimator_input.npz'
        if digest(f)!=reg['frames'][str(tick)]:
            raise ValueError('unsealed estimator frame')
        snap = attribution.snapshot(f)
        captured = []

        def observe(self,mask,sa,sb,pz,z,lat,near,far):
            r = original(self,mask,sa,sb,pz,z,lat,near,far)
            line = near+.001
            edge = float(r['edges'][ideal])
            captured.append(dict(native_first_bin=r['b_start'],occupied_bins=np.flatnonzero(r['occ']).tolist(),
                                 guard_line_hex=float(line).hex(),nominal_edge_hex=edge.hex(),
                                 edge_minus_guard_m=edge-line,nominal_first_bin=ideal,
                                 gap_rays_from_apparent_entry_mm=[float((sa[v,u]-near)*1000) for u,v in rays]))
            return r

        try:
            cp.CutPerception._gap_scan = observe
            est,windows = attribution.replay(snap)
        finally:
            cp.CutPerception._gap_scan = original
        if len(captured)!=1 or len(windows)!=1 or est!=frames[tick]['estimate'] or windows[0]['row']!=frames[tick]['window']:
            raise ValueError('unmatched native window')
        r = captured[0]
        win = windows[0]['row']
        rows.append(dict(tick=tick,**r,native_veto_bins=win['occupied_gap_bins'],
                         veto_bins_after_excluding_pre_guard_bins=[b for b in win['occupied_gap_bins'] if b>=ideal]))
    write(a.out/'bin_boundary.json',dict(base_diagnosis_sha256=digest(d),scorer_sha256=digest(Path(__file__)),rows=rows,
                                        controller_changed=False,authorizes_motion=False))
    for r in rows:
        print(r)


if __name__=='__main__':
    main()
