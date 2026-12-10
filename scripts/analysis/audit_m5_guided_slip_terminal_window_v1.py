"""Show whether the native distal-bin veto has any support inside its literal window."""
import argparse
import sys
from pathlib import Path

import numpy as np

import audit_m5_guided_slip_terminal_trace_v1 as trace
from replay_cell_v2 import digest, load, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    est,_,sha = trace.matching_run(a.out,a.frames)
    diag = a.out/'diagnosis.json'
    prior = load(diag)
    if prior['registration_sha256']!=sha or prior['scorer_sha256']!=digest(Path(trace.__file__)):
        raise ValueError('terminal diagnosis changed')
    e = est[-1]
    if e['tick']!=30:
        raise ValueError('not the third-closure frame')
    f = trace.verify(a.frames/trace.ID,e['file'],e['sha256'])
    snap = trace.snapshot(f)
    cp = trace.cp
    reader = object.__new__(trace.EntryBinPerception)
    reader.__dict__.update(snap['state'])
    original = cp._provable_ahead
    expected = [w for w in prior['rows'][-1]['windows'] if w['site']=='provable']
    if len(expected)!=2 or not all(len(w['occupied_gap_bins']) for w in expected):
        raise ValueError('unknown candidate sequence')
    rows = []

    def record(s,band,occ,b_start,edges,sa,mask,depth,pz,far):
        passed = original(s,band,occ,b_start,edges,sa,mask,depth,pz,far)
        if sys._getframe(1).f_code.co_name!='provable':
            return passed
        ref = expected[len(rows)]
        win = trace.check_window(s,band,occ,b_start,edges,sa,mask,depth,pz,far)
        if win!={k:v for k,v in ref.items() if k not in ('site','passed')} or passed!=ref['passed']:
            raise ValueError('forward window changed')
        stop = s+cp.AHEAD_WINDOW_M+.0005
        idx = np.digitize(sa,edges)-1
        behind = band & ~mask & ((depth>pz+cp.GAP_DEPTH_M)|~np.isfinite(depth)|(depth>=far*.999))
        inside = (sa>=s) & (sa<stop)
        bins = []
        for b in win['occupied_gap_bins']:
            support = behind & (idx==b)
            selected = int((inside&support).sum())
            bins.append(dict(bin=b,edge_minus_window_end_m=float(edges[b]-stop),
                             support_pixels=int(support.sum()),inside_window_pixels=selected,
                             ray_min_offset_from_window_end_mm=float((sa[support].min()-stop)*1000),
                             ray_max_offset_from_window_end_mm=float((sa[support].max()-stop)*1000)))
        rows.append(dict(window=win,veto_support=bins,original_passed=bool(passed)))
        return passed

    try:
        cp._provable_ahead = record
        result = reader.estimate(snap['rgb'],snap['depth'],snap['R'],snap['t'],post_grasp=snap['post_grasp'])
    finally:
        cp._provable_ahead = original
    if result!=e['estimate'] or len(rows)!=len(expected):
        raise ValueError('terminal estimate changed')
    write(a.out/'window_boundary.json',dict(frame_sha256=e['sha256'],diagnosis_sha256=digest(diag),
        scorer_sha256=digest(Path(__file__)),tick=e['tick'],direct=rows[0],memory=rows[1],authorizes_motion=False))
    print(rows[0],flush=True)


if __name__=='__main__':
    main()
