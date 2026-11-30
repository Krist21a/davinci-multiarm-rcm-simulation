"""Pure held-out scoring. Missing observations never count as zero residuals."""
from collections import Counter

import numpy as np

BANDS = (.0001,.0005,.0015,None)


def distribution(values):
    x = np.asarray(values,dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite observed residual')
    return dict(n=len(x),p50=float(np.median(x)) if len(x) else None,
                p90=float(np.percentile(x,90)) if len(x) else None,
                max=float(x.max()) if len(x) else None,mean=float(x.mean()) if len(x) else None)


def target(interval,aperture):
    return bool(aperture and interval is not None and .009<=interval[0]<=interval[1]<=.010)


def ambiguity(interval):
    if interval is None:
        return 'ABSTAIN'
    return ('interval_spanning_7mm_and_10mm' if interval[0]<=.007 and interval[1]>=.010
            else 'interval_excludes_at_least_one_state')


def trajectory(frames):
    seen = [f for f in frames if f['loaded'] and f['interval_m'] is not None]
    return dict(non_abstained_frames=len(seen),
                covered=all(f['interval_m'][0]<=f['truth_m']<=f['interval_m'][1] for f in seen) if seen else None,
                max_abs_error_m=max((abs(f['s_m']-f['truth_m']) for f in seen),default=None))


def conformal_coverage(episodes):
    used = [e for e in episodes if e['covered'] is not None]
    n,m = len(used),sum(e['covered'] for e in used)
    return dict(episodes=len(episodes),effective=n,abstained=len(episodes)-n,covered=m,
                coverage=m/n if n else None,pass_ge_0p90=(10*m>=9*n) if n else None,
                episode_max_abs_error_mm=distribution([1000*e['max_abs_error_m'] for e in used]))


def uncut(frames):
    fs = [f for f in frames if f['truth_m']==0.]
    return dict(frames=len(fs),aperture_fp=sum(f['aperture_supported'] for f in fs),
                finite_length_fp=sum(f['s_m'] is not None for f in fs),
                false_targets=sum(target(f['interval_m'],f['aperture_supported']) for f in fs))


def slit_summary(episodes,stereo):
    fs = [f for e in episodes for f in e['frames']]
    loaded = [f for f in fs if f['loaded']]
    targets = [f for f in loaded if target(f['interval_m'],f['aperture_supported'])]
    wrong = sum(not .009<=f['truth_m']<=.010 for f in targets)
    out = dict(G3=dict(loaded_sheet_frames=len(loaded),issued_targets=len(targets),false_targets=wrong,
        true_in_target_frames=sum(.009<=f['truth_m']<=.010 for f in loaded),passed=wrong==0,
        uncut_loaded=uncut(loaded),uncut_pre_reference_self_pair_probe=uncut([f for f in fs if not f['loaded']]),
        uncut_all_sheet_including_probes=uncut(fs)),
        loaded_reader_reasons=Counter(f['reason'] or 'estimated' for f in loaded),
        G4=conformal_coverage(episodes),
        G4_by_band={('null' if band is None else str(band)):conformal_coverage(
            [e for e in episodes if e['guide_band_m']==band]) for band in BANDS})
    if stereo:
        out['G5'] = {}
        for subset in ('stationary_hold','closed_eligible'):
            group = [f for f in loaded if f[subset]]
            errors = [1000*x for f in group for x in f['chord_errors_m'].values()]
            stats = distribution(errors)
            out['G5'][subset] = dict(eligible_frames=len(group),observed_frames=sum(bool(f['chord_errors_m']) for f in group),
                possible_stations=5*len(group),observed_stations=len(errors),abs_error_mm=stats,
                pass_median_lt_0p25mm=stats['p50']<.25 if errors else None)
    return out
