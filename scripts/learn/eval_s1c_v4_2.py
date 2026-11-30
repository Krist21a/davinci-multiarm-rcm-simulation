"""Paired held-out TRF-start experiment, followed only on qualification by one frozen D_cal run."""
import argparse
from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares
import torch

import eval_s1c_v4_1 as base
import markerless_tool_pose_v4_1 as v41
import markerless_tool_pose_v4_2 as v42
from s1c_oracle_probe_v4_1 import CACHE, EPISODES, RUN, SIGNED, data, io

DELIVERY = '788336c2ec023b7b8126d1e2bdfed88a5d365c5cc83035409e7febf0a7b6a413'
WEIGHTS = dict(main='b8450595e72fc0eaaeea178db59058ecc5276f19ee0cd87ea82c651f9ee5329e',
               hd='920c42639c06f1a8506e605352bd3b2ea2d0530c896e009d7ee4754e44e19940')
SIGMA_SHA = '80a03f5cada1f7c3912d74abc0fd726cbde6f5ebfe6d584158276627c0e63756'
OLD_SHA = '6a7afa3a6d8c89fe1baaf8d072bd6630253c903b92ce4007048d69545ce53f62'
STUDY = io.ROOT/'s1c_solver_v4_2'
REG = STUDY/'registration.json'
UNIT = STUDY/'synthetic_regression.json'
DECISION = STUDY/'decision.json'
PRE = RUN/'preflight_271_v4_2.json'
DEST = io.ROOT/'s1c_eval_dcal_v4_2'
SOURCES = ('eval_s1c_v4_2.py','markerless_tool_pose_v4_2.py','test_s1c_solver_v4_2.py')
RULE = ('All four inherited v4.1 gates and exact 16 trajectories / 271 exposures (253 clear, 18 blocked). '
        'Reproduce v4.1 accepted/reason for every exposure, accepted TCP within 1e-9 m. On all clear '
        'frames per domain: accepted count >= v4.1, accepted 3D TCP p50 <= v4.1 and >2mm rate <= v4.1, '
        'unrounded, no noninferiority margin. At least one FK domain must strictly improve coverage, '
        'median or outlier rate. Zero first-fit short-stalls in every new domain. A short-stall means '
        'nfev<=3, ftol termination (status 2 or 4), nonstationary (SciPy optimality>1e-8), and '
        'max abs translation / rotation parameter updates <=1e-8 m / 1e-7 rad. Measured independently '
        'of whether the jaw starts exactly on a bound. Report unconditional short calls too, including '
        'later fixed-correspondence ICP rounds; they are not all stalled initial fits. '
        'No tolerance/threshold/weight/sigma or candidate selection on D_cal. Any failed domain blocks all D_cal.')


def pins():
    seal = io.read(data.checked(base.DEST/'delivery_sha256.json',DELIVERY))
    for name,h in {**seal['historical_sha256_verified'],**seal['new_files_sha256']}.items():
        data.checked(data.REPO/name,h)
    sig = io.read(data.checked(base.SIGMA,SIGMA_SHA))
    old = io.read(data.checked(base.PRE,OLD_SHA))
    if sig['weights']!=WEIGHTS or old['weights']!=WEIGHTS or sig['domains']!=old['sigma']:
        raise ValueError('frozen inference mismatch')
    return sig['domains'],old


def registration():
    base.bind('D_train')
    pins()
    rules = base.verify_registration()['rules']
    eps = base.heldout_episodes()
    if len(eps)!=16 or {e['index'] for e in eps}!=set(EPISODES) or sum(len(e['frames']) for e in eps)!=271:
        raise ValueError('wrong replay cohort')
    STUDY.mkdir(exist_ok=False)
    io.write(REG,dict(amendment_sha256=SIGNED,baseline_sha256=OLD_SHA,baseline_delivery_sha256=DELIVERY,
                      sigma_uv_sha256=SIGMA_SHA,weights=WEIGHTS,rule=RULE,inherited_rules=rules,
                      episodes={str(e['index']):io.fingerprint(e['frames']) for e in eps},
                      source_sha256=io.sources(*SOURCES)))


def verify():
    reg = io.read(REG)
    if (reg['amendment_sha256']!=SIGNED or reg['rule']!=RULE or reg['source_sha256']!=io.sources(*SOURCES) or
        reg['weights']!=WEIGHTS or reg['baseline_delivery_sha256']!=DELIVERY or reg['baseline_sha256']!=OLD_SHA or
        reg['sigma_uv_sha256']!=SIGMA_SHA or reg['inherited_rules']!=base.verify_registration()['rules']):
        raise ValueError('frozen v4.2 registration mismatch')
    return reg


def traced_estimate(module,reader,args,kwargs):
    calls = []
    def observe(fun,x0,**opts):
        start = x0.copy()
        fit = least_squares(fun,x0,**opts)
        delta = np.abs(fit.x-start)
        first_short = fit.nfev<=3
        stalled = (first_short and fit.status in (2,4) and fit.optimality>1e-8 and
                   delta[:3].max()<=1e-7 and delta[3:6].max()<=1e-8)
        calls.append(dict(nfev=int(fit.nfev),status=int(fit.status),optimality=float(fit.optimality),
                          start_jaw=float(start[6]),end_jaw=float(fit.x[6]),lo=float(opts['bounds'][0][6]),
                          hi=float(opts['bounds'][1][6]),rot_step_inf_rad=float(delta[:3].max()),
                          tcp_step_inf_m=float(delta[3:6].max()),short_stall=bool(stalled)))
        return fit
    # Only the joint, seven-variable TRF is instrumented (not the 6-DOF seed-refinement helper).
    with patch.object(module,'least_squares',observe):
        res = reader.estimate(*args,**kwargs)
    return dict(res,trf=calls)


class PairedReader:
    def __init__(self,cad,features):
        self.readers = {name:(mod,mod.Reader(cad,features)) for name,mod in (('v41',v41),('v42',v42))}

    def estimate(self,*args,**kwargs):
        rows = {name:traced_estimate(mod,reader,args,kwargs) for name,(mod,reader) in self.readers.items()}
        # The sensor router scores the candidate; baseline is scored independently after both return.
        return dict(rows['v42'],baseline=rows['v41'])


def trace_counts(rows):
    traces = [r['trf'] for r in rows]
    return dict(frames=len(rows),attempted=sum(bool(t) for t in traces),not_attempted=sum(not t for t in traces),
                first_nfev_le3=sum(bool(t) and t[0]['nfev']<=3 for t in traces),
                first_ftol_le3=sum(bool(t) and t[0]['nfev']<=3 and t[0]['status'] in (2,4) for t in traces),
                first_stalled=sum(bool(t) and t[0]['short_stall'] for t in traces),
                any_round_stalled=sum(any(c['short_stall'] for c in t) for t in traces),
                any_round_nfev_le3=sum(any(c['nfev']<=3 for c in t) for t in traces),
                later_rounds_nfev_le3=sum(c['nfev']<=3 for t in traces for c in t[1:]))


def key(row):
    return row['index'],row['frame']


def compare(rows,baseline,sigmas,rules):
    after = base.groups(rows)
    original = base.checks(after,sigmas,rules)
    checks,details = {},{}
    for domain in base.DOMAINS:
        archive = {key(r):r for r in baseline['frames'][domain]}
        rs = rows[domain]
        if len(archive)!=271 or len(rs)!=271 or {key(r) for r in rs}!=set(archive):
            raise ValueError('nonidentical frame set')
        old_trace = []
        paired = []
        transitions = Counter()
        for r in rs:
            a,b = archive[key(r)],r['baseline']
            if (a['visibility']!=r['visibility'] or a['loaded']!=r['loaded'] or a['reason']!=b['reason'] or
                    a['accepted']!=b['accepted'] or (a['accepted'] and
                    not np.allclose(a['tcp_m'],b['tcp_m'],atol=1e-9,rtol=0))):
                raise ValueError(f'v4.1 reproduction mismatch: {domain}, {key(r)}')
            old_trace.append(b)
            transitions[a['reason']+' -> '+r['reason']] += 1
            if a['accepted'] and r['accepted'] and r['visibility']=='coarse_clear':
                paired.append((a,r))
        prev,n = baseline['all'][domain],after[domain]
        ot,nt = trace_counts(old_trace),trace_counts(rs)
        oe,ne = prev['clear_tcp'],n['clear_tcp']
        c = n['clear_accepted']>=prev['clear_accepted']
        m = ne['n']>0 and ne['p50_m']<=oe['p50_m']
        o = ne['n']>0 and ne['outlier_gt_2mm_count']*oe['n']<=oe['outlier_gt_2mm_count']*ne['n']
        strict = ne['n']>0 and (n['clear_accepted']>prev['clear_accepted'] or ne['p50_m']<oe['p50_m'] or
                                ne['outlier_gt_2mm_count']*oe['n']<oe['outlier_gt_2mm_count']*ne['n'])
        checks[domain] = dict(inherited=original[domain],coverage_not_worse=c,p50_not_worse=m,
                              outlier_rate_not_worse=o,zero_first_stalls=nt['first_stalled']==0,strict_gain=strict)
        common = {v:base.dist([pair[i]['error_m']*1000 for pair in paired]) for i,v in enumerate(('v41','v42'))}
        details[domain] = dict(v41=prev,v42=n,trf_v41=ot,trf_v42=nt,reason_transitions=transitions,
                               common_clear_accepted_tcp_mm=common)
    passed = (all(all(d['inherited'].values()) and all(d[t] for t in ('coverage_not_worse','p50_not_worse',
                     'outlier_rate_not_worse','zero_first_stalls')) for d in checks.values()) and
              any(d['strict_gain'] for k,d in checks.items() if k.endswith('rgb_fk')))
    return dict(passed=passed,checks=checks,paired=details)


def preflight():
    base.bind('D_train')
    reg = verify()
    sigmas,old = pins()
    unit = io.read(UNIT)
    if not unit['passed'] or unit['registration_sha256']!=data.sha(REG):
        raise PermissionError('numeric regression not passed')
    eps = base.heldout_episodes()
    if {str(e['index']):io.fingerprint(e['frames']) for e in eps}!=reg['episodes']:
        raise ValueError('foreign replay')
    nets,fit,_,support = base.models()
    if fit['weights']!=WEIGHTS:
        raise ValueError('wrong weights')
    reader = PairedReader(io.cutter(CACHE.parent),support['features'])
    rows = base.evaluate(eps,nets,reader,sigmas)
    result = compare(rows,old,sigmas,reg['inherited_rules'])
    io.write(PRE,dict(registration_sha256=data.sha(REG),unit_sha256=data.sha(UNIT),weights=WEIGHTS,
        sigma_uv_sha256=SIGMA_SHA,sigma=sigmas,all=base.groups(rows),
        loaded=base.groups({k:[r for r in rs if r['loaded']] for k,rs in rows.items()}),result=result,frames=rows))
    io.write(DECISION,dict(status='RELEASE_D_CAL_ONCE' if result['passed'] else 'BLOCKED_AT_D_TRAIN',
                           preflight_sha256=data.sha(PRE),release_dval=False,release_h1=False))
    print('preflight decision',result['passed'],result['checks'],flush=True)


def dcal():
    # No evaluation-split manifest or frame is opened before authorization and exclusive reservation.
    decision = io.read(DECISION)
    if decision['status']!='RELEASE_D_CAL_ONCE':
        raise PermissionError('all four v4.2 domains must qualify')
    pre = io.read(data.checked(PRE,decision['preflight_sha256']))
    reg = verify()
    sigmas,old = pins()
    result = compare(pre['frames'],old,sigmas,reg['inherited_rules'])
    if (result!=pre['result'] or not result['passed'] or pre['registration_sha256']!=data.sha(REG) or
        pre['unit_sha256']!=data.sha(UNIT) or pre['weights']!=WEIGHTS or pre['sigma_uv_sha256']!=SIGMA_SHA):
        raise PermissionError('v4.2 release evidence mismatch')
    base.bind('D_cal')
    nets,fit,_,support = base.models()
    if fit['weights']!=WEIGHTS:
        raise ValueError('unfrozen model')
    reader = v42.Reader(io.cutter(CACHE.parent),support['features'])
    DEST.mkdir(exist_ok=False)
    io.write(DEST/'registration.json',dict(decision_sha256=data.sha(DECISION),weights=WEIGHTS,sigma_uv_sha256=SIGMA_SHA,
        source_sha256=reg['source_sha256'],scope='once, frozen D_cal inference, no tuning or split release'))
    rows = base.evaluate(data.split_manifest('D_cal'),nets,reader,sigmas)
    whole = base.groups(rows)
    loaded = base.groups({k:[r for r in rs if r['loaded']] for k,rs in rows.items()})
    if any((g['frames'],g['clear'],g['blocked'])!=(670,643,27) for g in whole.values()) or any(
            (g['frames'],g['clear'],g['blocked'])!=(460,451,9) for g in loaded.values()):
        raise ValueError('wrong D_cal population')
    io.write(DEST/'evaluation.json',dict(registration_sha256=data.sha(DEST/'registration.json'),all=whole,
        loaded=loaded,all_27_rejected={k:g['blocked_rejected']==27 for k,g in whole.items()},frames=rows,
        release_dval=False,release_h1=False))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=('register','preflight','dcal'))
    phase = parser.parse_args().phase
    torch.set_num_threads(2)
    {'register':registration,'preflight':preflight,'dcal':dcal}[phase]()


if __name__=='__main__':
    main()
