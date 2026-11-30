"""One frozen D_cal and a conditional D_val, under the explicit Main 14/16 waiver."""
import argparse
import math
import os
from pathlib import Path
import sys

import torch

import eval_s1b_v4_1 as study
from cache_s1b_v4 import PROTOCOLS
from stage1_dval_metrics_v1 import uncut

base,data,io = study.base,study.data,study.io
CAL,VAL = study.CAL,study.VAL
OLD_VAL = study.ROOT/'stage1_eval_dval_v1'
OLD_CAL = study.ROOT/'s1c_eval_dcal_v4_2/evaluation.json'
RESULT_PINS = {
    study.PRE:'11eaa8bf61d13b69d60493da07ad5948083a317fc6375535d10f4720304bfdfb',
    io.HERE/'s1b_reader_v4_1.py':'6816c21e3e43801cbf6ed51b8e434f8cbe40a8aa149005aba0755bfc6046dc68',
    study.STUDY/'delivery_sha256.json':'875c0ee39ddd07091f87cff2c1407473c1523a923d5c2ffaba546c49cd76454f',
    study.PDEC:'8d1eef69cd7aaedb58c2a94b04163a38a8edb725286474653a3856517be28c1a',
    base.SEAL:'65c78b129faf60e3782179888e907298f9854d3dc15829520a2489aa0704fa16',
    OLD_VAL/'delivery_sha256.json':'2d57e83a96021e9dc19db6146ecb228ba250f520d0b2f24ae506a3f32f203f5a',
    OLD_VAL/'evaluation.json':study.VAL_SHA,OLD_CAL:base.prior.C_SHA,
    **{study.RUN/f's1b_tracker_v4_{v}.pt':h for v,h in study.WEIGHTS.items()}}
EXPECTED_N = dict(zip(base.DOMAINS,(14,15,16,16),strict=True))
RELEASE = dict(calibration='All four domains calibrated: alpha=.05, sorted maxima of non-abstaining '
    'loaded episodes, exact one-based k=ceil(.95*(n+1))<=n. No gradients, refit or radius selection.',
    main_effective='Main RGB-D n>=30/40.',loaded_uncut='In every domain, zero TARGET on loaded uncut '
    'frames. Aperture FP and finite-length FP are distinct diagnostics, not TARGET actions.',
    provenance='These are the D_cal release conditions in this authorization, not the historical +2-count '
    'rule. Historical decisions, protocol and G1-G6 definitions are unchanged.',
    validation='Once if qualified; frozen D_cal radii, reported G1-G2 from pinned S1-C D_val, frozen S1-B '
    'predictions for G3-G5 and native archived Main G6. D_val has previously been reviewed, not a fresh blind test.')
NEW_SOURCES = ('run_s1b_v4_1_authorized.py','test_s1b_v4_1_authorized.py')


class SplitLock:
    def __init__(self):
        self.active = None

    def __call__(self,event,args):
        if event not in ('open','os.scandir','os.listdir','os.mkdir') or not isinstance(args[0],(str,bytes)):
            return
        parts = {p.lower() for p in Path(os.fsdecode(args[0])).parts}
        raw = parts & {'d_train','d_cal','d_val'}
        if (any('h1_holdout' in p for p in parts) or raw and (raw!={self.active} or event=='os.mkdir')):
            raise PermissionError('raw split not authorized')
        study.readonly(event,args)


def waiver(summary,old):
    checks = study.pre_checks(summary,old)
    counts = {k:s['episode_max_error_mm']['n'] for k,s in summary.items()}
    # The original coverage flag is GLOBAL and therefore repeated as false in four rows.
    if counts!=EXPECTED_N or any(t['coverage'] or not all(v is True for q,v in t.items() if q!='coverage')
                                 for t in checks.values()):
        raise PermissionError('waiver is limited to one known missing Main RGB-D episode')
    return dict(domain='main_stream_rgbd',observed=14,required=15,total=16,effective_by_domain=counts,
                only_failure='global coverage: exactly one Main RGB-D episode short',
                historical_status='BLOCKED_AT_D_TRAIN',original_checks=checks)


def authorization():
    historical = study.pins()
    for path,h in RESULT_PINS.items():
        data.checked(path,h)
    for root,field in ((study.STUDY,'new_files_sha256'),(OLD_VAL,'files_sha256')):
        for name,h in io.read(root/'delivery_sha256.json')[field].items():
            data.checked(data.REPO/name,h)
    for name,h in io.read(OLD_VAL/'delivery_sha256.json')['registered_frozen_pins'].items():
        data.checked(name,h)
    if io.read(study.REG)!=study.spec_record():
        raise ValueError('historical reader registration mismatch')
    pre = io.read(study.PRE)
    summary = base.summarize(pre['records'],6)
    allowed = waiver(summary,historical['stats']['v31'])
    if (summary!=pre['summary'] or pre['checks']!=allowed['original_checks'] or pre['passed'] is not False
            or pre['registration_sha256']!=data.sha(study.REG) or pre['weights']!=study.WEIGHTS):
        raise ValueError('preflight evidence mismatch')
    return dict(authority='Explicit one-time user waiver of the 14/16 Main RGB-D internal preflight only.',
        waiver=allowed,release_rule=RELEASE,weights=study.WEIGHTS,protocols_sha256=PROTOCOLS,
        input_sha256={str(p.relative_to(data.REPO).as_posix()):h for p,h in RESULT_PINS.items()},
        sources_sha256=io.sources(*NEW_SOURCES),study_registration_sha256=data.sha(study.REG),
        gradient_updates=0,authorized_D_cal_executions=1,conditional_D_val_executions=1,release_h1=False)


def reserve(dest,spec,lock,split):
    dest.mkdir(exist_ok=False)
    io.write(dest/'registration.json',spec)
    lock.active = split.lower()


def cohort(split,prior):
    eps = base.open_40(split)
    ids = {str(e['index']):io.fingerprint(e['frames']) for e in eps}
    frames = sum(len(e['frames']) for e in eps)
    loaded = sum(len(e['frames'])-e['reference'] for e in eps)
    if ids!=prior or (frames,loaded)!=({'D_cal':(670,460),'D_val':(693,473)}[split]):
        raise ValueError('different trajectories or exposures from sealed tool cohort')
    for e in eps:
        names = [r['name'] for r in e['frames']]
        if len(names)!=len(set(names)) or any(Path(n).name!=n for n in names) or not e['frames'][e['reference']]['has_sheet']:
            raise ValueError('invalid reference or ambiguous frame identity')
    return eps,ids


def collect(eps,models,engine):
    rs = engine.evaluate(eps,models)['v4']
    if set(rs)!=set(base.DOMAINS):
        raise ValueError('missing domain')
    for episodes in rs.values():
        for e,row in zip(eps,episodes,strict=True):
            if e['index']!=row['index'] or e['guide_band_m']!=row['guide_band_m']:
                raise ValueError('wrong trajectory pairing')
            for i,(raw,f) in enumerate(zip(e['frames'],row['frames'],strict=True)):
                if (raw['name']!=f['frame'] or raw['has_sheet']!=f['has_sheet'] or f['loaded']!=(i>=e['reference'])
                    or f['loaded'] and not f['has_sheet'] or not math.isfinite(f['truth_m'])
                    or f['s_m'] is not None and (not math.isfinite(f['s_m']) or not f['aperture_supported'])):
                    raise ValueError('unpaired frame or finite estimate without aperture support')
            residuals = [abs(f['s_m']-f['truth_m']) for f in row['frames'] if f['loaded'] and f['s_m'] is not None]
            if max(residuals,default=None)!=row['max_abs_error_m']:
                raise ValueError('incorrect trajectory maximum')
    return rs


def score(records,radii):
    scored = base.score_intervals(records,radii)
    for k,eps in records.items():
        g = scored[k]['G3']
        fs = [f for e in eps for f in e['frames']]
        # Operational scoring starts at I0; pre-I0 probes also include sheetless frames.
        sheet = [f for f in fs if f['has_sheet']]
        g.update(uncut_all_frames=uncut(fs),uncut_sheetless_probes=uncut([f for f in fs if not f['has_sheet']]),
                 uncut_all_sheet_including_probes=uncut(sheet),
                 uncut_pre_reference_self_pair_probe=uncut([f for f in sheet if not f['loaded']]))
        scored[k]['uncovered_episodes'] = [dict(index=e['index'],guide_band_m=e['guide_band_m'],
            max_abs_error_mm=e['max_abs_error_m']*1000,missed_frames=[f['frame'] for f in e['frames'] if f['loaded']
                and f['interval_m'] is not None and not f['interval_m'][0]<=f['truth_m']<=f['interval_m'][1]])
            for e in eps if e['covered'] is False]
    return scored


def release_checks(domains,scored):
    if set(domains)!=set(base.DOMAINS) or set(scored)!=set(domains):
        raise ValueError('expected all four calibration domains')
    checks = {}
    for k,d in domains.items():
        u = scored[k]['G3']['uncut_loaded']
        ok = (d['status']=='calibrated' and d['alpha']==.05 and 1<=d['k']==(95*(d['n']+1)+99)//100<=d['n']<=40
              and d['radius_m'] is not None and math.isfinite(d['radius_m']) and d['radius_m']>=0)
        t = dict(calibrated=ok,loaded_uncut_zero_false_TARGET=u['frames']>0 and u['false_targets']==0)
        if k=='main_stream_rgbd':
            t['effective_ge_30'] = d['n']>=30
        checks[k] = t
    return checks


def calibrate(spec,lock,models,engine):
    if VAL.exists():
        raise FileExistsError('validation destination already exists')
    reserve(CAL,spec,lock,'D_cal')
    eps,ids = cohort('D_cal',io.read(OLD_CAL)['episode_frame_fingerprints'])
    rs = collect(eps,models,engine)
    domains = study.calibration_data(rs)
    radii = {k:d['radius_m'] for k,d in domains.items()}
    # Preserve the pre-interval maxima: score_intervals correctly marks noncalibratable
    # intervals as absent, which must not erase that domain's calibration residuals.
    summary = base.summarize(rs,6)
    scores = {k:sorted(e['max_abs_error_m'] for e in es if e['max_abs_error_m'] is not None) for k,es in rs.items()}
    for episodes in rs.values():
        for e in episodes:
            e['calibration_episode_score_m'] = e['max_abs_error_m']
    scored = score(rs,radii)
    checks = release_checks(domains,scored)
    ok = base.passed(checks)
    path = CAL/'calibration.json'
    io.write(path,dict(split='D_cal',executions=1,registration_sha256=data.sha(CAL/'registration.json'),
        weights=study.WEIGHTS,episode_frame_sha256=ids,domains=domains,sorted_episode_residuals_m=scores,
        summary=summary,scored=scored,records=rs,checks=checks,passed=ok,release_h1=False))
    io.write(CAL/'decision.json',dict(status='RELEASE_D_VAL_ONCE' if ok else 'BLOCKED_AT_D_CAL',
        calibration_sha256=data.sha(path),radii_m=radii,checks=checks,release_h1=False))
    print('D_cal',ok,domains,checks,flush=True)


def frozen_radii(spec):
    decision = io.read(CAL/'decision.json')
    if decision['status']!='RELEASE_D_VAL_ONCE':
        raise PermissionError('D_cal did not release D_val')
    cal = io.read(data.checked(CAL/'calibration.json',decision['calibration_sha256']))
    reg = io.read(data.checked(CAL/'registration.json',cal['registration_sha256']))
    checks = release_checks(cal['domains'],cal['scored'])
    radii = {k:d['radius_m'] for k,d in cal['domains'].items()}
    if (spec!=reg or cal['weights']!=study.WEIGHTS or cal['passed'] is not True or not base.passed(checks)
        or checks!=cal['checks'] or checks!=decision['checks'] or radii!=decision['radii_m']):
        raise PermissionError('calibration authorization or release seal mismatch')
    for k,d in cal['domains'].items():
        values = cal['sorted_episode_residuals_m'][k]
        episodes = cal['records'][k]
        negatives = uncut([f for e in episodes for f in e['frames'] if f['loaded']])
        if (len(episodes)!=40 or {e['index'] for e in episodes}!=set(range(40))
            or negatives!=cal['scored'][k]['G3']['uncut_loaded'] or len(values)!=d['n']
            or values!=sorted(e['calibration_episode_score_m'] for e in episodes if e['calibration_episode_score_m'] is not None)
            or values[d['k']-1]!=radii[k]):
            raise ValueError('frozen radius not the registered order statistic')
    return radii,decision['calibration_sha256']


def validate(spec,lock,models,engine):
    radii,cal_sha = frozen_radii(spec)
    old = io.read(OLD_VAL/'evaluation.json')
    tool = old['S1_C']
    if (set(tool)!={'all','loaded'} or any(set(domains)!=set(base.DOMAINS) or any(
        not all(d[q] is True for q in ('G1','G2')) for d in domains.values()) for domains in tool.values())
        or not all(old['gates'][q] is True for q in ('G1','G2'))):
        raise ValueError('unqualified archived S1-C result')
    reserve(VAL,dict(scope=RELEASE['validation'],weights=study.WEIGHTS,calibration_sha256=cal_sha,
        decision_sha256=data.sha(CAL/'decision.json'),authorization_sha256=data.sha(CAL/'registration.json'),
        radii_m=radii,tool_result_sha256=study.VAL_SHA,release_h1=False,
        g6_pins={p.relative_to(data.REPO).as_posix():h for p,h in base.prior.G6_PINS.items()}),lock,'D_val')
    eps,ids = cohort('D_val',old['episode_frame_sha256'])
    rs = collect(eps,models,engine)
    b = score(rs,radii)
    g6 = engine.counterfactual(models,radii)
    reference = {r['structural_m']:(r['unprinted_rgb_sha256'],r['decoded_z_sha256']) for r in old['G6']['cases']}
    actual = {r['truth_m']:(r['rgb_sha256'],r['z_sha256']) for r in g6['cases']}
    if (len(g6['cases'])!=3 or set(actual)!={.007,.008,.010} or actual!=reference or len(set(actual.values()))!=1
        or any(set(r['domains'])!={'main_stream_rgbd','main_stream_rgb_fk'} for r in g6['cases'])):
        raise ValueError('not the same three native ambiguity states')
    gates = dict(G1=old['gates']['G1'],G2=old['gates']['G2'],G3=all(x['G3']['passed'] is True for x in b.values()),
        G4=all(x['G4']['pass_ge_0p90'] is True for x in b.values()),G5=all(b[k]['G5']['stationary_hold'][
            'pass_median_lt_0p25mm'] is True for k in base.DOMAINS if k.endswith('rgbd')),G6=g6['passed'])
    io.write(VAL/'evaluation.json',dict(split='D_val',executions=1,registration_sha256=data.sha(VAL/'registration.json'),
        calibration_sha256=cal_sha,episode_frame_sha256=ids,frozen_radii_m=radii,S1_C_source_sha256=study.VAL_SHA,
        S1_C=tool,S1_B=b,G6=g6,gates=gates,all_gates_passed=all(v is True for v in gates.values()),
        records=rs,hard_stop='D_val',release_h1=False))
    print('D_val hard stop',gates,flush=True)


def seal(spec):
    regpath = CAL/'registration.json'
    calpath = CAL/'calibration.json'
    decpath = CAL/'decision.json'
    decision = io.read(decpath)
    cal = io.read(data.checked(calpath,decision['calibration_sha256']))
    if io.read(data.checked(regpath,cal['registration_sha256']))!=spec or cal['checks']!=release_checks(cal['domains'],cal['scored']):
        raise ValueError('unbound calibration')
    files = [io.HERE/n for n in NEW_SOURCES]+[regpath,calpath,decpath]
    completed = base.passed(cal['checks'])
    result = None
    if completed:
        radii,h = frozen_radii(spec)
        result = io.read(VAL/'evaluation.json')
        vr = io.read(data.checked(VAL/'registration.json',result['registration_sha256']))
        if (result['calibration_sha256']!=h or result['frozen_radii_m']!=radii or vr['radii_m']!=radii
            or result['S1_C_source_sha256']!=study.VAL_SHA or result['S1_C']!=io.read(OLD_VAL/'evaluation.json')['S1_C']):
            raise ValueError('unbound validation')
        files += [VAL/'registration.json',VAL/'evaluation.json']
    elif decision['status']!='BLOCKED_AT_D_CAL' or VAL.exists():
        raise ValueError('illegal validation after blocked calibration')
    safety = data.REPO/'validation/safety'
    regression = safety/'regressions_markerless_stage1_v1_3_1_dval_v2.json'
    reg = io.read(regression)
    if not reg['success'] or reg['errors'] or reg['failures'] or reg['skipped'] or reg['static_checks']['errors']:
        raise ValueError('versioned regression failed')
    for n in NEW_SOURCES:
        data.checked(io.HERE/n,reg['source_sha256'][(io.HERE/n).relative_to(data.REPO).as_posix()])
    files += [regression,safety/'fsm_unit_coverage_markerless_stage1_v1_3_1_dval_v2.json']
    dest = VAL if completed else CAL
    io.write(dest/'delivery_sha256.json',dict(hard_stop='D_val' if completed else 'D_cal',executions=dict(
        D_cal=1,D_val=int(completed)),historical_decisions_unchanged=True,regressions=reg['tests_run'],release_h1=False,
        gates=result and result['gates'],input_sha256=spec['input_sha256'],
        files_sha256={f.relative_to(data.REPO).as_posix():data.sha(f) for f in files}))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=('D_cal','D_val','seal'))
    split = parser.parse_args().split
    lock = SplitLock()
    sys.addaudithook(lock)
    if split=='seal':
        return seal(authorization())
    if (CAL if split=='D_cal' else VAL).exists():
        raise FileExistsError('split already reserved; no repeats')
    spec = authorization()
    torch.set_num_threads(2)
    nets,fit = base.models()
    if fit['weights']!=study.WEIGHTS or any(net.training or any(p.requires_grad for p in net.parameters()) for net in nets.values()):
        raise ValueError('only frozen, gradient-free models allowed')
    (calibrate if split=='D_cal' else validate)(spec,lock,nets,study.scorer())


if __name__=='__main__':
    main()
