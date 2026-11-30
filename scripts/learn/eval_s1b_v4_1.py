"""A reader-only, write-once replay/calibration/validation with the archived v4 optical scorer."""
import argparse
from collections import Counter
import importlib.util
import os
from pathlib import Path
import sys

import torch

import eval_s1b_v4 as base
import s1b_reader_v4_1 as reader
from cache_s1b_v4 import CAL_SHA, HOLD, ROOT, RUN, VAL_SHA, data, guard, io, verify

STUDY = ROOT/'s1b_reader_study_v4_1'
REG = STUDY/'registration.json'
PRE = RUN/'preflight_16ep_v4_1.json'
PDEC = STUDY/'preflight_decision.json'
CAL = ROOT/'s1b_calibration_v4_1'
VAL = ROOT/'stage1_eval_dval_v2'
WEIGHTS = dict(main='763796f499a71ed27612b6932475d8f189cc4abda5886a4782029eda69db687c',
               hd='712239ba2f029ffc6b6b45da65399e178f49283487a1161a81a867513666470e')
OLD = '2c234a2ebc1a2e994b847a130f31be7e80aa2426fbcb1089be691d7375b81b25'
DELIVERY = '1388fc62c470b3523f192f372060cf9f3aa37831423c1eb1743fe3bd5edb7b15'
MIN_CAL_GAIN = 2
RULE = dict(geometry='Stereo: require row 0 and >=3 finite paired reference stations. Longest finite endpoint at '
    'row 4, 6 or 8 for centre-to-centre pitch [0.65,1.35]*REST_M. Two-row spans [0.50,1.50]; longer bridges '
    '[0.65,1.35]. Also require unchanged optical segment support. Ignore nonfinite current stereo sites for '
    'localization. Expand same-bank depth sampling from 6 to 10 focal-scaled pixels only if <3 valid. '
    'Discard candidates past row 10.5, do not clip. No change to plane fit, cycle or foreground threshold.',
    preflight='Same 16 episodes, all 271 frames and all 168 uncut incl. 76 loaded. Zero aperture and finite '
    'length FPs in each domain; all effective counts >=15 OR all >=v3.1 and Main RGB-D >=15. Each '
    'median of effective episode maximum errors strictly below v3.1. Both stereo G5 cohorts observed and '
    'their median <0.25mm. No retries or threshold selection on the replay.',
    calibration='Exactly once on 40 D_cal trajectories; frozen reader, alpha=.05, exact ceil(.95*(n+1))<=n. '
    'For every domain n>=min(40,n_v3.1+2), Main RGB-D also >=30. Gain is a count, not a statistical test. '
    'Preserve uncut double-zero and stereo G5. Report all radii without optimizing them.',
    validation='One D_val S1-B evaluation and pinned offline G6 with frozen D_cal radii. Use archived '
    'hash-checked S1-C v4.2 results. This replay informed reader design and D_val has already been reviewed; '
    'neither is a new blind test. Stop on first failed stage; no H1 access or release.')
SOURCES = (*base.SOURCES,'eval_s1b_v4_1.py','s1b_reader_v4_1.py','test_s1b_reader_v4_1.py')


def readonly(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p = Path(os.fsdecode(args[0]))
        if any(s.lower() in ('d_val','d_cal','d_train') for s in p.parts) and args[2]&(
            os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND):
            raise PermissionError('raw split is read-only')


def pins():
    verify()
    archive = io.read(data.checked(RUN/'delivery_sha256.json',DELIVERY))
    for name,h in archive['new_files_sha256'].items():
        data.checked(data.REPO/name,h)
    old = io.read(data.checked(base.PRE,OLD))
    if old['weights']!=WEIGHTS or old['passed'] or io.read(base.SEAL)['status']!='BLOCKED_AT_D_TRAIN':
        raise ValueError('unexpected original v4 experiment')
    for v,h in WEIGHTS.items():
        data.checked(RUN/f's1b_tracker_v4_{v}.pt',h)
    return old


def scorer():
    # The frozen evaluator has no reader argument. Use a private module instance so
    # the historical module, its functions and all on-disk sources remain untouched.
    spec = importlib.util.spec_from_file_location('_s1b_v41_optical_scorer',io.HERE/'eval_s1b_v4.py')
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    instance.reader = reader
    return instance


def spec_record():
    return dict(rule=RULE,weights=WEIGHTS,old_preflight_sha256=OLD,old_delivery_sha256=DELIVERY,
                v31_cal_sha256=CAL_SHA,tool_validation_sha256=VAL_SHA,sources=io.sources(*SOURCES),
                held_out=sorted(HOLD),release_h1=False)


def chords_ok(s):
    return all(s[a]['error_mm']['n']>0 and s[a]['error_mm']['p50']<.25 for a in ('stationary_hold','closed_eligible'))


def pre_checks(new,old):
    if set(new)!=set(base.DOMAINS) or set(old)!=set(base.DOMAINS):
        raise ValueError('missing preflight domain')
    n = {k:s['episode_max_error_mm']['n'] for k,s in new.items()}
    all15 = min(n.values())>=15
    no_worse = n['main_stream_rgbd']>=15 and all(n[k]>=old[k]['episode_max_error_mm']['n'] for k in n)
    out = {}
    for k,s in new.items():
        err,prior = s['episode_max_error_mm'],old[k]['episode_max_error_mm']
        t = dict(replay=s['episodes']==16 and s['frames']==271 and s['uncut']['frames']==168 and
                 s['uncut_loaded']['frames']==76 and s['uncut_sheet']['frames']==152,
                 zero_uncut=s['uncut']['aperture_fp']==s['uncut']['finite_length_fp']==0,
                 coverage=all15 or no_worse,accuracy=err['n']>0 and prior['n']>0 and err['p50']<prior['p50'])
        if k.endswith('rgbd'):
            t['G5'] = chords_ok(s)
        out[k] = t
    return out


def paired(records,archive,eps):
    result = {}
    for k,rs in records.items():
        prior = {e['index']:e for e in archive['records']['v4'][k]}
        new = {e['index']:e for e in rs}
        manifests = {e['index']:e for e in eps}
        if set(new)!=HOLD or set(prior)!=HOLD or len(rs)!=16:
            raise ValueError('nonidentical trajectories')
        transitions = Counter()
        gains,losses = [],[]
        for i,b in new.items():
            a = prior[i]
            if (a['max_abs_error_m'] is None)!=(b['max_abs_error_m'] is None):
                (gains if a['max_abs_error_m'] is None else losses).append(i)
            for f,other,raw in zip(a['frames'],b['frames'],manifests[i]['frames'],strict=True):
                if (f['frame']!=raw['name'] or any(f[q]!=other[q] for q in ('frame','loaded','truth_m','has_sheet'))):
                    raise ValueError('frame/scorer mismatch')
                if f['loaded']:
                    transitions[(f['reason'] or 'estimated')+' -> '+(other['reason'] or 'estimated')] += 1
        result[k] = dict(gained_vs_v4=sorted(gains),lost_vs_v4=sorted(losses),loaded_transitions=transitions)
    return result


def register():
    pins()
    STUDY.mkdir(exist_ok=False)
    io.write(REG,spec_record())


def replay(nets,engine,old):
    if PRE.exists() or PDEC.exists():
        raise FileExistsError('preflight already recorded')
    # Only the fixed holdout manifests and authenticated frames are opened.
    eps = []
    audit = io.read(data.checked(data.ROOT/'audit_v2.json',data.AUDIT_SHA256))
    capture = io.read(data.checked(data.ROOT/'capture.json',audit['capture_sha256']))
    for e in base.prior.tool.base.heldout_episodes():
        tag = f"D_train/ep{e['index']:05d}.json"
        meta = io.read(data.checked(data.ROOT/tag,capture['outcomes'][tag]['manifest_sha256']))
        if e['index'] not in HOLD or meta['episode']['split']!='D_train' or meta['frames']!=e['frames']:
            raise ValueError('unbound held-out trajectory')
        eps.append(dict(e,guide_band_m=meta['episode']['guide_band_m']))
    if len(eps)!=16 or sum(len(e['frames']) for e in eps)!=271:
        raise ValueError('wrong replay population')
    records = engine.evaluate(eps,nets)['v4']
    s = base.summarize(records,6)
    checks = pre_checks(s,old['stats']['v31'])
    changes = paired(records,old,eps)
    ok = base.passed(checks)
    io.write(PRE,dict(registration_sha256=data.sha(REG),weights=WEIGHTS,summary=s,checks=checks,passed=ok,
        original_v31=old['stats']['v31'],original_v4=old['stats']['v4'],paired=changes,records=records))
    io.write(PDEC,dict(status='RELEASE_D_CAL_ONCE' if ok else 'BLOCKED_AT_D_TRAIN',preflight_sha256=data.sha(PRE),
                       registration_sha256=data.sha(REG),release_h1=False))
    print('preflight',ok,checks,flush=True)


def allow_cal(old):
    decision = io.read(PDEC)
    if decision['status']!='RELEASE_D_CAL_ONCE' or decision['registration_sha256']!=data.sha(REG):
        raise PermissionError('D_cal not released')
    pre = io.read(data.checked(PRE,decision['preflight_sha256']))
    summary = base.summarize(pre['records'],6)
    checks = pre_checks(summary,old['stats']['v31'])
    if (summary!=pre['summary'] or checks!=pre['checks'] or not pre['passed'] or not base.passed(checks)
            or pre['weights']!=WEIGHTS or pre['registration_sha256']!=data.sha(REG)):
        raise PermissionError('unqualified preflight')


def calibration_data(records):
    return {k:base.legacy.err.conformal([e['max_abs_error_m'] for e in eps if e['max_abs_error_m'] is not None])
            for k,eps in records.items()}


def cal_checks(domains,summary):
    old = io.read(data.checked(ROOT/'s1b_calibration_v3_1/calibration.json',CAL_SHA))['domains']
    out = {}
    for k in base.DOMAINS:
        d,s = domains[k],summary[k]
        minimum = max(min(40,old[k]['n']+MIN_CAL_GAIN),30 if k=='main_stream_rgbd' else 0)
        t = dict(population=s['episodes']==40 and s['frames']==670 and s['episode_max_error_mm']['n']==d['n'],
            calibrated=d['alpha']==.05 and d['status']=='calibrated' and d['radius_m'] is not None and
            1<=d['k']==(95*(d['n']+1)+99)//100<=d['n'],coverage=d['n']>=minimum,
            zero_uncut=s['uncut']['aperture_fp']==s['uncut']['finite_length_fp']==0)
        if k.endswith('rgbd'):
            t['G5'] = chords_ok(s)
        out[k] = t
    return out


def calibrate(nets,engine,old):
    allow_cal(old)
    CAL.mkdir(exist_ok=False)
    reg = CAL/'registration.json'
    io.write(reg,dict(scope='once; no gradient or parameter selection',study_sha256=data.sha(REG),
                      preflight_decision_sha256=data.sha(PDEC),weights=WEIGHTS))
    eps = base.open_40('D_cal')
    records = engine.evaluate(eps,nets)['v4']
    s = base.summarize(records,6)
    domains = calibration_data(records)
    checks = cal_checks(domains,s)
    ok = base.passed(checks)
    scored = base.score_intervals(records,{k:d['radius_m'] for k,d in domains.items()})
    fn = CAL/'calibration.json'
    io.write(fn,dict(registration_sha256=data.sha(reg),domains=domains,summary=s,checks=checks,passed=ok,records=records,
                     scored=scored,episode_sha256={e['index']:io.fingerprint(e['frames']) for e in eps}))
    io.write(CAL/'decision.json',dict(status='RELEASE_D_VAL_ONCE' if ok else 'BLOCKED_AT_D_CAL',
                                     calibration_sha256=data.sha(fn),release_h1=False))
    print('calibration',ok,checks,flush=True)


def validate(nets,engine,old):
    allow_cal(old)
    decision = io.read(CAL/'decision.json')
    if decision['status']!='RELEASE_D_VAL_ONCE':
        raise PermissionError('D_val not released')
    cal = io.read(data.checked(CAL/'calibration.json',decision['calibration_sha256']))
    reg = io.read(data.checked(CAL/'registration.json',cal['registration_sha256']))
    domains = calibration_data(cal['records'])
    summary = base.summarize(cal['records'],6)
    checks = cal_checks(domains,summary)
    if (domains!=cal['domains'] or summary!=cal['summary'] or not cal['passed'] or checks!=cal['checks'] or not base.passed(checks)
        or reg['study_sha256']!=data.sha(REG) or reg['weights']!=WEIGHTS or reg['preflight_decision_sha256']!=data.sha(PDEC)):
        raise PermissionError('unqualified calibration')
    prior = io.read(data.checked(ROOT/'stage1_eval_dval_v1/evaluation.json',VAL_SHA))
    if not all(prior['gates'][k] for k in ('G1','G2')):
        raise PermissionError('unqualified prior tool evaluation')
    radii = {k:d['radius_m'] for k,d in domains.items()}
    VAL.mkdir(exist_ok=False)
    path = VAL/'registration.json'
    io.write(path,dict(study_sha256=data.sha(REG),weights=WEIGHTS,calibration_sha256=decision['calibration_sha256'],
                       radii_m=radii,tool_validation_sha256=VAL_SHA,scope=RULE['validation'],release_h1=False))
    eps = base.open_40('D_val')
    if {str(e['index']):io.fingerprint(e['frames']) for e in eps}!=prior['episode_frame_sha256']:
        raise ValueError('different validation frames')
    records = engine.evaluate(eps,nets)['v4']
    b = base.score_intervals(records,radii)
    g6 = engine.counterfactual(nets,radii)
    gates = dict(G1=prior['gates']['G1'],G2=prior['gates']['G2'],G3=all(x['G3']['passed'] for x in b.values()),
                 G4=all(x['G4']['pass_ge_0p90'] is True for x in b.values()),G5=all(
                 x['G5']['stationary_hold']['pass_median_lt_0p25mm'] is True for x in b.values() if 'G5' in x),G6=g6['passed'])
    io.write(VAL/'evaluation.json',dict(registration_sha256=data.sha(path),S1_C_source_sha256=VAL_SHA,S1_C=prior['S1_C'],
        S1_B=b,G6=g6,gates=gates,records=records,hard_stop='D_val',release_h1=False))
    print('D_val hard stop',gates,flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['register','D_train','D_cal','D_val'])
    stage = parser.parse_args().stage
    guard('D_train' if stage=='register' else stage)
    sys.addaudithook(readonly)
    if stage=='register':
        return register()
    old = pins()
    if io.read(REG)!=spec_record():
        raise PermissionError('reader or study registration changed')
    torch.set_num_threads(2)
    nets,fit = base.models()
    if fit['weights']!=WEIGHTS or any(net.training for net in nets.values()):
        raise ValueError('frozen weights required')
    {'D_train':replay,'D_cal':calibrate,'D_val':validate}[stage](nets,scorer(),old)


if __name__=='__main__':
    main()
