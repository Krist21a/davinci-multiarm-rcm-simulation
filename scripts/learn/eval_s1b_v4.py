"""Frozen six-station reader. Each stage reserves its output before opening the authorized frames."""
import argparse
from collections import Counter

import numpy as np
import torch

import calibrate_conformal_stage1_v3_1 as legacy
import run_stage1_dval_v1 as prior
import s1b_reader_v4 as reader
from cache_s1b_v4 import CAL_SHA, FIT, HOLD, ROOT, RULES, RUN, STATIONS_V4, VAL_SHA, data, guard, io, verify
from slit_lip_track_net_v4 import TrackerV4
from stage1_dval_metrics_v1 import BANDS, ambiguity, distribution, slit_summary, trajectory, uncut
from train_slit_lip_tracker_v4 import EPOCHS, REG

PRE = RUN/'preflight_16ep.json'
SEAL = RUN/'preflight_decision.json'
CAL = ROOT/'s1b_calibration_v4'
VAL = ROOT/'stage1_eval_dval_v2'
DOMAINS = tuple(v+'_'+s for v in data.VIEWS for s in data.STREAMS)
SOURCES = ('eval_s1b_v4.py','s1b_reader_v4.py','s1b_planes_v4.py','slit_lip_track_net_v4.py',
           'stage1_dval_metrics_v1.py','s1b_reader_v3_1.py','s1b_reader_v3.py','stage1_errata_v1_2.py',
           'markerless_stage1_data.py','stage1_amendment_io.py','render_twin_unprinted.py','run_stage1_dval_v1.py',
           'calibrate_conformal_stage1_v3_1.py','calibrate_conformal_stage1.py','markerless_stage1_supervision.py')


def models():
    fit = io.read(RUN/'fit.json')
    reg = io.read(data.checked(REG,fit['registration_sha256']))
    data.checked(RUN/'cache_registration.json',reg['criteria_sha256'])
    data.checked(RUN/'cache.json',reg['cache_sha256'])
    if (reg['epochs']!=fit['epochs'] or fit['epochs']!=EPOCHS or fit['held_out_gradient_exposures']!=0
        or set(reg['fit'])!=FIT or set(reg['held_out'])!=HOLD or reg['criteria']!=RULES):
        raise ValueError('invalid training registration')
    for k,h in reg['sources'].items():
        data.checked(io.HERE/k,h)
    nets = {}
    for v in data.VIEWS:
        path = data.checked(RUN/f's1b_tracker_v4_{v}.pt',fit['weights'][v])
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['registration_sha256']!=data.sha(REG) or state['epoch']!=EPOCHS or state['view']!=v:
            raise ValueError('wrong model identity')
        nets[v] = TrackerV4(v).cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
        nets[v].load_state_dict(state['model'])
    return nets,fit


def old_model():
    cal = io.read(data.checked(ROOT/'s1b_calibration_v3_1/calibration.json',CAL_SHA))
    reg = io.read(data.checked(ROOT/'s1b_calibration_v3_1/registration.json',cal['registration_sha256']))
    legacy.err.check(reg)
    fit = io.read(data.checked(ROOT/'s1b_dev_v3/fit.json',reg['fit_sha256']))
    io.verify_sources(io.read(data.checked(ROOT/'s1b_dev_v3/registration.json',fit['registration_sha256'])))
    state = torch.load(data.checked(fit['epochs'][-1]['checkpoint'],legacy.err.WEIGHTS_V3),map_location='cpu',weights_only=True)
    if state['epoch']!=6 or state['registration_sha256']!=fit['registration_sha256']:
        raise ValueError('unbound v3.1')
    net = legacy.TrackerV3().cuda().eval().requires_grad_(False)
    net.load_state_dict(state['model'])
    return net


def predict(model,reference,rgb,z,k):
    x = torch.from_numpy(data.image_channels(rgb,z))[None].cuda().contiguous(memory_format=torch.channels_last)
    ref = x if reference is None else reference[0]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred = model.predict_full(ref,x,torch.from_numpy(k)[None].cuda())
    if reference is None:
        reference = ref,reader.seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),z,k)
    return reference,reader.measure(*reference[1],pred,z,k)


def evaluate(eps,nets,compare=False):
    old = old_model() if compare else None
    versions = {'v4':STATIONS_V4}
    if compare:
        versions['v31'] = prior.ROWS
    records = {u:{k:[] for k in DOMAINS} for u in versions}
    for e in eps:
        refs = {}
        fs = {u:{k:[] for k in DOMAINS} for u in versions}
        ref_chords = prev_pose = None
        for i,r in enumerate(e['frames']):
            loaded,start = i>=e['reference'],i==e['reference']
            with np.load(data.checked(e['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                obs = {}
                for v in data.VIEWS:
                    rgb,z,k = io.decoded(a,r,v)
                    for s in data.STREAMS:
                        key = v+'_'+s
                        d = z if s=='stream_rgbd' else None
                        for u in versions:
                            ref = refs[u,key] if loaded and not start else None
                            if u=='v4':
                                ref,res = predict(nets[v],ref,rgb,d,k)
                            else:
                                ref,res = prior.slit_read(old,ref,rgb,d,k,None)
                            if start:
                                refs[u,key] = ref
                            obs[u,key] = res
                truth = float(a['label_cut_length'])
                if loaded:
                    nodes = a['label_nodes'].reshape(-1,3)[legacy.ANCHORS].reshape(14,2,3)
                    chords = np.linalg.norm(nodes[:,0]-nodes[:,1],axis=1)
                    if start:
                        if truth!=0:
                            raise ValueError('non-intact reference')
                        ref_chords = chords
                    closed = abs(float(a['label_jaw_rad']))<=1e-7
                    pose = a['label_tcp_M']
                    eligible = not start and closed and e['guide_band_m'] is not None and e['guide_band_m']<=.0005
                    hold = eligible and prev_pose is not None and prev_pose[0] and np.allclose(prev_pose[1],pose,atol=1e-7,rtol=0)
                    prev_pose = closed,pose
                for (u,key),res in obs.items():
                    if loaded and key.endswith('rgbd'):
                        res.update(closed_eligible=eligible,stationary_hold=bool(hold),
                            chord_errors_m={j:float(abs(val-(ref_chords[int(j)]-chords[int(j)])))
                                for j,val in res['chord_deficit_m'].items()} if eligible else {})
                    fs[u][key].append(dict(res,interval_m=None,frame=r['name'],loaded=loaded,has_sheet=r['has_sheet'],truth_m=truth))
        for u in versions:
            for key,frames in fs[u].items():
                errors = [abs(f['s_m']-f['truth_m']) for f in frames if f['loaded'] and f['s_m'] is not None]
                records[u][key].append(dict(index=e['index'],guide_band_m=e['guide_band_m'],
                    max_abs_error_m=max(errors,default=None),frames=frames))
        print('S1-B scored',e['index'],flush=True)
    return records


def summarize(records,nstations):
    out = {}
    for k,episodes in records.items():
        frames = [r for e in episodes for r in e['frames']]
        def err(group):
            return distribution([1000*e['max_abs_error_m'] for e in group if e['max_abs_error_m'] is not None])
        s = dict(episodes=len(episodes),frames=len(frames),uncut=uncut(frames),
            uncut_loaded=uncut([r for r in frames if r['loaded']]),uncut_pre_reference=uncut([r for r in frames if not r['loaded']]),
            uncut_sheet=uncut([r for r in frames if r['has_sheet']]),episode_max_error_mm=err(episodes),
            strata={str(b):err([e for e in episodes if e['guide_band_m']==b]) for b in BANDS},
            loaded_reasons=Counter(r['reason'] or 'estimated' for r in frames if r['loaded']))
        if k.endswith('rgbd'):
            for subset in ('stationary_hold','closed_eligible'):
                group = [r for r in frames if r.get(subset)]
                vals = [1000*x for r in group for x in r['chord_errors_m'].values()]
                s[subset] = dict(eligible_frames=len(group),observed_frames=sum(bool(f['chord_errors_m']) for f in group),
                    possible_stations=len(group)*nstations,observed_stations=len(vals),error_mm=distribution(vals))
        out[k] = s
    return out


def qualify(new,old):
    if set(new)!=set(DOMAINS) or set(old)!=set(DOMAINS):
        raise ValueError('incomplete domains')
    checks = {}
    for k in DOMAINS:
        s = new[k]
        a,b = s['episode_max_error_mm'],old[k]['episode_max_error_mm']
        t = dict(replay=s['episodes']==16 and s['frames']==271 and s['uncut_sheet']['frames']==152
                      and s['uncut']['frames']==old[k]['uncut']['frames'],
                 no_false_aperture=s['uncut']['aperture_fp']==0,no_false_length=s['uncut']['finite_length_fp']==0,
                 coverage=a['n']>=b['n'],accuracy=a['n']>0 and b['n']>0 and a['p50']<=b['p50'])
        if k=='main_stream_rgbd':
            t.update(main_coverage=a['n']>=max(12,min(16,b['n']+2)),main_accuracy=a['n']>0 and b['n']>0 and a['p50']<=.9*b['p50'])
        if k.endswith('rgbd'):
            metric = s['stationary_hold']['error_mm']
            t['chord_hold'] = metric['n']>0 and metric['p50']<.25
        checks[k] = t
    return checks


def passed(checks):
    return set(checks)==set(DOMAINS) and all(all(x.values()) for x in checks.values())


def preflight(nets,fit):
    reg = RUN/'evaluation_registration.json'
    io.write(reg,dict(weights=fit['weights'],fit_sha256=data.sha(RUN/'fit.json'),criteria=RULES,
        sources=io.sources(*SOURCES),baseline_weights=legacy.err.WEIGHTS_V3,epochs=EPOCHS,held_out=sorted(HOLD)))
    replay = prior.tool.base.heldout_episodes()
    eps = [e for e in data.split_manifest('D_train') if e['index'] in HOLD]
    if {e['index']:io.fingerprint(e['frames']) for e in eps}!={e['index']:io.fingerprint(e['frames']) for e in replay}:
        raise ValueError('not the registered 16 trajectories')
    records = evaluate(eps,nets,True)
    stats = {u:summarize(rs,6 if u=='v4' else 5) for u,rs in records.items()}
    checks = qualify(stats['v4'],stats['v31'])
    io.write(PRE,dict(registration_sha256=data.sha(reg),weights=fit['weights'],stats=stats,checks=checks,
        passed=passed(checks),records=records,comparison_scope='Same exposures, out of sample for v4 only. '
        'No conformal interval is computed on the holdout.'))
    io.write(SEAL,dict(status='RELEASE_D_CAL_ONCE' if passed(checks) else 'BLOCKED_AT_D_TRAIN',
                       preflight_sha256=data.sha(PRE),release_h1=False))
    print('preflight checks',checks,flush=True)


def authorized_cal(fit):
    seal = io.read(SEAL)
    if seal['status']!='RELEASE_D_CAL_ONCE':
        raise PermissionError('D_cal locked by preflight')
    pre = io.read(data.checked(PRE,seal['preflight_sha256']))
    reg = io.read(data.checked(RUN/'evaluation_registration.json',pre['registration_sha256']))
    checks = qualify(pre['stats']['v4'],pre['stats']['v31'])
    if (reg['sources']!=io.sources(*SOURCES) or reg['criteria']!=RULES or reg['fit_sha256']!=data.sha(RUN/'fit.json')
        or reg['weights']!=fit['weights'] or pre['weights']!=fit['weights'] or not pre['passed'] or
        not passed(checks) or checks!=pre['checks']):
        raise PermissionError('release evidence mismatch')


def open_40(split):
    eps = data.split_manifest(split)
    if len(eps)!=40 or {e['index'] for e in eps}!=set(range(40)) or any(e['split']!=split for e in eps) or any(
            sum(e['guide_band_m']==b for e in eps)!=10 for b in BANDS):
        raise ValueError('40 balanced trajectories required')
    return eps


def score_intervals(records,radii):
    out = {}
    for k,episodes in records.items():
        for e in episodes:
            for f in e['frames']:
                f['interval_m'] = legacy.interval_m(f['s_m'],radii[k])
            e.update(trajectory(e['frames']))
        s = slit_summary(episodes,k.endswith('rgbd'))
        for g in s.get('G5',{}).values():
            g['possible_stations'] = 6*g['eligible_frames']
        out[k] = s
    return out


def calibration_checks(domains,summary,old):
    checks = {}
    for k in DOMAINS:
        d,s,b = domains[k],summary[k],old[k]
        t = dict(valid=d['status']=='calibrated' and 1<=d['k']<=d['n'],
            coverage=d['n']>=max(b['n'],30 if k=='main_stream_rgbd' else 0),
            tighter=d['radius_m'] is not None and d['radius_m']<b['radius_m'],
            uncut=s['uncut']['aperture_fp']==s['uncut']['finite_length_fp']==0)
        if k.endswith('rgbd'):
            metric = s['stationary_hold']['error_mm']
            t['chord_hold'] = metric['n']>0 and metric['p50']<.25
        checks[k] = t
    return checks


def calibrate(nets,fit):
    authorized_cal(fit)
    CAL.mkdir(exist_ok=False)
    reg = CAL/'registration.json'
    io.write(reg,dict(preflight_sha256=data.sha(PRE),decision_sha256=data.sha(SEAL),weights=fit['weights'],
                     sources=io.sources(*SOURCES),scope='One frozen split calibration; no refit.',criteria=RULES))
    rec = evaluate(open_40('D_cal'),nets)['v4']
    domains = {k:legacy.err.conformal([e['max_abs_error_m'] for e in eps if e['max_abs_error_m'] is not None]) for k,eps in rec.items()}
    stats = summarize(rec,6)
    scored = score_intervals(rec,{k:d['radius_m'] for k,d in domains.items()})
    old = io.read(data.checked(ROOT/'s1b_calibration_v3_1/calibration.json',CAL_SHA))['domains']
    checks = calibration_checks(domains,stats,old)
    path = CAL/'calibration.json'
    io.write(path,dict(registration_sha256=data.sha(reg),domains=domains,stats=stats,scored=scored,
                       checks=checks,passed=passed(checks),records=rec))
    io.write(CAL/'decision.json',dict(status='RELEASE_D_VAL_ONCE' if passed(checks) else 'BLOCKED_AT_D_CAL',
                                     calibration_sha256=data.sha(path),release_h1=False))


def counterfactual(nets,radii):
    for p,h in prior.G6_PINS.items():
        data.checked(p,h)
    audit,_,meta,_ = [io.read(p) for p in list(prior.G6_PINS)[:4]]
    refpath,actual = list(prior.G6_PINS)[4:]
    intr = np.array([meta[p] for p in ('W','H','f','far')])
    crop,k = data.native_crop(intr)
    def rendered(f,edges):
        xyz = (f['nodes'].reshape(-1,3)-f['cam_t'])@f['cam_R']
        rgb = prior.render_unprinted_twin(f['rgb'],f['depth'],intr,xyz,edges,0)
        _,z,_ = data.make_stream_rgbd(rgb,f['depth'],intr,0.,0)
        if np.array_equal(rgb,f['rgb']):
            raise ValueError('no optical replacement')
        return rgb,z
    refs,cases = {},[]
    with np.load(refpath,allow_pickle=False) as f:
        rgb,z = rendered(f,f['tissue_alive'])
        if f['cut_length']!=0.:
            raise ValueError('not an intact reference')
        for s in data.STREAMS:
            refs[s],_ = predict(nets['main'],None,rgb[crop],z[crop] if s=='stream_rgbd' else None,k)
    with np.load(actual,allow_pickle=False) as f:
        for ex in [None,*audit['examples']]:
            edges = f['tissue_alive'].copy()
            if ex:
                a,b = ex['restored_constraint']
                ix = (edges[:,:2].min(1)==a)&(edges[:,:2].max(1)==b)&(edges[:,2]==0)
                if ix.sum()!=1:
                    raise ValueError('wrong hidden edge')
                edges[ix,2] = 1
            expected = audit['measured_length_m'] if ex is None else ex['alternative_length_m']
            if prior.length(edges)!=expected or prior.digest(prior.surface(edges))!=audit['material_row_and_face_sha256']:
                raise ValueError('wrong structural state or visible faces')
            rgb,z = rendered(f,edges)
            d = {}
            for s in data.STREAMS:
                key = 'main_'+s
                _,res = predict(nets['main'],refs[s],rgb[crop],z[crop] if s=='stream_rgbd' else None,k)
                interval = legacy.interval_m(res['s_m'],radii[key])
                d[key] = dict(res,interval_m=interval,output=ambiguity(interval))
            cases.append(dict(truth_m=expected,rgb_sha256=prior.digest(rgb),z_sha256=prior.digest(z),domains=d))
    if len({(r['rgb_sha256'],r['z_sha256']) for r in cases})!=1:
        raise ValueError('nonidentical counterfactual sensor inputs')
    return dict(views=['main'],hd='No archived native HD view',cases=cases,passed=all(
        d['output'] in ('ABSTAIN','interval_spanning_7mm_and_10mm') for r in cases for d in r['domains'].values()))


def validate(nets,fit):
    authorized_cal(fit)
    seal = io.read(CAL/'decision.json')
    if seal['status']!='RELEASE_D_VAL_ONCE':
        raise PermissionError('D_val locked by calibration')
    cal = io.read(data.checked(CAL/'calibration.json',seal['calibration_sha256']))
    reg = io.read(data.checked(CAL/'registration.json',cal['registration_sha256']))
    old = io.read(data.checked(ROOT/'s1b_calibration_v3_1/calibration.json',CAL_SHA))['domains']
    checks = calibration_checks(cal['domains'],cal['stats'],old)
    if (not passed(checks) or cal['checks']!=checks or reg['weights']!=fit['weights'] or reg['sources']!=io.sources(*SOURCES)
        or reg['decision_sha256']!=data.sha(SEAL) or reg['criteria']!=RULES):
        raise PermissionError('unqualified calibration')
    baseline = io.read(data.checked(ROOT/'stage1_eval_dval_v1/evaluation.json',VAL_SHA))
    if not all(baseline['gates'][k] for k in ('G1','G2')):
        raise ValueError('unqualified frozen tool results')
    radii = {k:d['radius_m'] for k,d in cal['domains'].items()}
    VAL.mkdir(exist_ok=False)
    path = VAL/'registration.json'
    io.write(path,dict(calibration_sha256=data.sha(CAL/'calibration.json'),weights=fit['weights'],
                       solver_evaluation_sha256=VAL_SHA,scope=RULES['validation'],release_h1=False))
    eps = open_40('D_val')
    if {str(e['index']):io.fingerprint(e['frames']) for e in eps}!=baseline['episode_frame_sha256']:
        raise ValueError('different S1-C validation exposures')
    records = evaluate(eps,nets)['v4']
    b = score_intervals(records,radii)
    g6 = counterfactual(nets,radii)
    gates = dict(G1=True,G2=True,G3=all(s['G3']['passed'] for s in b.values()),
                 G4=all(s['G4']['pass_ge_0p90'] is True for s in b.values()),
                 G5=all(s['G5']['stationary_hold']['pass_median_lt_0p25mm'] is True for s in b.values() if 'G5' in s),
                 G6=g6['passed'])
    io.write(VAL/'evaluation.json',dict(registration_sha256=data.sha(path),gates=gates,S1_C_source_sha256=VAL_SHA,
        S1_C=baseline['S1_C'],S1_B=b,G6=g6,records=records,hard_stop='D_val',release_h1=False))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=['D_train','D_cal','D_val'])
    split = parser.parse_args().split
    guard(split)
    verify()
    torch.set_num_threads(2)
    nets,fit = models()
    {'D_train':preflight,'D_cal':calibrate,'D_val':validate}[split](nets,fit)


if __name__=='__main__':
    main()
