"""Single authorized validation of the two frozen readers. Never calls a fit or calibration procedure."""
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch

import calibrate_conformal_stage1_v3_1 as slit
import eval_s1c_v4_2 as tool
from eval_s1c_v4_2 import base, data, io
from render_twin_unprinted import render_unprinted_twin
from stage1_dval_metrics_v1 import BANDS, ambiguity, slit_summary, trajectory

sys.path.insert(0,str(data.REPO/'scripts/analysis'))
from check_sheet_observability import length, surface

DEST = io.ROOT/'stage1_eval_dval_v1'
BCAL = io.ROOT/'s1b_calibration_v3_1'
BTRAIN = io.ROOT/'s1b_dev_v3'
CAL_SHA = '899c5ba3ad8abca36ae2a403169ffd63ee65a5e1428af52634947cf578ff7097'
C_SHA = 'fcf4f38806de60cc6555f089119db491de6c3a8f15f7cc0b2cd4b8b4c87df0ce'
PROTOCOL = dict(v1=io.PARENT,v1_1=io.SIGNED,v1_2=slit.err.SIGNED,
                v1_3='993b56aaa1f2d8f6a03490cef737e5fec543d2ddff7bd5e7e68a4789945cd6df',v1_3_1=tool.SIGNED)
ROWS = (0,3,6,9,10)
G6_DIR = data.REPO/'validation/perception/frames/m5b_v1_9_1_marked_truth'
G6_PINS = {
    io.ROOT.parent/'m5b_v19_frozen_label_ambiguity.json':'5859098ee96b22c00fa3d3600c4467d5981e4df3ec6f1cdcdacb16ac40f3c798',
    io.ROOT.parent/'m5b_v1_9_1_marked_truth.json':'5c61f19cab5160d4c2fa02c17ac7dcdf32c14a8eaa2ed01ba642c13b80ba13f8',
    G6_DIR/'meta.json':'f5087158bfb5ad02ae4bbb348ee7fc8a52015122c20ed6c4d0fa04da87c432ec',
    G6_DIR/'capture.json':'f982942fb68bd0cafa5585ba2eaf7dcbf783871351e411af429ae1c5673c8eaa',
    G6_DIR/'tick_007.npz':'5d799987968b7317566d46b0abfc52fc72bcb5c21b5df5e1851ba6afa91f831b',
    G6_DIR/'tick_016.npz':'7f4b5c27f92dfac906e1dff7b0362865b6b73a6c54a7d9d056a2edd59bd96e15'}


def lock_other_splits(event,args):
    if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes)):
        return
    path = Path(args[0].decode() if isinstance(args[0],bytes) else args[0])
    if any('h1_holdout' in p.lower() or p.lower() in ('d_train','d_cal') for p in path.parts):
        raise PermissionError('only D_val exposures and the named historical counterfactual are authorized')
    if event=='open' and any(p.lower()=='d_val' for p in path.parts):
        if args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND):
            raise PermissionError('validation samples and manifests are read-only')


def frozen():
    pins = {data.PROTOCOL_PATH.with_name(f'markerless_stage1_{v}.json'):h for v,h in PROTOCOL.items()}
    pins.update({BCAL/'calibration.json':CAL_SHA,tool.DEST/'evaluation.json':C_SHA,
        BCAL/'delivery_sha256.json':'4c28917ef6d4a3c7f5a47cf3553d3ab1158598d46a4d621b028c4c2433838347',
        tool.DEST/'delivery_sha256.json':'d088b7d3d8909763d938fc441a685695a5b1de7c218bc69632f5e1da1a95dbf9',
        io.HERE/'markerless_tool_pose_v4_2.py':'355ffdcbf8398d56c882763f0c1556005a9d3c577e3ebb31205b36e2c54667cd',
        io.HERE/'s1b_reader_v3_1.py':'029d80fc79eb712baab3c9886f38d8dde21896dd5f7922d909ddfb9f48d75fe0',
        base.SIGMA:tool.SIGMA_SHA,**{tool.RUN/f'detector_v4_{v}.pt':h for v,h in tool.WEIGHTS.items()}})
    for path,h in pins.items():
        data.checked(path,h)
    for path,field in ((BCAL,'files'),(tool.DEST,'new_files_sha256')):
        for name,h in io.read(path/'delivery_sha256.json')[field].items():
            data.checked(data.REPO/name,h)
    protocol = data.load_registered_protocol()
    cal = io.read(BCAL/'calibration.json')
    reg = io.read(data.checked(BCAL/'registration.json',cal['registration_sha256']))
    slit.err.check(reg)
    fit = io.read(data.checked(BTRAIN/'fit.json',reg['fit_sha256']))
    train = io.read(data.checked(BTRAIN/'registration.json',fit['registration_sha256']))
    io.verify_sources(train)
    last = fit['epochs'][-1]
    if (not fit['complete'] or tuple(train['station_ids'])!=ROWS or tuple(reg['rows'])!=ROWS or
        last['sha256']!=reg['checkpoint_sha256'] or last['sha256']!=slit.err.WEIGHTS_V3):
        raise ValueError('S1-B fit binding mismatch')
    checkpoint = data.checked(last['checkpoint'],slit.err.WEIGHTS_V3)
    pins[checkpoint] = slit.err.WEIGHTS_V3
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['epoch']!=6 or state['registration_sha256']!=fit['registration_sha256']:
        raise ValueError('unbound S1-B state')
    model = slit.TrackerV3().cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model'])
    if set(cal['domains'])!=set(base.DOMAINS) or any(v['status']!='calibrated' or not np.isfinite(v['radius_m'])
            or v['radius_m']<=0 for v in cal['domains'].values()):
        raise ValueError('invalid frozen interval')
    radii = {k:v['radius_m'] for k,v in cal['domains'].items()}
    tool.verify()
    sigmas,_ = tool.pins()
    nets,fit_c,_,support = base.models()
    if fit_c['weights']!=tool.WEIGHTS or any(n.training for n in [model,*nets.values()]):
        raise ValueError('unfrozen model')
    reader = tool.v42.Reader(io.cutter(tool.CACHE.parent),support['features'])
    return model,radii,nets,reader,sigmas,pins,protocol


def slit_read(model,reference,rgb,z,k,radius):
    x = torch.from_numpy(data.image_channels(rgb,z))[None].cuda()
    K = torch.from_numpy(k)[None].cuda()
    ref = x if reference is None else reference[0]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred = model(ref,x,K)
    if reference is None:
        chart = slit.reader.seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),z,k,ROWS,False)
        reference = ref,chart
    out = slit.reader.measure(*reference[1],pred,z,k,ROWS,False)
    out['interval_m'] = slit.interval_m(out['s_m'],radius)
    return reference,out


def joint(episodes,model,radii,nets,reader,sigmas):
    tools,slits = ({k:[] for k in base.DOMAINS} for _ in range(2))
    for ep in episodes:
        b = {k:[] for k in base.DOMAINS}
        refs = {}
        previous = ref_chord = None
        for i,rec in enumerate(ep['frames']):
            start,loaded = i==ep['reference'],i>=ep['reference']
            if start and not rec['has_sheet']:
                raise ValueError('loaded reference has no sheet')
            with np.load(data.checked(ep['folder']/rec['name'],rec['sha256']),allow_pickle=False) as a:
                opt = {k:a[k] for p in ('','hd_') for k in (p+'intrinsics',p+'rgb',p+'depth',p+'cam_R',p+'cam_t')}
                fk = {k:a[k] for k in ('sensor_fk_tcp_M','sensor_fk_jaw_rad')}
                predictions,measurements = {},{}
                for v,p in zip(data.VIEWS,('','hd_')):
                    if rec['has_sheet']:
                        rgb,z,k = io.decoded(opt,rec,v)
                    for s in data.STREAMS:
                        key = v+'_'+s
                        stereo = s=='stream_rgbd'
                        allowed = (p+'intrinsics',p+'rgb')+((p+'depth',) if stereo else (p+'cam_R',p+'cam_t'))
                        sensor = {name:opt[name] for name in allowed}
                        if not stereo:
                            sensor.update(fk)
                        predictions[key] = base.solve(nets[v],reader,sensor,rec,p,s,sigmas[key]['sigma_coord_px'])
                        if rec['has_sheet']:
                            reference = refs[key] if loaded and not start else None
                            ref,measurements[key] = slit_read(model,reference,rgb,z if stereo else None,k,radii[key])
                            if start:
                                refs[key] = ref
                for v,p in zip(data.VIEWS,('','hd_')):
                    tcp,vis = base.scorer_visibility(a,p)
                    for s in data.STREAMS:
                        key = v+'_'+s
                        tools[key].append(base.scored(predictions[key],tcp,vis,ep,i,rec))
                if not measurements:
                    continue
                truth = float(a['label_cut_length'])
                if loaded:
                    nodes = a['label_nodes'].reshape(-1,3)[slit.ANCHORS].reshape(14,2,3)[list(ROWS)]
                    chords = np.linalg.norm(nodes[:,0]-nodes[:,1],axis=1)
                    if start:
                        if truth!=0.:
                            raise ValueError('non-intact reference')
                        ref_chord = chords
                    closed = abs(float(a['label_jaw_rad']))<=1e-7
                    pose = a['label_tcp_M']
                    eligible = not start and closed and ep['guide_band_m'] is not None and ep['guide_band_m']<=.0005
                    hold = eligible and previous is not None and previous[0] and np.allclose(previous[1],pose,atol=1e-7,rtol=0)
                    previous = closed,pose
                for key,res in measurements.items():
                    if loaded and key.endswith('rgbd'):
                        res.update(closed_eligible=eligible,stationary_hold=bool(hold),chord_errors_m={
                            j:float(abs(d-(ref_chord[ROWS.index(int(j))]-chords[ROWS.index(int(j))])))
                            for j,d in res['chord_deficit_m'].items()} if eligible else {})
                    b[key].append(dict(res,frame=rec['name'],loaded=loaded,truth_m=truth))
        for key,fs in b.items():
            slits[key].append(dict(index=ep['index'],guide_band_m=ep['guide_band_m'],**trajectory(fs),frames=fs))
        print('joint D_val',ep['index'],flush=True)
    return tools,slits


def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def g6(model,radii):
    missing = [str(p) for p in G6_PINS if not p.is_file()]
    if missing:
        return dict(status='NOT_EVALUATED',passed=None,missing_files=missing)
    for p,h in G6_PINS.items():
        data.checked(p,h)
    audit,run,meta,cap = [io.read(p) for p in list(G6_PINS)[:4]]
    refpath,framepath = list(G6_PINS)[4:]
    if (audit['frame_sha256']!=G6_PINS[framepath] or audit['reference_sha256']!=G6_PINS[list(G6_PINS)[1]]
        or cap['run_id']!=run['run_id'] or not any(x['world_tick']==7 and (x['frm'],x['to'])==('EXPOSE','ALIGN')
                                                  for x in run['log'])):
        raise ValueError('unbound ambiguity fixture/reference')
    intr = np.array([meta['W'],meta['H'],meta['f'],meta['far']])
    crop,k = data.native_crop(intr)
    def load(path):
        with np.load(path,allow_pickle=False) as f:
            return {key:f[key] for key in ('rgb','depth','nodes','cam_R','cam_t','tissue_alive','cut_length')}
    def render(f,edges):
        xyz = (f['nodes'].reshape(-1,3)-f['cam_t'])@f['cam_R']
        rgb = render_unprinted_twin(f['rgb'],f['depth'],intr,xyz,edges,0)
        _,z,_ = data.make_stream_rgbd(rgb,f['depth'],intr,0.,0)
        if np.array_equal(rgb,f['rgb']):
            raise ValueError('sheet appearance was not rendered')
        return rgb,z
    ref,frame = load(refpath),load(framepath)
    edges = frame['tissue_alive']
    faces = surface(edges)
    if (ref['cut_length']!=0 or frame['cut_length']!=audit['measured_length_m'] or digest(frame['nodes'])!=audit['node_sha256']
        or digest(faces)!=audit['material_row_and_face_sha256']):
        raise ValueError('wrong frozen geometry')
    ref_rgb,ref_z = render(ref,ref['tissue_alive'])
    refs = {}
    for s in data.STREAMS:
        refs[s],_ = slit_read(model,None,ref_rgb[crop],ref_z[crop] if s=='stream_rgbd' else None,k,radii['main_'+s])
    rgb0,z0 = render(frame,edges)
    cases = []
    for example in [None,*audit['examples']]:
        other = edges.copy()
        if example is not None:
            a,b = example['restored_constraint']
            ids = np.flatnonzero((other[:,:2].min(1)==a)&(other[:,:2].max(1)==b)&(other[:,2]==0))
            if len(ids)!=1:
                raise ValueError('wrong hidden edge')
            other[ids[0],2] = 1
        expected = audit['measured_length_m'] if example is None else example['alternative_length_m']
        if length(other)!=expected or not np.array_equal(surface(other),faces):
            raise ValueError('counterfactual does not preserve visible faces and change structural label as registered')
        rgb,z = (rgb0,z0) if example is None else render(frame,other)
        if not np.array_equal(rgb,rgb0) or not np.array_equal(z,z0):
            raise ValueError('counterfactual optical input changed')
        domains = {}
        for s in data.STREAMS:
            key = 'main_'+s
            _,out = slit_read(model,refs[s],rgb[crop],z[crop] if s=='stream_rgbd' else None,k,radii[key])
            domains[key] = dict(out,output=ambiguity(out['interval_m']))
        cases.append(dict(structural_m=expected,restored_constraint=example and example['restored_constraint'],
                          unprinted_rgb_sha256=digest(rgb),decoded_z_sha256=digest(z),domains=domains))
    passed = all(d['output'] in ('ABSTAIN','interval_spanning_7mm_and_10mm') for c in cases for d in c['domains'].values())
    return dict(passed=passed,status='PASS' if passed else 'FAIL',cases=cases,reference_rgb_sha256=digest(ref_rgb),
                applicable_views=['main'],hd='not applicable: no native HD capture',identical_optics_verified=True)


def main():
    sys.addaudithook(lock_other_splits)
    if DEST.exists():
        raise FileExistsError('validation already reserved')
    torch.set_num_threads(2)
    model,radii,nets,reader,sigmas,pins,protocol = frozen()
    DEST.mkdir(exist_ok=False)
    reg = DEST/'registration.json'
    io.write(reg,dict(authorization='Explicit user authorization: one frozen joint D_val validation only. '
        'No changes to calibrated radii, detector weights, sigma, gates or past decisions. Hard stop before H1.',
        split='D_val',executions=1,episodes=40,release_h1=False,
        pins={str(p):h for p,h in pins.items()},radii_m=radii,sigma_uv_px={k:d['sigma_coord_px'] for k,d in sigmas.items()},
        sources=io.sources('run_stage1_dval_v1.py','stage1_dval_metrics_v1.py','../analysis/check_sheet_observability.py',
                           '../tests/test_stage1_dval_metrics_v1.py','markerless_stage1_supervision.py'),
        gates=protocol['gates_on_H1_actual_ECM_frames'],g0='Previously established, not rerun.',
        G1_G2='All and reference-to-end. Clear denominator only for G2, errors on accepted clear frames only.',
        G3_G4='Use loaded I0 to end, sheet present. Before I0 no operational certificate: for uncut FP diagnostics '
        'only, use the frozen v3.1 intact-preflight self-reference on each sheet frame, never a future reference. '
        'Coverage on episodes with >=1 finite interval: all such frames must cover truth. No zero error imputation. '
        'Stratify by episode guide band. Empty strata unassessed, not passes.',
        G5='Same closed/hold definitions as D_cal: abs(jaw)<=1e-7, post-I0, band<=0.5mm; stationary also consecutive '
        'closed and TCP matrices equal within 1e-7. Pool observed station errors; signed protocol uses median '
        'absolute error; report arithmetic mean separately. No interpolation of missing stations.',
        G6='Pinned tick 7 EXPOSE->ALIGN loaded intact I0 and tick 16 frozen geometry. Main native only, intact '
        'reference and all hidden alternatives use identical appearance seed 0, zero Gaussian depth noise and '
        'registered dropout decoder seed 0. No rescaling to HD. Only sheet is re-rendered; archived non-sheet '
        'optics remain. Any finite interval not covering both 7 and 10 mm FAILS, even if no TARGET is issued.',
        g6_pins={str(p):h for p,h in G6_PINS.items()}))
    episodes = data.split_manifest('D_val')
    if (len(episodes)!=40 or {e['index'] for e in episodes}!=set(range(40)) or any(e['split']!='D_val' for e in episodes)
        or any(sum(e['guide_band_m']==band for e in episodes)!=10 for band in BANDS)):
        raise ValueError('wrong trajectory split or strata')
    for e in episodes:
        names = [r['name'] for r in e['frames']]
        if not 0<=e['reference']<len(names) or len(names)!=len(set(names)) or any(Path(n).name!=n for n in names):
            raise ValueError('invalid frame manifest')
    with torch.inference_mode():
        tools,slits = joint(episodes,model,radii,nets,reader,sigmas)
    expected = {(e['index'],r['name']) for e in episodes for r in e['frames']}
    if any(len(rs)!=len(expected) or {tool.key(r) for r in rs}!=expected for rs in tools.values()):
        raise ValueError('incomplete S1-C exposure set')
    c = {}
    for group in ('all','loaded'):
        c[group] = base.groups({k:[r for r in rs if group=='all' or r['loaded']] for k,rs in tools.items()})
        for k,d in c[group].items():
            t = d['clear_tcp']
            d['G1'] = d['blocked_false_accept']==0 if d['blocked'] else None
            d['G2_checks'] = dict(coverage=d['clear_coverage']>=.85 if d['clear'] else None,
                p50=t['p50_m']<(.0006 if k.endswith('rgbd') else .0012) if t['n'] else None,
                outliers=t['outlier_gt_2mm_rate']<.05 if t['n'] else None)
            d['G2'] = all(x is True for x in d['G2_checks'].values())
    for domain in slits.values():
        for ep,e in zip(episodes,domain,strict=True):
            sheet = [(r['name'],i>=ep['reference']) for i,r in enumerate(ep['frames']) if r['has_sheet']]
            if e['index']!=ep['index'] or sheet!=[(r['frame'],r['loaded']) for r in e['frames']]:
                raise ValueError('incomplete S1-B observation series')
    b = {k:slit_summary(rs,k.endswith('rgbd')) for k,rs in slits.items()}
    items = {k:dict(filename=k+'.json',frames=len(rs)) for k,rs in tools.items()}
    for k,rs in tools.items():
        path = DEST/items[k]['filename']
        io.write(path,dict(tool_frames=rs,slit_episodes=slits[k]))
        items[k]['sha256'] = data.sha(path)
    with torch.inference_mode():
        counterfactual = g6(model,radii)
    gates = dict(G1=all(d['G1'] is True for ds in c.values() for d in ds.values()),
                 G2=all(d['G2'] for ds in c.values() for d in ds.values()),G3=all(d['G3']['passed'] for d in b.values()),
                 G4=all(d['G4']['pass_ge_0p90'] is True for d in b.values()),
                 G5=all(d['G5']['stationary_hold']['pass_median_lt_0p25mm'] is True for k,d in b.items() if k.endswith('rgbd')),
                 G6=counterfactual['passed'])
    io.write(DEST/'evaluation.json',dict(registration_sha256=data.sha(reg),split='D_val',episodes=len(episodes),
        episode_frame_sha256={e['index']:io.fingerprint(e['frames']) for e in episodes},S1_C=c,S1_B=b,G6=counterfactual,
        gates=gates,all_demonstrated=all(value is True for value in gates.values()),
        frame_evidence=items,hard_stop='D_val',release_h1=False))
    print('D_val hard stop:',gates,flush=True)


if __name__=='__main__':
    main()
