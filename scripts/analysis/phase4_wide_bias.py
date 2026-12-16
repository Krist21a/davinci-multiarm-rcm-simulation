"""Attribute wide-view landmark displacement after sealing optical positions on known pilots."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
import phase4_coaxial_screen as screen
from phase4_coaxial_screen import roll,ROOT,PRIOR,load,sha,emit,require,station,MODE
from s2q2_pipe_v1 import channel

WORKER = ROOT/'scripts/learn/phase4_wide_landmarks.py'
PREV = ROOT/'validation/task/phase4_coaxial_v1'
PROOF = '54c952601740770bacd485b31666dc53a5d4b6af6aae2aaefcb3610ed89ae9f8'
STAGES = (3,5,7,9)
GROUPS = [(i,.30) for i in range(9)]+[(0,.15)]
F = screen.optics.F0
CENTER = np.array([639.5,479.5])


def register(root):
    parent = screen.registration(root)
    require(sha(PREV/'summary.json') == PROOF and sha(PREV/'lock.json') == load(PREV/'summary.json')['lock']
            and sha(PREV/'registration.json') == load(PREV/'lock.json')['registration']
            and load(PREV/'registration.json') == dict(parent,widths=list(parent['widths'])),
            'unverified comparison')
    ledger = load(PRIOR)
    inputs = {}
    for name,rec in ledger['ledger'].items():
        items = []
        for row in rec['views']:
            views = row['views']
            require([v['pose'] for v in views] == ledger['criteria']['poses']
                    and len(views) == 9 and all(sha(root/name/'station'/v['file']) == v['sha256']
                    and abs(v['K'][2]-F) < 1.e-8 and v['K'][:2] == [1280,960]
                    and v['K'][3] == .30 for v in views),'unpaired station')
            items.append([v['sha256'] for v in views])
        inputs[name] = items
    files = [Path(__file__),WORKER,ROOT/'scripts/learn/markerless_stage1_supervision.py',
             ROOT/'scripts/learn/cache_s1b_v4.py',ROOT/'scripts/learn/s2q3_refdiag_worker_v1.py',
             ROOT/'scripts/learn/s2q3_refdiag_tap_v1.py',ROOT/'scripts/learn/s2u3b1_slit_reader_v5_1.py',
             ROOT/'scripts/learn/s2u3b1_planes.py',ROOT/'scripts/learn/s2q2_pipe_v1.py',
             ROOT/'scripts/learn/s2q2_optics_v1.py',Path(screen.__file__)]
    return dict(prior=roll.PIN,coaxial=PROOF,inputs=inputs,groups=GROUPS,stages=STAGES,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='All four known P1 trajectories at all nine real poses and native noise. '
                'Separately diagnose the original 150 mm range at pose 0. Read every first/current pair '
                'using the frozen slit network in isolation. No commits, intervals, retries or actions. '
                'Predictions downstream of a refused reference are diagnostics only. No predictions from '
                'the qualification or development evaluation sets. No registration or tuning of a new head.',
                method='Lock all imaged coordinates before scoring. Independently verify each scoring sidecar '
                'and crossing pattern. At nominal stages 3/5/7/9 compare the two estimated lips with the '
                'projection of structural row r at columns 11 and 12. This is the mechanical front proxy, '
                'not necessarily the last optically visible row. Project bracketing row pairs r-1 and r+1 '
                'at columns 9 and 14. Express signed shifts along their projected axis in nominal mm. '
                'Split the relative offset exactly into lip error, physical offset and opposite station '
                'error. Include all outputs and separately the visible lips with two valid stations. '
                'Report the largest absolute median component per stage; report ties, null on no support. '
                'No reinterpretation of these local shifts as a certificate or corrected length. '
                'Check every previously committed reference and readable raw mm at the primary 150 mm '
                'setting against the original locked call. Keep unaligned inputs as failures.')


def capture(root,out):
    reg = register(root)
    out.mkdir(exist_ok=False)
    emit(out/'registration.json',reg)
    ledger = load(PRIOR)['ledger']
    files = {}
    with channel(screen.pf.v.optical.PY,WORKER) as ask:
        for index,(pose,far) in enumerate(GROUPS):
            cases = {}
            for name,rec in ledger.items():
                series = station.packets(root/name/'station',rec['views'],pose,MODE)
                def crop(packet):
                    _,rgb,z = packet
                    a = z[roll.CROP]
                    return rgb[roll.CROP],a if far == .3 else np.where(a>far,np.float32(0),a)
                ref = crop(series[0])
                shots = []
                for packet in series[1:]:
                    first,now = ask(F,[ref,crop(packet)])
                    if not shots:
                        shots.append(first)
                    require(first == shots[0],'reference was not repeatable')
                    shots.append(now)
                cases[name] = shots
            path = out/f'pose_{index:02d}.json'
            emit(path,cases)
            files[path.name] = sha(path)
            print('locked coordinates',pose,far,flush=True)
    require(register(root) == reg,'source changed during diagnostic')
    emit(out/'lock.json',dict(registration=sha(out/'registration.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


def project(x):
    x = np.asarray(x)
    require(np.isfinite(x).all() and (x[...,2]>0).all(),'out of camera')
    return CENTER-F*x[...,:2]/x[...,2,None]


def material(folder,rec):
    require(sha(folder/'result.json') == rec['result_sha256'] and
            sha(folder/'run.json') == load(folder/'result.json')['run_sha256'],'changed score inputs')
    log = load(folder/'run.json')
    bank = []
    for i,frame in enumerate(rec['views']):
        key = frame['key']
        path = folder/'scoring'/(key+'.npz')
        require(sha(path) == log['scoring_sidecars'][key]['sha256'],'changed score sidecar')
        with np.load(path,allow_pickle=False) as raw:
            require(float(raw['stamp']) == frame['stamp']
                    and str(raw['frame_sha256']) == log['captures'][key]['sha256'],'mismatched shutter')
            xyz = raw['nodes']
            a,b,alive = raw['edges'].reshape(-1,3).T
        require(xyz.shape == (14,24,3) and np.isfinite(xyz).all() and len(a) == 1219
                and np.isin(alive,[0,1]).all(),'incomplete material record')
        # The cross-row diagonal may remain in a partial terminal slot.
        rows = a//24
        pick = (a%24==11)&(b%24==12)&(rows==b//24)
        target = (0,*STAGES)[i]
        broken = int((alive==0).sum())
        require(np.array_equal(rows[pick],np.arange(14))
                and np.array_equal(alive[pick],np.arange(14)>=target)
                and broken in ((17,18) if target==9 else (2*target,)),'different structural stage')
        bank.append((xyz,broken))
    return bank


def offsets(xyz,view,obs,r):
    require(r in STAGES,'wrong bracket')
    cam = (xyz-np.asarray(view['t']))@np.asarray(view['R'])
    uv = project(cam)
    i = (r-1)//2
    banks = np.array([uv[j,[9,14]] for j in (r-1,r+1)])
    lips = uv[r,[11,12]]
    axis = banks[1].mean(0)-banks[0].mean(0)
    pitch = float(np.linalg.norm(axis)*.5)
    require(pitch >= 1.,'degenerate projected step')
    unit = axis/(2*pitch*pitch)
    predicted = np.asarray(obs['banks'])[i:i+2]
    now = np.mean(obs['lips'],axis=0)
    est = predicted.mean(axis=(0,1))
    truth = banks.mean(axis=(0,1))
    a = float((now-lips.mean(0))@unit)
    b = float((lips.mean(0)-truth)@unit)
    c = float((truth-est)@unit)
    total = float((now-est)@unit)
    require(abs(a+b+c-total)<1.e-8,'nonadditive attribution')
    valid = all(obs['valid'][i:i+2])
    shift = None
    if valid:
        lifted = np.array(obs['lifted'][i:i+2])
        require(lifted.shape == (2,2,3)
                and np.max(np.abs(project(lifted)-predicted)) < 1.e-3,'wrong station calibration')
        shift = float((est-project(lifted.mean(axis=1)).mean(axis=0))@unit)
    return dict(stage=r,pitch_px=pitch,front=a,physical=b,stations=c,total=total,depth_adjustment=shift,
                near_station_error=float((predicted[0].mean(0)-banks[0].mean(0))@unit),
                far_station_error=float((predicted[1].mean(0)-banks[1].mean(0))@unit),
                visible=all(obs['visible'][:2]),bracket=valid,reason=obs['reason'],raw_mm=obs['geometry_mm'])


def stats(rows):
    if not rows:
        return None
    parts = ('front','physical','stations')
    values = {k:float(np.median([r[k] for r in rows])) for k in
              (*parts,'total','pitch_px','near_station_error','far_station_error')}
    largest = max(abs(values[k]) for k in parts)
    return dict(n=len(rows),medians=values,largest=[k for k in parts if abs(values[k]) == largest],
                negative=sum(r['total']<0 for r in rows),geometry=sum(r['raw_mm'] is not None for r in rows),
                failure_counts=dict(Counter(r['reason'] or 'readable' for r in rows)))


def summary(rows):
    result = {}
    for group,limit in [('native',9),('range150',1)]:
        cases = [s for s in rows if s['group'] == group]
        require(len(cases) == 4*limit and len({(s['pose'],s['name']) for s in cases}) == len(cases)
                and all([r['stage'] for r in s['measures']] == list(STAGES) for s in cases),'incomplete cases')
        stages = {}
        for stage in STAGES:
            here = [r for case in cases for r in case['measures'] if r['stage'] == stage]
            stages[str(stage)] = dict(all=stats(here),supported=stats([r for r in here if r['visible'] and r['bracket']]))
        result[group] = dict(stages=stages,first=dict(Counter(s['entry'] for s in cases)),
                             intact=sum(s['intact'] for s in cases))
    return result


def score(root,out,control,pin):
    lock = load(out/'lock.json')
    require(sha(out/'lock.json') == pin and lock['registration'] == sha(out/'registration.json')
            and json.loads(json.dumps(register(root))) == load(out/'registration.json')
            and list(lock['files']) == [f'pose_{i:02d}.json' for i in range(len(GROUPS))]
            and all(sha(out/k)==h for k,h in lock['files'].items()),'broken lock')
    original = screen.label(0.,.15)
    require(sha(control/'lock.json') == load(PREV/'summary.json')['lock']
            and sha(control/original) == load(control/'lock.json')['files'][original],'wrong original')
    actual = load(control/original)
    reg = load(PRIOR)['ledger']
    cases = {name:material(root/name,rec) for name,rec in reg.items()}
    records = []
    for i,(pose,far) in enumerate(GROUPS):
        batch = load(out/f'pose_{i:02d}.json')
        require(list(batch) == list(reg),'missing pilots')
        for name,seq in batch.items():
            require(len(seq)==5,'lost shutter')
            first = seq[0]
            if far == .15:
                require(first['intact'] == actual[name][0]['committed'],'unmatched primary reference')
                if first['intact']:
                    for row,v in zip(seq[1:],actual[name][1:],strict=True):
                        current = v['reply']['s_hat_mm']
                        require(current is None or abs(current-row['geometry_mm'])<1.e-5,'raw mm not reproduced')
            metrics = []
            for j,(r,obs) in enumerate(zip(STAGES,seq[1:],strict=True),1):
                xyz,broken = cases[name][j]
                view = reg[name]['views'][j]['views'][pose]
                m = offsets(xyz,view,obs,r)
                metrics.append(dict(m,broken=broken))
            records.append(dict(group='native' if far == .3 else 'range150',pose=pose,name=name,
                                intact=first['intact'],entry=first['entry'],measures=metrics))
    facts = summary(records)
    require(sha(out/'lock.json') == pin and all(sha(out/k)==h for k,h in lock['files'].items()),
            'changed positions')
    emit(out/'offsets.json',records)
    emit(out/'summary.json',dict(lock=pin,offsets=sha(out/'offsets.json'),results=facts,
                                  new_families=0,motion_authority=False,qualification=False))
    print(sha(out/'summary.json'),facts['native']['first'])
    for k,v in facts['native']['stages'].items():
        print(k,v['all']['medians'],v['supported']['n'] if v['supported'] else 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.lock:
        score(args.root,args.out,args.control,args.lock)
    else:
        capture(args.root,args.out)
