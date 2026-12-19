"""Check which native contours describe material motion, after an independent image lock."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_crossover_depth as previous
from phase4_crossover_depth import ROOT,HOME,DATA,P,SLOTS,read,sha,emit,check,exp,live,audit,depth
import phase4_endpoint_motion as eye
from phase4_parallax_screen import lock

ID = 'phase4_endpoint_motion_v1'
OUT = DATA/ID
PIN = '113007b131f947bcd7ee04606317b6e15ff31faaef4f4019879b0992b495a8f7'
METHODS = ('baseline','native','strong')
TICKS = live.HD_TICKS


def plan():
    prior = HOME/previous.ID
    s = read(prior/'summary.json')
    check(sha(prior/'summary.json')==PIN and read(prior/'start.json')==previous.plan() and
          s['scores']==sha(prior/'scores.json') and s['protocol']==sha(prior/'start.json') and
          s['parent']==previous.PIN and np.allclose(eye.K,depth.prior.K,rtol=0,atol=1.e-10)
          and abs(eye.SCALE-depth.prior.SCALE)<1.e-10,'wrong parent or calibration')
    paths = [Path(__file__),Path(eye.__file__),Path(eye.local.__file__),Path(previous.__file__)]
    paths += [ROOT/'scripts/vision'/(name+'.py') for name in
              ('phase4_hold_contour_fit','phase4_plain_read','phase4_open_visible_entry','phase4_narrow_observer')]
    paths += [ROOT/'scripts/learn'/(name+'.py') for name in ('s1b_planes_v4','phase4_pitch_hold_worker')]
    return dict(id=ID,source=exp.ID,parent=PIN,slots=list(SLOTS),ticks=list(TICKS),methods=list(METHODS),
        pairs=[list(v) for v in eye.PAIRS],inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Post hoc. On all paired histories reuse the existing 64 px oriented stock gradient '
               'tracker independently at both ends of each of rows 4 to 7. Earlier optical points '
               'only. No metal vote. Original forward/backward limit, measured native depth planes. '
               'Compare unmodified HD, both native ends, and native with peak >= 0.80 and gap >= 0.03 '
               'in both directions as a sensitivity check. Count uniform tissue, metal in the depth '
               'window, native ray error in pixels, per-end coverage and static/reverse response. '
               'No missing depth control may produce an endpoint. Compare signed per-row widths '
               'for 354 to later, 366 to 374 and 382, and 382 to 383. For 354 pairs add the change '
               'to the prior per-row 144-to-354 HD change, without replacing the loaded reference. '
               'Compare against all four rows of the same two material columns. At least three valid '
               'rows, original 8..18 mm, +/-0.12 mm and MAD 0.15 mm limits. Require all loaded '
               'classes, including all pulls, correct with no abstention or false requests and all '
               'static and reverse classes correct before further consideration. No grip inference, '
               'no control, no qualification. Seal before reading material histories.')


def landmarks(v):
    return np.array(v['facts']['xyz'],float)[:,[0,2]]


def observe(folder,files):
    check(sha(folder/'run.json')==files[folder.name+'/run.json'],'changed optical anchors')
    history = read(folder/'run.json')
    data,ids = {},[]
    channel = audit.independent.audit.replay
    with patch.dict(channel.old.host.packet.VIEWS,work=channel.old.window.VIEW):
        for i,key in enumerate(live.HD_KEYS):
            frame = channel.old.frame(folder,key,files[folder.name+'/'+key+'.npz'])
            ids.append(history[key]['digest'])
            for name,value in zip(('rgb','depth','valid'),frame,strict=True):
                data[f'{name}_{i}'] = value
            data[f'anchor_{i}'] = landmarks(history[key]['event']['reply']['current']['baseline'])
    buf = BytesIO()
    np.savez(buf,**data)
    run = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                         input=buf.getvalue(),capture_output=True,timeout=180)
    check(run.returncode==0,run.stderr[-1200:].decode(errors='replace'))
    result = json.loads(run.stdout)
    check(ids==result['images'] and all(np.array_equal(data[f'anchor_{i}'],p)
          for i,p in enumerate(result['anchors'])),'unbound image or landmark')
    return result


def predict():
    spec = plan()
    pin = sha(exp.OUT/'lock.json')
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists() and
          pin==sha(P/'lock.json'),'unregistered or repeated analysis')
    files = read(exp.OUT/'lock.json')
    rows = {}
    for k in SLOTS:
        rows[k] = observe(exp.OUT/k,files)
        print(k,'optical comparisons',len(rows[k]['measurements']),flush=True)
    check(sha(exp.OUT/'lock.json')==pin and spec==plan(),'changed history')
    emit(OUT/'predictions.json',dict(physical=pin,rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)

def width(points):
    p = np.array(points,float)
    check(p.shape==(4,2,3) and np.isfinite(p).all(),'invalid stations')
    w = 1000.*np.linalg.norm(p[:,0]-p[:,1],axis=1)
    return np.where((p[:,:,2]>0.).all(1)&(w>=8.)&(w<=18.),w,np.nan)


def policy(values):
    array = np.asarray(values,float)
    check(array.shape==(4,),'incorrect row count')
    used = np.flatnonzero(np.isfinite(array))
    mm = mad = None
    action = 'missing'
    if len(used)>=3:
        v = array[used]
        mm = float(np.median(v))
        mad = float(np.median(abs(v-mm)))
        action = ('dispersion' if mad>.15 else 'would_pull' if mm>.12 else
                  'overstretch_veto' if mm<-.12 else 'in_band')
    return dict(rows=(used+4).tolist(),mm=mm,mad=mad,action=action)


def motion(a,b):
    project = eye.local.rays
    return (project(b.reshape(-1,3),eye.K)-project(a.reshape(-1,3),eye.K)).reshape(4,2,2)


def grade(item,starts,ends,actual):
    evidence = item['evidence']
    check(len(evidence)==8 and item['missing_depth']==2,'missing control')
    details = []
    for entry,(i,j) in zip(evidence,np.ndindex((4,2)),strict=True):
        hit = entry['hit']
        use = entry['accepted']
        quality = use and eye.supported(hit)
        check(entry['row']==i+4 and entry['column']==(1,14)[j] and entry['strong']==quality and
              use==bool(starts[i,j,2]>0. and ends[i,j,2]>0.) and
              (not use or (hit['valid'] and entry['source']['centre'] and entry['target']['centre'])),
              'unverified measurement')
        vector = np.array(hit['forward']['uv']) if use else None
        if use:
            delta = eye.local.rays(np.array([starts[i,j],ends[i,j]]),eye.K)
            check(np.allclose(delta[1]-delta[0],vector,rtol=0,atol=1.e-8),'wrong optical ray')
        details.append(dict(row=i+4,column=entry['column'],used=use,strong=quality,
            uniform=entry['source']['uniform'],metal=entry['source']['metal']>0,
            source_visible=entry['source']['centre'],actual_px=actual[i,j].tolist(),
            measured_px=vector.tolist() if use else None))
    return details


def assess(k,predicted,files,station,original):
    folder = exp.OUT/k
    check(all(sha(folder/name)==files[k+'/'+name] for name in ('run.json','support.npz'))
          and original['verified'] and audit.identical(original['field']['crossover']),'changed trial')
    d = read(folder/'run.json')
    optics = np.asarray(predicted['anchors'],float)
    check(predicted['images']==[d[key]['digest'] for key in live.HD_KEYS] and
          np.array_equal(optics,[landmarks(d[key]['event']['reply']['current']['baseline'])
                                 for key in live.HD_KEYS]),'unmatched anchors')
    loaded = landmarks(d[live.HD_KEYS[0]]['event']['reply'])
    rotation,origin = depth.prior.previous.work.sensor.validate_camera(station)
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        nodes = raw['nodes']
    def physical(t):
        return (nodes[t-1,4:8][:,[1,14]]-origin)@rotation
    samples = []
    for item,(i,j) in zip(predicted['measurements'],eye.PAIRS,strict=True):
        check(item['indices']==[i,j],'different endpoints')
        a,b = (np.array(item[key],float) for key in ('start','end'))
        left,right = physical(TICKS[i]),physical(TICKS[j])
        details = grade(item,a,b,motion(left,right))
        baseline = motion(optics[i],optics[j]).reshape(-1,2)
        for endpoint,v in zip(details,baseline,strict=True):
            endpoint['baseline_px'] = v.tolist()
        strong = np.asarray([v['strong'] for v in details]).reshape(4,2).all(1)
        raw = width(a)-width(b)
        measures = dict(baseline=width(optics[i])-width(optics[j]),native=raw,
                        strong=np.where(strong,raw,np.nan))
        section = dict(ticks=[TICKS[i],TICKS[j]],side=original['field']['actual'][0]['side'],
                       endpoints=details,controls=item['missing_depth'],
                       local=dict(actual=policy(width(left)-width(right)),
                                  **{key:policy(v) for key,v in measures.items()}))
        if i==0:
            prior = width(loaded)-width(optics[0])
            section['loaded'] = dict(actual=policy(width(physical(144))-width(right)),
                                     **{key:policy(prior+v) for key,v in measures.items()})
            ref = original['field']['hd'][j]
            for key,value in (('actual',ref['reference']['original']['mm']),
                              ('baseline',ref['measures']['hd']['e_out_mm'])):
                check(abs(section['loaded'][key]['mm']-value)<1.e-8,'changed base width')
        samples.append(section)
    return samples

def tally(packets,method):
    correct = missed = false_pull = refused = changed = 0
    errors = []
    for p in packets:
        answer = p[method]
        actual = p['actual']
        check(actual['rows']==[4,5,6,7] and actual['action'] in
              ('would_pull','in_band','overstretch_veto'),'unresolved reference')
        for o in (actual,answer):
            rows = o['rows']
            check(rows==sorted(set(rows)) and set(rows)<=set(range(4,8)),'bad rows')
            if len(rows)<3:
                check(o['mm'] is None and o['mad'] is None and o['action']=='missing','missing row')
            else:
                check(np.isfinite([o['mm'],o['mad']]).all() and o['mad']>=0. and
                      audit.span.policy.expected_action(o['mm'],o['mad'])==o['action'],'wrong decision')
        a,b = actual['action'],answer['action']
        correct += int(a==b)
        missed += int(a=='would_pull' and b!=a)
        false_pull += int(a!='would_pull' and b=='would_pull')
        refused += int(b in ('missing','dispersion'))
        changed += int(a=='would_pull')
        if answer['mm'] is not None:
            errors.append(abs(answer['mm']-actual['mm']))
    return dict(n=len(packets),pulls=changed,correct=correct,missed=missed,false_pull=false_pull,
        refused=refused,mae_mm=float(np.mean(errors)) if errors else None)


def endpoint_stats(records):
    out = {}
    for col in (1,14):
        group = [v for r in records for v in r['endpoints'] if v['column']==col]
        check(len(group)==len(records)*4 and all(v['used']==(v['measured_px'] is not None)
              and (not v['strong'] or v['used']) for v in group),'missing station')
        paired = [v for v in group if v['used']]
        def mean(key):
            if not paired:
                return None
            return float(np.mean([np.linalg.norm(np.subtract(v[key],v['actual_px'])) for v in paired]))
        out[str(col)] = dict(n=len(group),used=len(paired),strong=sum(v['strong'] for v in group),
            metal=sum(v['metal'] for v in group),uniform=sum(v['uniform'] for v in group),
            visible=sum(v['source_visible'] for v in group),baseline_px=mean('baseline_px'),
            native_px=mean('measured_px'))
    return out


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing cases')
    for path in rows.values():
        check([r['ticks'] for r in path]==[[TICKS[i],TICKS[j]] for i,j in eye.PAIRS] and
              all(('loaded' in r)==(r['ticks'][0]==354) and r['controls']==2 and
                  [(v['row'],v['column']) for v in r['endpoints']]==[(i,j) for i in range(4,8)
                    for j in (1,14)] for r in path),'changed pair or control')
    samples = [r for path in rows.values() for r in path]
    groups = dict(loaded=[r for r in samples if 'loaded' in r],
                  inward=[r for r in samples if r['ticks']==[354,366]],
                  return_window=[r for r in samples if r['ticks'][0]==366],
                  static=[r for r in samples if r['ticks'][0]==382])
    counts = {name:{key:tally([r['loaded' if name=='loaded' else 'local'] for r in group],key)
                    for key in METHODS} for name,group in groups.items()}
    precision = {k:endpoint_stats(v) for k,v in groups.items()}
    for side in ('left','right'):
        group = [v for v in groups['inward'] if v['side']==side]
        check(len(group)==2,'unbalanced comparison')
        precision[side] = endpoint_stats(group)
    retain = {m:all(g[m]['n']==g[m]['correct'] for g in counts.values()) for m in METHODS}
    return dict(widths=counts,rays=precision,retain=retain,controls=sum(r['controls'] for r in samples),
                observations=len(samples),new_trials=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and
          read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed predictions')
    predicted = read(OUT/'predictions.json')
    files = read(P/'lock.json')
    check(sha(P/'registration.json')==files['registration.json'] and
          predicted['physical']==sha(exp.OUT/'lock.json')==sha(P/'lock.json')
          and read(exp.OUT/'lock.json')==exp.seal(),'changed original')
    station = read(P/'registration.json')['station']
    original = read(P/'field/scores.json')
    rows = {k:assess(k,predicted['rows'][k],files,station,original[k]) for k in SLOTS}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json'),parent=PIN))
    print(result['widths'],result['rays']['left'],result['rays']['right'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --register, --predict or --score LOCK')
        score(sys.argv[2])
