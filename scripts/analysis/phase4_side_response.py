"""Paired incision response on the same single-arm wide images, separate from shaft estimates."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
import run_phase4_side_probe_v1 as exp
import phase4_side_probe_audit as paired
from run_phase4_side_probe_v1 import ROOT,HOME,DATA,SLOTS,check,read,sha,emit
from phase4_side_probe_audit import reader,replay,KEYS,TICKS,eye
from phase4_parallax_screen import lock
import phase4_parallax_edge as sensor
import phase4_aperture_state as aperture
import phase4_aperture_response as geometry

ID = 'phase4_side_response_v1'
OUT = DATA/ID
K = np.r_[sensor.F,sensor.F,sensor.PP]
PAIRS = reader.PAIRS
ROWS = [4,5,6,7]


def plan():
    cfg = read(exp.SPEC)
    check(sha(exp.SPEC)==exp.PIN and cfg['ticks']==list(TICKS) and len(PAIRS)==6
          and cfg['previous']==sha(HOME/exp.previous.ID/'field/summary.json'),
          'changed paired history')
    modules = (exp,paired,reader,eye,sensor,aperture,aperture.direct,geometry)
    sources = [Path(__file__),exp.SPEC]+[Path(m.__file__) for m in modules]
    return dict(id=ID,source=exp.ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        slots=list(SLOTS),pairs=[list(v) for v in PAIRS],rows=ROWS,
        design='Supplemental assessment, after testing a stationary frame per mount in the parent '
          'parallax trial and before reading moving images. Same four two-cut fixtures. Keep all '
          'failed or unreadable comparisons. Apply the unchanged optical face-depth and recess '
          'reader in the native wide lens on four levels. Freeze optical left/right edge motion, '
          'width change and missing-depth negatives before loading mechanical labels. Compare the '
          'two apparent edges with the independently scored inward motion of each TCP using the '
          'same 0.12 mm deadband. Evaluate side identification jointly, separately from classifying '
          'narrowing of the actual incision on rows 4..7 and whole-sheet contraction. Never treat '
          'either as slip. For the eight unilateral movements report the measured displacement of '
          'each lip, signed with respect to the active side, and compare apparent width, physical '
          'width between columns 11/12, outer width 1/22, and the primary shaft result. Compare '
          'both motion orders, count unique physical pairs and duplicated starts. Retain each '
          'cue only if all 24 pairs agree with its own reference, with no accepted missing depth. '
          'No reclassification of earlier labels, authorization, gain fitting or recovery. '
          'All motions and histories are shared with the shaft study.')


def labels(delta):
    a,b,w = (delta[k] for k in ('left_mm','right_mm','opening_mm'))
    if any(x is None for x in (a,b,w)):
        return dict(arms=['unresolved']*2,narrow='unresolved')
    return dict(arms=[eye.direction(a),eye.direction(-b)],narrow=eye.direction(-w))


def optical(folder,files):
    names = [k for k in KEYS if folder.name+'/'+k+'.npz' in files]
    check(names==list(KEYS[:len(names)]) and sha(folder/'run.json')==files[folder.name+'/run.json'],
          'incorrect exposure sequence')
    if not names:
        return dict(frames=[],pairs=[])
    log = read(folder/'run.json')
    arr = log['observations']['arrival']
    loaded = arr['call']['result']
    check(loaded['bound'] and loaded['observed'] and loaded['digest']==arr['digest'] and arr['steps']==144,
          'missing optical anchor')
    axes = np.array([loaded[k] for k in ('front_m','u','v')])
    x = np.asarray(log['hold']['arrival']['reply']['facts']['xyz'])[:,0]
    check((x[:,2]>0.).sum()>=3,'missing left bank')
    centre = np.median(sensor.project(x[x[:,2]>0.]),axis=0)
    frames = []
    for key in names:
        pixels = replay.load(folder,files,key)
        rgb,z = pixels[:2]
        digest = paired.camera.optics.fingerprint(pixels)
        seq = aperture.observe((rgb,z),*axes,K,centre,loaded['half_mm'])
        blank = aperture.observe((rgb,np.zeros_like(z)),*axes,K,centre,loaded['half_mm'])
        check(not any(blank['sections']) and blank['corner'] is None,'missing depth used')
        frames.append(dict(digest=digest,sections=sum(t is not None for t in seq['sections']),reading=seq))
    pairs = []
    for i,j in PAIRS:
        if j>=len(frames):
            continue
        delta = aperture.direct.difference(frames[i]['reading'],frames[j]['reading'],axes[1],K)
        pairs.append(dict(i=i,j=j,delta=delta,**labels(delta)))
    return dict(frames=frames,pairs=pairs)


def predict():
    info = plan()
    check(read(OUT/'start.json')==info and not (OUT/'lock.json').exists()
          and not (OUT/'predictions.json').exists(),'unexpected registration')
    physical = sha(exp.OUT/'lock.json')
    files = read(exp.OUT/'lock.json')
    rows = {k:optical(exp.OUT/k,files) for k in SLOTS}
    check(sha(exp.OUT/'lock.json')==physical and info==plan(),'changed inputs')
    emit(OUT/'predictions.json',dict(physical=physical,slots=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(k,observations,receipt,files):
    from hashlib import sha256
    field = receipt['field']
    prefix = exp.OUT/k
    check(len(field['shots'])==len(observations['frames']) and
          all(sha(prefix/n)==files[k+'/'+n] for n in ('run.json','support.npz')),'missing observations')
    log = read(prefix/'run.json')
    for key,frame in zip(KEYS,observations['frames']):
        check(log[key]['digest']==frame['digest'],'wrong frame identity')
    with np.load(prefix/'support.npz',allow_pickle=False) as s:
        x,t,u = s['nodes'],s['tcp'],s['u']
    result = []
    for p,ref in zip(observations['pairs'],field['pairs'],strict=True):
        i,j = p['i'],p['j']
        a,b = TICKS[i]-1,TICKS[j]-1
        check((i,j)==(ref['i'],ref['j']) and labels(p['delta'])=={n:p[n] for n in ('arms','narrow')},
              'changed optical record')
        tcp = 1000.*((t[b,:,:,3]-t[a,:,:,3])@u)*[1.,-1.]
        check(np.allclose(tcp,ref['tcp_mm'],rtol=0.,atol=1.e-8),'different active side')
        lips = [float(1000.*np.median((x[b,ROWS,c]-x[a,ROWS,c])@u)) for c in (11,12)]
        gap = geometry.width(x[a],x[b],ROWS,11,12)
        outer = geometry.width(x[a],x[b],ROWS,1,22)
        state = [eye.direction(v) for v in tcp]
        digest = sha256(x[[a,b]].tobytes()+t[[a,b]].tobytes()).hexdigest()
        result.append(dict(p,tcp_mm=tcp.tolist(),expected=state,gap=gap,outer=outer,lips_mm=lips,
            start=sha256(x[a].tobytes()+t[a].tobytes()).hexdigest(),mechanics=digest,
            shaft={m:[ref['result'][side][m]['state'] for side in eye.SIDES] for m in eye.METHODS}))
    return result


def group(rows):
    result = dict(n=len(rows),unique=len(set(r['mechanics'] for r in rows)),
        starts=len(set(r['start'] for r in rows)),missing=sum('unresolved' in r['arms'] for r in rows),
        sides=sum(r['arms']==r['expected'] for r in rows),
        shaft={m:sum(r['shaft'][m]==r['expected'] for r in rows) for m in eye.METHODS})
    for key in ('gap','outer'):
        def label(r):
            return eye.direction(r[key]['mm']) if r[key]['mad']<=.15 else None
        result[key] = dict(correct=sum(r['narrow']==label(r) for r in rows),
            ambiguous=sum(label(r) is None for r in rows),
            inward=sum(label(r)=='inward' for r in rows),
            quiet=sum(label(r)=='quiet' for r in rows))
    return result


def summarize(rows):
    check(list(rows)==list(SLOTS),'different cohort')
    for v in rows.values():
        check([(p['i'],p['j']) for p in v]==[p for p in PAIRS if p[1]<=max(
              (r['j'] for r in v),default=0)] and all(
              r['expected']==[eye.direction(t) for t in r['tcp_mm']] and
              labels(r['delta'])=={k:r[k] for k in ('arms','narrow')} for r in v),'unmatched readings')
    all_pairs = [r for history in rows.values() for r in history]
    parts = {k:[r for r in all_pairs if r['expected']==state] for k,state in (
        ('left',['inward','quiet']),('right',['quiet','inward']),('both',['inward','inward']),
        ('still',['quiet','quiet']))}
    check(sum(map(len,parts.values()))==len(all_pairs),'unknown motion group')
    active = {}
    for k,items in rows.items():
        for r in items:
            if r['expected'].count('inward')!=1:
                continue
            j = r['expected'].index('inward')
            a,b = r['lips_mm']
            sign = 1-2*j
            value = r['delta']['opening_mm']
            active[k+'/'+str(r['j'])] = dict(side=eye.SIDES[j],step=TICKS[r['j']],
                own_mm=sign*(a,b)[j],opposite_mm=sign*(a,b)[1-j],
                gap_mm=r['gap']['mm'],outer_mm=r['outer']['mm'],
                optical_mm=None if value is None else -value)
    stats = group(all_pairs)
    return dict(groups={k:group(v) for k,v in parts.items()},overall=stats,unilateral=active,
        eligible=[k for k,v in [('side',stats['sides']),('narrow',stats['gap']['correct']),
                 ('outer',stats['outer']['correct'])] if v==24],new_trials=0,qualification=False,authority=False)


def score(pin):
    src = HOME/exp.ID
    check(read(OUT/'start.json')==plan() and sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and not (OUT/'scores.json').exists(),'changed optical observations')
    pred = read(OUT/'predictions.json')
    s = read(src/'field/summary.json')
    receipt = read(src/'field/scores.json')
    check(sha(src/'field/summary.json')==sha(exp.OUT/'field/summary.json') and
          s['physical']==pred['physical']==sha(exp.OUT/'lock.json')==sha(src/'lock.json') and
          s['scores']==sha(src/'field/scores.json') and s['lock']==sha(src/'field/lock.json')
          and list(receipt)==list(SLOTS)==list(pred['slots']),'inconsistent pairing')
    files = read(src/'lock.json')
    rows = {k:assess(k,pred['slots'][k],receipt[k],files) for k in SLOTS}
    report = summarize(rows)
    check(all(report['overall']['shaft'][m]==s['methods'][m]['joint'] for m in eye.METHODS),'different direction')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json'),
        parent=sha(src/'field/summary.json'),physical=pred['physical']))
    print(report['overall'],report['eligible'],flush=True)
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
