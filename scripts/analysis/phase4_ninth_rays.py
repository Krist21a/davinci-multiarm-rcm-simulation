"""Test a fixed training-only template at both inner stations. No optical or mechanical authority."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_ninth_profile as fit
import phase4_inner_witness as prior
from phase4_inner_witness import profile,trial,HOME,ROOT,DATA,read,sha,check,emit,lock
from phase4_ninth_profile import base,contour,old
import phase4_native_inner_pair as eye
from phase4_transverse_channel import K

ID = 'phase4_ninth_rays_v1'
OUT = DATA/ID
PIN = 'ce31fc72c9c04fb2ecba8f2d7e5b6258e819675886a0ee00a0c99bd8d5054fd5'
WITNESS = '1cee26014697bc32dfaa69931040376843793f261f217d16a6b401701705c7b0'
MODELS = {9:(fit.ID,PIN),14:(base.ID,fit.PIN)}
HD = np.asarray(old.worker.intrinsics(old.CHOICE))
GRID = old.axes(old.CHOICE)
SCALE = K[0]/HD[0]


def plan():
    models = {}
    for j,(n,h) in MODELS.items():
        p = HOME/n
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==h and sha(p/'profile.json')==s['profile']
              and sha(p/'start.json')==s['start'] and read(p/'start.json')['columns']==[j],
              'different template')
        models[str(j)] = s['profile']
    for n,h in ((profile.ID,prior.PROFILE),(prior.ID,WITNESS)):
        p = HOME/n
        check(sha(p/'summary.json')==h and sha(DATA/n/'lock.json')==read(p/'summary.json')['lock']
              and lock(DATA/n)==read(DATA/n/'lock.json'),'different paired images')
    files = [Path(__file__),*(Path(m.__file__) for m in
             (profile,prior,fit,contour,eye,eye.local,profile.archive.teeth.history.prior,old.worker)),
             ROOT/'scripts/analysis/phase4_hold_alignment.py',ROOT/'scripts/vision/phase4_transverse_channel.py']
    return dict(id=ID,profile=PIN,witness=WITNESS,models=models,hd=HD.tolist(),native=K.tolist(),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},rows=[4,5,6,7],
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective image development, unseen by the column 9 training fit. Compare '
        'columns 9 and 14 independently on every reference and current HD exposure from the '
        'paired contour ledger. Original mask correlation and peak veto, no expected location. '
        'Lift detected pixels at native resolution using only direct measured surface depth. '
        'Count accepted pixels and matched native rows separately. Reject rows outside the original '
        '4 HD pixel association disk in independent evaluation. Count pairs with three common '
        'lifted rows in the disk at both times. Score relative transverse displacement at the same '
        'rows, report median absolute error per pair and count over 0.12 mm. Report all images, '
        'distinct HD pairs, V4 and terminals. No calibration on evaluation, no frame blending, no '
        'assignment of two stations by nearest truth. No change to forward/backward checks or '
        'motion. A candidate for optical cycle testing must have three accurate rows and motion '
        'error <=0.12 mm at every V4 endpoint, with no failed blank-depth controls.')


def detect(frame,model):
    rgb,z = frame
    points = model.locate(rgb[GRID])
    lifted = eye.direct(frame,points,HD,K)
    empty = eye.direct((rgb,np.zeros_like(z)),points,HD,K)
    check(not empty.any() and lifted.shape==(4,3) and np.isfinite(lifted).all(),'unobserved depth')
    native = [None if p is None else (K[2:]+(np.array(p)-HD[2:])*SCALE).tolist() for p in points]
    return dict(uv=native,xyz=lifted.tolist(),blank=True)


def sources():
    return zip(read(profile.OUT/'predictions.json')['rows'],read(prior.OUT/'predictions.json')['rows'],strict=True)


def collect(cfg):
    templates = {str(j):contour.Localizer(contour.load_profile((HOME/n/'profile.json').read_bytes(),
                 cfg['models'][str(j)])) for j,(n,_) in MODELS.items()}
    cache,rows = {},[]
    prev = None
    for r,a in sources():
        key = r['group'],r['slot']
        if key!=prev:
            p,f,d = profile.keys(*key)
            prev = key
        tags = [k for k,v in d.items() if k.startswith('recovery_') and isinstance(v,dict)
                and v.get('steps')==r['tick'] and 'digest' in v]
        check(len(tags)==1,'unbound tag')
        arrival = d['observations']['arrival']
        axis = arrival['call']['result']['u']
        check(arrival['steps']==144 and arrival['call']['result']['observed']
              and a['images']==[arrival['digest'],d[tags[0]]['digest']],'changed reference')
        for tag,h in zip(('arrival',tags[0]),a['images'],strict=True):
            if h not in cache:
                image,digest = profile.archive.teeth.history.prior.frame(p,f,tag)
                check(h==digest,'changed image')
                cache[h] = {j:detect(image,model) for j,model in templates.items()}
        rows.append(dict(group=r['group'],slot=r['slot'],tick=r['tick'],images=a['images'],axis=axis))
    return dict(frames=cache,rows=rows)


def predict(pin):
    check(pin==PIN,'wrong fit')
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    data = collect(cfg)
    check(plan()==cfg,'changed input')
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print(len(data['frames']),len(data['rows']),flush=True)
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(pair,points,axis):
    check(points.shape==(2,4,3) and (points[:,:,2]>0.).all() and np.isfinite(points).all(),
          'invalid evaluation points')
    u = eye.transverse.unit(axis)
    uv = K[2:]-K[:2]*points[:,:,:2]/points[:,:,2:]
    errors = []
    for f,s in zip(pair,uv,strict=True):
        check(f['blank'] and len(f['uv'])==4,'invalid exposure')
        errors.append([None if a is None else float(np.linalg.norm(a-b)/SCALE)
                       for a,b in zip(f['uv'],s,strict=True)])
    xyz = np.array([v['xyz'] for v in pair])
    keep = (xyz[:,:,2]>0.).all(0)
    good = [i for i,k in enumerate(keep) if k and all(e[i] is not None and e[i]<=4. for e in errors)]
    diff = 1000.*(((xyz[1]-xyz[0])-(points[1]-points[0]))@u)
    return dict(error_px=errors,rows=(np.flatnonzero(keep)+4).tolist(),
                close=[i+4 for i in good],motion_mm=[float(diff[i]) for i in good])


def grade(data):
    results = []
    previous = None
    for r in data['rows']:
        key = r['group'],r['slot']
        if key!=previous:
            g,n = key
            f = HOME/g
            manifest = read(f/'lock.json')
            folder = DATA/g/n
            check(sha(f/'registration.json')==manifest['registration.json'] and
                  sha(folder/'support.npz')==manifest[n+'/support.npz'],'changed physical record')
            station = read(f/'registration.json')['station']
            R,t = np.asarray(station['cam_R']),np.asarray(station['cam_t'])
            check(np.allclose(R.T@R,np.eye(3),atol=1.e-7),'invalid camera')
            with np.load(folder/'support.npz',allow_pickle=False) as z:
                x = z['nodes']
            previous = key
        row = {}
        for j in MODELS:
            pts = (x[[143,r['tick']-1],4:8,j]-t)@R
            pair = [data['frames'][h][str(j)] for h in r['images']]
            row[str(j)] = assess(pair,pts,r['axis'])
        results.append(row)
    return results


def stats(seq):
    out = {}
    for j in ('9','14'):
        values = [r[j] for r in seq]
        errors = [float(np.median(np.abs(v['motion_mm']))) for v in values if len(v['close'])>=3]
        out[j] = dict(pairs=len(seq),detected=sum(sum(a is not None for a in v['error_px'][0])>=3
            and sum(a is not None for a in v['error_px'][1])>=3 for v in values),
            lifted=sum(len(v['rows'])>=3 for v in values),matched=len(errors),
            motion_over=sum(e>.12 for e in errors),median_mm=float(np.median(errors)) if errors else None,
            maximum_mm=max(errors,default=None))
    return out


def summarize(data,truth):
    frames = data['frames']
    seen = set()
    unique,fresh,last = [],[],{}
    check(set(frames)=={h for r in data['rows'] for h in r['images']},'unpaired images')
    for r,v in zip(data['rows'],truth,strict=True):
        ids = tuple(r['images'])
        check(len(set(ids))==2 and list(v)==['9','14'],'wrong image pair')
        for j,m in v.items():
            pair = [frames[h][j] for h in ids]
            xyz = np.array([a['xyz'] for a in pair])
            check(all(a['blank'] for a in pair) and xyz.shape==(2,4,3) and np.isfinite(xyz).all(),
                  'invalid optical proof')
            rows = (np.flatnonzero((xyz[:,:,2]>0.).all(0))+4).tolist()
            close = [k for k in rows if all(e[k-4] is not None and e[k-4]<=4. for e in m['error_px'])]
            check(rows==m['rows'] and close==m['close'] and len(close)==len(m['motion_mm'])
                  and np.isfinite(m['motion_mm']).all(),'changed matches')
        if ids not in seen:
            unique.append(v)
            seen.add(ids)
        if r['group']==trial.ID:
            fresh.append(v)
            last[r['slot']] = v
    g = dict(all=stats(truth),distinct=stats(unique),v4=stats(fresh),last=stats(list(last.values())))
    return dict(results=g,blank=2*len(frames),screen={j:v['matched']==4 and not v['motion_over']
        for j,v in g['last'].items()},authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    data = read(OUT/'predictions.json')
    def verify():
        check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and
              cfg==read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'changed seal')
    verify()
    truth = grade(data)
    result = summarize(data,truth)
    verify()
    emit(OUT/'scores.json',dict(data,truth=truth))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
