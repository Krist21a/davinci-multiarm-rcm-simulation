"""Freeze camera-only measurements on auxiliary WORK images, then check independent geometry."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_pairs_v1 as trial
from run_phase4_field_pairs_v1 import ROOT,HOME,DATA,SLOTS,read,sha,check,emit,paired
import phase4_field_step_paused_audit as audit
import phase4_pair_landmarks as optics
from phase4_view_replay import lock,camera

ID = 'phase4_field_pair_vision_v1'
OUT = DATA/ID
FIELD = trial.OUT/'field'
SPEC = 'a7bb77b2e5b52be63eccc2297eaf946718f51c2a490f7935e503055b70a4f5f2'
VIEWS = dict(paired.VIEWS)
KEYS = paired.KEYS
METHODS = (*VIEWS,'center')


def plan(pin):
    check(sha(trial.SPEC)==trial.PIN==SPEC and sha(FIELD/'lock.json')==pin
          and lock(FIELD)==read(FIELD/'lock.json') and read(FIELD/'start.json')['physical']==sha(trial.OUT/'lock.json')
          and read(trial.OUT/'lock.json')==trial.seal(),'unbound source')
    files = [Path(__file__),*(Path(m.__file__) for m in
        (trial,paired,audit,audit.base,camera,paired.sensor,optics,optics.wide,optics.work,optics.distal,
         optics.rim,sys.modules['phase4_plain_read'],sys.modules['phase4_relative_cues']))]
    return dict(id=ID,source=pin,physical=sha(trial.OUT/'lock.json'),spec=SPEC,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        authority=False,qualification=False,independent_trials=0,
        design='Four development cases, locked PSMs at five rows. Retain missing views and all '
        'refusals. Use only the two native noisy RGB-D observations separately with the same '
        'wide optical result. Also score the unchanged central pixels of the full frame, with '
        'no padding or interpolation, to separate border loss from independent depth noise. '
        'Estimate distal contour and slit wall. Project a known blade length '
        'along the fitted sheet longitudinal axis. Require support on metal and four leave-group-out '
        'fits, the original 2 mm allowance and 10 wide pixel foreground reserve. No steering. '
        'Fit designed on three older clear field_step_v2 images. After sealing compare projected '
        'tip, pivot and wall with encoder-derived endpoints and row five midpoint, each below '
        'or equal to 2 mm in the image plane. Verify simultaneous optical poses and all clipping, '
        'foreground and lens receipts. Report both post-action occlusion cases separately. Require '
        'both and zero false clear for a positive framing screen. Never a tool permission.')


def image(n,key,kind,files):
    if kind=='center':
        native = image(n,key,'native',files)
        return None if native is None else optics.work.crop(native)
    name = n+'/'+key+'_'+kind+'.npz'
    f = trial.OUT/name
    if name not in files:
        check(not f.exists(),'unregistered exposure')
        return None
    check(sha(f)==files[name],'different optical packet')
    with np.load(f,allow_pickle=False) as raw,patch.dict(camera.packet.VIEWS,work=VIEWS[kind]):
        check(raw.files==['rgb','depth','valid'],'non-optical fields')
        frames = camera.packet.packet('work',tuple(raw[k] for k in raw.files))
    for a in frames:
        a.flags.writeable = False
    return frames


def predict(pin):
    cfg = plan(pin)
    check(not (FIELD/'scores.json').exists(),'must freeze before field scoring')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    wide = read(FIELD/'predictions.json')
    files = read(trial.OUT/'lock.json')
    rows = {}
    for n in SLOTS:
        seq = rows[n] = {}
        check(list(wide[n])==list(KEYS[:len(wide[n])]),'field order')
        for key,shot in wide[n].items():
            pair = seq[key] = {}
            for kind in METHODS:
                arrays = image(n,key,kind,files)
                if arrays is None:
                    pair[kind] = None
                    continue
                start = perf_counter_ns()
                result = optics.observe(arrays,shot['measurement'])
                elapsed = (perf_counter_ns()-start)*1.e-6
                pair[kind] = dict(digest=camera.optics.fingerprint(arrays),wide=shot['digest'],
                                  result=result,ms=elapsed)
    check(plan(pin)==cfg and not (FIELD/'scores.json').exists(),'changed source')
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def witness(d,key,kind,i,raw,arrays,files,n):
    tag = key+'_'+kind
    q = d[tag]
    wide = d[key]
    initial,during = q['initial'],q['during']
    view = VIEWS[kind]
    check(q['key']==key and q['tick']==wide['instant']['tick'] and
          initial==q['final']==dict(during,lens=initial['lens']) and not q['stopped']
          and initial['pose']==wide['before']['head'] and initial['target']==wide['before']['target']
          and initial['stamp']==wide['instant']['stamp'] and initial['head']==wide['instant']['sensor']
          and abs(initial['near']-.002)<1.e-7 and abs(initial['far']-.30)<1.e-7 and
          paired.sensor.matches(initial['lens'],paired.sensor.REVIEW)
          and paired.sensor.matches(during['lens'],(*view[:2],np.deg2rad(view[2])))
          and q['entropy']==[d['seed'],353,i] and q['stream']==(1936 if kind=='native' else 1122)
          and q['wide']==raw['wide']==wide['digest'] and q['valid']==int(arrays[2].sum())
          and q['digest']==raw['digest']==camera.optics.fingerprint(arrays)
          and q['sha256']==files[n+'/'+tag+'.npz'] and
          q['clock']==camera.assess(True,q['clock']['ms']),'unmatched image receipt')
    return q['clock']['ms']


def reference(d,model,x,key,shot):
    q = model.pose(np.asarray(d['second_park']['q']))
    t = shot['tick']
    tip = q[:,3]
    pivot = tip+q[:,:3]@model.blade_local()[0][0]
    R,p = audit.base.framing.projection_context(d,key)[1:]
    points = (np.array([tip,pivot,x[t-1,5,11:13].mean(0)])-p)@R
    uv = np.array([optics.uv(a) for a in points])
    check(not shot['projection']['found'] or np.allclose(uv[:2],shot['projection']['projected_px'],atol=1.e-8,rtol=0.),
          'inconsistent joint projection')
    return uv,points[:,2]


def grade(measured,kind,ref,wide):
    item = measured['result']
    xy,z = ref
    err = {}
    for j,name in enumerate(optics.NAMES):
        if name in item:
            err[name] = float(np.linalg.norm(xy[j]-item[name])*z[j]*1000./optics.wide.FOCAL)
    view = wide['measurement']['view']
    blade = wide['measurement']['blade']
    check(not item['authority'],'unexpected controller authority')
    if not (view and blade):
        check(not item['clear'],'unconfirmed positive')
        return dict(error_mm=err,edge_px=None,foreground_px=None,required_px=None,
                    framed=False,accurate=False,confirmed=False)
    pad = (optics.wide.FOCAL+np.max(abs(xy[0]-optics.CENTER)))*optics.LIMIT/(
        z[0]-optics.wide.REACH_M-optics.LIMIT)
    # Reference uses a separate segment/bank extent, without the predicted pivot or refits.
    boxes = [np.asarray([lo,hi]) for lo,hi,_ in view['objects']]
    shape = VIEWS['window' if kind=='center' else kind][1::-1]
    bounds = np.vstack((xy,view['bank_bounds']))
    half = (np.asarray(shape[::-1])-1.)/2./optics.RATIO
    margin = float(np.min(half-abs(bounds-optics.CENTER)))
    gaps = [float(np.linalg.norm(np.maximum(0.,np.maximum(a-bounds.max(0),bounds.min(0)-b)))) for a,b in boxes]
    gap = min(gaps,default=None)
    framed = bool(margin>=pad and (gap is None or gap>pad+optics.wide.policy.CLEARANCE_PX))
    ok = len(err)==3 and max(err.values())<=optics.LIMIT*1000.
    return dict(error_mm=err,edge_px=margin,foreground_px=gap,required_px=float(pad),
                framed=framed,accurate=ok,confirmed=bool(item['clear'] and framed and ok))


def summarize(rows,reviews):
    check(list(rows)==list(reviews)==list(SLOTS),'missing trial')
    totals = {}
    for kind in METHODS:
        count = accurate = framed = positive = confirmed = false = timely = capture_timely = 0
        post = {}
        for n,seq in rows.items():
            audit_row = reviews[n]
            checks = audit_row['shots']
            check(list(seq)==list(checks)==list(KEYS[:len(seq)]) and
                  (not audit_row['verified'] or len(seq)==len(KEYS)),'lost observations')
            post[n] = False
            for key,pair in seq.items():
                check(list(pair)==list(checks[key])==list(METHODS),'missing view')
                pred = pair[kind]
                ref = checks[key][kind]
                if pred is None:
                    check(ref is None and not audit_row['verified'],'missing paired WORK')
                    continue
                r = pred['result']
                check(not r['authority'] and (not r['clear'] or
                      (r['reason']=='framed' and optics.clear(r['zone'],r['pad_px'])
                       and len(r['supports'])==5 and min(v['metal'] for v in r['supports'])>=40
                       and max(r['spread_mm'],r['tip_disagreement_mm'])<=2.)),'unverified optical output')
                good = ref['required_px'] is not None and set(ref['error_mm'])==set(optics.NAMES) and all(
                    0.<=x<=2. for x in ref['error_mm'].values())
                bound = ref['required_px'] is not None and optics.clear(ref,ref['required_px'])
                check(ref['accurate']==good and ref['framed']==bound and
                      ref['confirmed']==(good and bound and r['clear']) and
                      (ref['capture_ms'] is None if kind=='center' else ref['capture_ms']>=0.) and pred['ms']>=0.,'false credit')
                count += 1
                positive += int(r['clear'])
                confirmed += int(ref['confirmed'])
                false += int(r['clear'] and not ref['confirmed'])
                accurate += int(good)
                framed += int(bound)
                timely += int(pred['ms']<=200.)
                capture_timely += int(kind!='center' and ref['capture_ms']<=200.)
                if key==KEYS[-1]:
                    post[n] = ref['confirmed'] and audit_row['verified']
        both = all(post[n] for n in SLOTS[:2])
        totals[kind] = dict(samples=count,missing=3*len(SLOTS)-count,accurate=accurate,
            framed=framed,positive=positive,confirmed=confirmed,false_clear=false,
            capture_200_ms=capture_timely if kind!='center' else None,reader_200_ms=timely,post=post,
            screen=both and false==0)
    return dict(slots=len(rows),results=totals,verified=sum(r['verified'] for r in reviews.values()),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    def verify():
        start = read(OUT/'start.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and
              start==plan(start['source']) and not (OUT/'scores.json').exists(),'changed predictions')
        s = read(FIELD/'summary.json')
        check(s['lock']==start['source'] and s['physical']==start['physical'] and
              sha(FIELD/'scores.json')==s['scores'] and s['scorer']==sha(Path(audit.__file__)),
              'unverified parent')
        return sha(FIELD/'summary.json')
    prior = verify()
    rows = read(OUT/'predictions.json')['rows']
    wide = read(FIELD/'predictions.json')
    base = read(FIELD/'scores.json')
    files = read(trial.OUT/'lock.json')
    model = trial.first.reach.constants()[0]
    reviews = {}
    for n,seq in rows.items():
        folder = trial.OUT/n
        d = read(folder/'run.json')
        info = base[n]
        field = info['field']
        check(field['scenario']==trial.live.SCENARIOS[SLOTS.index(n)] and
              list(seq)==list(wide[n]) and len(seq)==len(field['shots']),'mixed field history')
        shots = {}
        reviews[n] = dict(verified=info['verified'],scenario=field['scenario'],shots=shots)
        if not seq:
            continue
        with np.load(folder/'support.npz',allow_pickle=False) as packet:
            x = packet['nodes']
        for i,(key,pair) in enumerate(seq.items()):
            shot = field['shots'][i]
            ref = reference(d,model,x,key,shot)
            result = shots[key] = {}
            for kind,item in pair.items():
                arrays = image(n,key,kind,files)
                if item is None:
                    check(arrays is None and not info['verified'],'incomplete pair')
                    result[kind] = None
                    continue
                if kind=='center':
                    check(pair['native'] is not None and item['wide']==pair['native']['wide'] and
                          camera.optics.fingerprint(arrays)==item['digest'],'different central pixels')
                    ms = None
                else:
                    ms = witness(d,key,kind,i,item,arrays,files,n)
                check(item['result']==optics.observe(arrays,wide[n][key]['measurement']),
                      'unreproducible optical estimate')
                result[kind] = dict(grade(item,kind,ref,wide[n][key]),capture_ms=ms)
    summary = summarize(rows,reviews)
    check(verify()==prior,'changed parent')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json'),parent=prior))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply optical seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
