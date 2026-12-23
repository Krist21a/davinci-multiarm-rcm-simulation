"""Displacement-field disagreement as a negative control for the new contour measurement."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_centre_bounds as eye
import phase4_right_profile_audit as profile
from phase4_right_profile_audit import ROOT,HOME,DATA,trial,read,sha,check,emit,lock,archive

ID = 'phase4_centre_bounds_v1'
OUT = DATA/ID
PIN = 'e36818234c12482878aff22d7e88e9f1a0e3fc60b80c4de125c954d28f0f1d61'


def plan():
    p = profile.OUT
    check(sha(p/'start.json')==PIN and read(p/'start.json')==dict(profile.plan(),scale=profile.calibrate()),
          'different calibration')
    sources = dict(profile.plan()['inputs'])
    for f in (Path(__file__),Path(eye.__file__),ROOT/'scripts/vision/phase4_transverse_observer.py'):
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
    return dict(id=ID,source=PIN,inputs=sources,methods=list(eye.MODES),authority=False,qualification=False,
                independent_trials=0,design='After seeing the first V4 refusal at 478, before physics grading '
                'or evaluating the right contour data. Compare simultaneous jaw readings directly, a '
                'uniformly contracting strip, and two half-strips with fixed centre. Use both native '
                'left patches and all four calibrated right contours. Each estimate must agree for all '
                'combinations and all three widths. Require positive motion on both sides for contraction. '
                'For the joint normal test also require both instrument readings normal. Score against '
                'three actual spans relative to loading; the optical zero is the second park. '
                'Never fuse with a contrary measurement, confirm recovery or override a veto. '
                'Count images, distinct material states, wrong signs, dropped true cases and the new '
                'V4 pair. Retain a contraction hypothesis for further independent testing only with '
                'zero false contraction and at least one new correct V4 case beyond separate readings. '
                'Any false normal disqualifies a normal hypothesis.')


def register(pin):
    check(pin==PIN and not (profile.OUT/'predictions.json').exists(),'late protocol')
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    print('seal',sha(OUT/'start.json'),flush=True)


def left_inputs():
    values = {}
    def put(g,n,t,x):
        key = g,n,t
        check(key not in values and not x['authority'],'repeated observation')
        values[key] = x
    for r in read(DATA/archive.ID/'predictions.json')['records']:
        if len(r['images'])==5:
            put(r['group'],r['slot'],r['tick'],r['native'])
    for r in read(DATA/'phase4_inward_transfer_v2/predictions.json')['records']:
        for s in r['occurrences']:
            put(s['group'],s['slot'],s['tick'],r['native'])
    for n,o in read(trial.REPORT/'predictions.json').items():
        if not o:
            continue
        p,f,d = profile.keys(trial.ID,n)
        def surface(key,h):
            pixels,digest = archive.teeth.history.prior.frame(p,f,key)
            check(h==digest==d[key]['digest'],'different image')
            return archive.reader.native.surface((*pixels,pixels[1]>0.))
        first = surface('second_park',o['images'][1])
        axis = d['observations']['arrival']['call']['result']['u']
        for i,item in enumerate(o['observations']):
            k = 'recovery_'+str(i)
            patch = surface(k,item['images'][1])
            put(trial.ID,n,d[k]['steps'],archive.reader.native.measure(first,patch,axis))
    return values


def prediction(r,left):
    check(left['mm']==r['left'] and not r['result']['authority'],'unrelated estimate')
    a = None if left['mm'] is None else [left['patches'][k]['mm'] for k in ('joint','teeth')]
    b = r['result']['parts'] if r['result']['mm'] is not None else None
    check(a is None or sum(a)*.5==r['left'],'wrong jaw patches')
    return dict(left=a,right=b,estimate=eye.predict(a,b))


def verify():
    p = profile.OUT
    check(plan()==read(OUT/'start.json') and lock(p)==read(p/'lock.json') and
          read(p/'predictions.json')['witness']==profile.verify(),'different source or protocol')
    return sha(p/'lock.json')


def predict(pin):
    check(verify()==pin and not (trial.REPORT/'scores.json').exists(),'late prediction')
    raw = left_inputs()
    seq = read(profile.OUT/'predictions.json')['rows']
    rows = [prediction(r,raw[r['group'],r['slot'],r['tick']]) for r in seq]
    check(verify()==pin and not (trial.REPORT/'scores.json').exists(),'lost isolation')
    emit(OUT/'predictions.json',dict(witness=pin,rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def count(seq):
    result = {}
    for name in eye.MODES:
        stats = result[name] = {}
        for key in (eye.PULL,eye.NORMAL):
            positives = [(p,t) for p,t in seq if p['votes'][name]==key]
            correct = [t for p,t in positives if t['labels']==[key]*3]
            errors = [t for p,t in positives if t['labels']!=[key]*3]
            stats[key] = dict(hit=len(correct),false=len(errors),states=len({x['state'] for x in correct}),
                wrong_states=len({x['state'] for x in errors}),miss=sum(
                t['labels']==[key]*3 for p,t in seq)-len(correct))
    return dict(n=len(seq),states=len({t['state'] for p,t in seq}),methods=result)


def summarize(data,source):
    groups = {g:[] for g in (*profile.GROUPS,'all')}
    for x,r,t in zip(data,source['rows'],source['truth'],strict=True):
        a,b = x['left'],x['right']
        check(x['estimate']==eye.predict(a,b) and
              (None if a is None else sum(a)*.5)==r['left'] and
              b==(r['result']['parts'] if r['result']['mm'] is not None else None),'changed vote')
        for g in ('all',r['cohort']):
            groups[g].append((x['estimate'],t))
    counts = {k:count(v) for k,v in groups.items()}
    joint = counts['all']['methods']['both']
    extra = sum(p['votes']['both']==eye.PULL and p['votes']['separate']!=eye.PULL and
                t['labels']==[eye.PULL]*3 for p,t in groups['v4_new'])
    return dict(results=counts,extra=extra,investigate_pull=bool(extra and not joint[eye.PULL]['false']),
                false_normal=joint[eye.NORMAL]['false'],authority=False,qualification=False,independent_trials=0)


def score(pin):
    p = HOME/profile.ID
    raw = read(OUT/'predictions.json')
    s = read(p/'summary.json')
    def validate():
        check(verify()==raw['witness']==s['lock'] and pin==sha(OUT/'lock.json') and
              lock(OUT)==read(OUT/'lock.json') and sha(p/'summary.json')==sha(profile.OUT/'summary.json')
              and sha(p/'scores.json')==s['scores']==sha(profile.OUT/'scores.json')
              and not (OUT/'scores.json').exists(),'unverified input')
    validate()
    result = summarize(raw['rows'],read(p/'scores.json'))
    validate()
    emit(OUT/'scores.json',raw)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json'),verification=sha(p/'summary.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    modes = {'--register':register,'--predict':predict,'--score':score}
    check(len(sys.argv)==3 and sys.argv[1] in modes,'expected input seal')
    modes[sys.argv[1]](sys.argv[2])
