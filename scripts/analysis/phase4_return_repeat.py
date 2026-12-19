"""Can image registration distinguish a residual signal from another outward excursion?"""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_lip_transfer as previous
from phase4_lip_transfer import HOME,ROOT,DATA,read,sha,emit,lock,check,task,audit,observer,SLOTS
import run_phase4_return_feedback_v2 as trial

ID = 'phase4_return_repeat_v1'
OUT = DATA/ID
PARENTS = {previous.ID:'2cb97e362a72c24d6c1bd73882f7754e978ed64bec81dc2331e52d1daffb51ff',trial.ID:'faad783850ca4f43e83aba1dd966a894753182aac14c3d8f88439b70a2da7456',
           'phase4_stationary_peaks_v1':'4ad6fdca6527eb72312f86cf8d333a89b84e0ec58b69978f1de3b7383a5007d2'}
STAGE = 'phase4_stationary_peaks_v1'
TESTS = ('direction','cycle','readback','joint')
SIDES = ('left','right')
TOLERANCE_MM = .01


def plan():
    for k,pin in PARENTS.items():
        p = DATA/k/'fixture' if k==trial.ID else DATA/k
        q = HOME/p.relative_to(DATA)
        r = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(q/'summary.json') and
              sha(p/'scores.json')==r['scores']==sha(q/'scores.json')
              and sha(p/'lock.json')==r['lock'] and read(p/'lock.json')==lock(p),'changed input')
    files = dict(read(HOME/STAGE/'start.json')['physical'])
    for g in (*previous.PINS,trial.ID):
        files[g] = read(HOME/g/'fixture/summary.json')['physical']
    for k,pin in files.items():
        check(sha(DATA/k/'lock.json')==pin,'unbound poses')
    paths = [Path(__file__),*(Path(q.__file__) for q in (previous,audit,task,observer,task.eye,
             task.eye.peaks,task.eye.peaks.shaft,trial.reader,task.fixture))]
    return dict(id=ID,parents=PARENTS,locks=files,tests=list(TESTS),tolerance_mm=TOLERANCE_MM,
        inputs={q.relative_to(ROOT).as_posix():sha(q) for q in paths},
        authority=False,qualification=False,independent_trials=0,
        design='Passive diagnostic. Use the unchanged proposed sides in the dense plus lip contrast '
        'and paired second trial at all available middle and final exposures. Count repeated frames. '
        'Compare both outward signs alone, the smallest projected displacement exceeding the full '
        'round-trip pixel residual on both channels, both measured displacements exceeding the '
        'existing 0.01 mm actuator readback tolerance, and both requirements. A veto cancels the '
        'whole pair without reclassifying a grasper or permitting another action. Independently '
        'screen outward detection on all 32 earlier moving and stationary wide pairs with no HD '
        'gate. Count missed outward and false outward sides from sealed TCP motion only after '
        'predictions are frozen. These are empirical checks, not calibrated confidence intervals, '
        'certification of stationary tissue, or permission to retry.')


def passes(q,i,mode):
    check(i in (0,1) and mode in TESTS,'wrong side')
    if not q['observed']:
        return False
    for k in ('texture','outline'):
        value = q['channels'][k]
        lo,hi = value['span_px']
        cycle = value['cycle_px']
        mm = value['mm']
        check(np.isfinite([lo,hi,cycle,mm]).all() and lo<=hi and 0.<=cycle<=.75,'invalid interval')
        floor = cycle if mode in ('cycle','joint') else 0.
        if (lo if i==0 else -hi)<=floor or -mm<=(TOLERANCE_MM if mode in ('readback','joint') else 0.):
            return False
    return True


def evaluate(screen,request):
    check(not screen['authority'] and (request is None or len(request)==2),'wrong optical input')
    predictions = {}
    for k in TESTS:
        allowed = [passes(screen['sides'][s],i,k) for i,s in enumerate(SIDES)]
        if request is None:
            predictions[k] = allowed
        else:
            predictions[k] = request if all(not r or ok for r,ok in zip(request,allowed,strict=True)) else [False,False]
    check(request is None or predictions['direction']==request,'unsubstantiated original proposal')
    return predictions


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    output = []
    def append(g,n,ref,t,images,screen,request=None):
        output.append(dict(g=g,n=n,ref=ref,t=t,images=images,screen=screen,request=request,
                           predictions=evaluate(screen,request)))
    for g,group in read(previous.OUT/'predictions.json').items():
        for n,views in group.items():
            for tag,x in views.items():
                q = x['dense']
                append(g,n,463,469 if tag=='middle' else 475,q['images'],q['screen'],q['new']['return_sides'])
    for n,views in read(trial.REPORT/'predictions.json').items():
        for tag,q in views.items():
            append(trial.ID,n,463,469 if tag=='middle' else 475,q['images'],q['screen'],q['choice']['return_sides'])
    for g,group in read(DATA/STAGE/'predictions.json').items():
        for n,views in group.items():
            for q in views:
                screen = task.eye.peaks.screen(q['pairs'],np.asarray(q['axis']))
                check(screen['sides']==q['sides'],'different archived peaks')
                append(g,n,390 if g=='phase4_stage_views_v1' else 484,q['tick'],q['images'],screen)
    check(len(output)==52 and cfg==plan(),'different controls')
    emit(OUT/'predictions.json',output)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(q):
    root = DATA/q['g']
    files = read(root/'lock.json')
    path = root/q['n']
    with np.load(audit.source(path,files,'support.npz'),allow_pickle=False) as z:
        a,b = z['tcp'][np.array([q['ref'],q['t']])-1,:,:,3]
        mm = (1000.*((b-a)@z['u'])*[-1.,1.]).tolist()
    check(all(min(abs(v-x) for x in (-.15,-.075,0.,.075,.15))<=TOLERANCE_MM for v in mm),
          'unexpected motion')
    return dict(q,displacement=mm,outward=[v>TOLERANCE_MM for v in mm])


def metrics(rows):
    n = len(rows)
    tests = {}
    for k in TESTS:
        pairs = [(a,b) for q in rows for a,b in zip(q['outward'],q['predictions'][k],strict=True)]
        tests[k] = dict(actual=sum(a for a,b in pairs),missed=sum(a and not b for a,b in pairs),
             false=sum(b and not a for a,b in pairs),exact=sum(q['outward']==q['predictions'][k] for q in rows))
    return dict(n=n,views=len({tuple(q['images']) for q in rows}),tests=tests)


def summarize(rows,cfg):
    check(len(rows)==52 and cfg['tests']==list(TESTS),'wrong experiment')
    for q in rows:
        check(q['predictions']==evaluate(q['screen'],q['request']) and
              q['outward']==[v>TOLERANCE_MM for v in q['displacement']],'changed prediction or truth')
    support = [q for q in rows if q['request'] is not None]
    stage = [q for q in rows if q['request'] is None]
    end = [q for q in support if q['g']==trial.ID and q['t']==475]
    check((len(support),len(stage),len(end))==(20,32,4),'wrong subsets')
    return dict(support=metrics(support),stage=metrics(stage),end=metrics(end),authority=False,
                qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = [grade(q) for q in read(OUT/'predictions.json')]
    summary = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(cfg,sys.argv[2])
