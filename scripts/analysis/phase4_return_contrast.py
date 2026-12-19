"""Paired non-return negatives and incision contrast. No actuation or extra simulation."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
import run_phase4_side_return_v1 as exp
import phase4_side_response as response
import phase4_side_return_audit as audit
from run_phase4_side_return_v1 import HOME,DATA,ROOT,SLOTS,check,read,sha,emit,previous
from phase4_side_return_audit import reader,eye,trial
from phase4_parallax_screen import lock

ID = 'phase4_return_contrast_v1'
OUT = DATA/ID
PREVIOUS = 'dba89eed4d2d447e3e0243403943fb1078fa2e1bcb4843f7287c8b9c26c8ddd8'


def plan():
    check(sha(exp.SPEC)==exp.PIN and sha(HOME/response.ID/'summary.json')==PREVIOUS and
          sha(HOME/previous.ID/'field/summary.json')==read(exp.SPEC)['previous'],'changed fixture')
    modules = (exp,trial,reader,reader.original,eye,audit,response,response.aperture,response.aperture.direct,
               response.sensor,response.geometry)
    paths = [Path(__file__),exp.SPEC]+[Path(m.__file__) for m in modules]
    return dict(id=ID,source=exp.ID,negative=previous.ID,slots=list(SLOTS),old_response=PREVIOUS,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Use all four existing opposite-arm continuations as non-return controls for the new '
               'single-arm return sequence. Common first three exposures, distinct subsequent times. '
               'Require all four optical anchor triplets identical. On the old fixture, once both '
               'arms have moved, require abstention on both later images, no credited partial or '
               'returned state, and the correct initial side. No shuffled or resampled exposures. '
               'Separately apply the existing optical aperture reader to each new frame. Score '
               '28 directions for both lips vs actual arms, narrowing vs outer and vs central span. '
               'Keep the same 0.12 mm direction and 0.15 mm MAD gates. Report final home and '
               'halfway residuals separately. No use as a proxy unless all 28 classify correctly '
               'including quiet, missing and ambiguous cases. No safety or grip inference.')


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'wrong registration')
    roots = [previous.OUT,exp.OUT]
    physical = [sha(p/'lock.json') for p in roots]
    a,b = [read(p/'lock.json') for p in roots]
    records = {}
    for k in SLOTS:
        with patch.object(audit.source,'optical',trial.optical):
            negative = audit.source.one(previous.OUT/k,a)
        with patch.object(response,'PAIRS',reader.PAIRS):
            positive = response.optical(exp.OUT/k,b)
        records[k] = dict(negative=negative,positive=positive)
    check(spec==plan() and physical==[sha(p/'lock.json') for p in roots],'inputs changed')
    emit(OUT/'predictions.json',dict(physical=physical,records=records))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(k,obs,receipt,files):
    negative,positive = obs['negative'],obs['positive']
    old = read(HOME/previous.ID/'field/scores.json')[k]['field']
    current = receipt['field']
    ids = [v['digest'] for v in negative['images']]
    pos = [v['digest'] for v in positive['frames']]
    check(ids[:3]==pos[:3] and pos==current['ids'] and len(ids)==len(pos)==5
          and old['complete'] and current['confirmed'],'mismatched optical anchors')
    for p,q in zip(negative['pairs'][:6],old['pairs'],strict=True):
        check(all(p[key]==q[key] for key in ('i','j','result','missing')),'changed prior method')
        audit.audit_pair(q)
    labels = [reader.classify(ids[:i],[p for p in negative['pairs'] if p['j']<i]) for i in range(3,6)]
    check(labels==negative['assessments'] and labels[0]==current['replayed'][0],'changed first decision')
    with patch.multiple(response,exp=exp,TICKS=trial.TICKS):
        results = response.assess(k,positive,receipt,files)
    return dict(labels=labels,common=ids[:3],reading=results)


def summarize(rows):
    check(list(rows)==list(SLOTS),'changed development cohort')
    initial = rejected = false_partial = false_return = 0
    readings = []
    for index,r in enumerate(rows.values()):
        check(len(set(r['common']))==3 and len(r['labels'])==3
              and [(v['i'],v['j']) for v in r['reading']]==list(reader.PAIRS),'incomplete history')
        first = r['labels'][0]
        initial += int(first['side']==eye.SIDES[trial.ORDERS[index][0]] and first['state']=='displaced')
        for v in r['labels'][1:]:
            false_partial += int(v['state']=='partial')
            false_return += int(v['state']=='returned')
            rejected += int(v==dict(side=None,state=reader.UNKNOWN,progress=None))
        for p in r['reading']:
            check(response.labels(p['delta'])==dict(arms=p['arms'],narrow=p['narrow']) and
                  p['expected']==[eye.direction(v) for v in p['tcp_mm']],'changed direction')
            readings.append(p)
    all_pairs = response.group(readings)
    eligible = [key for key in ('gap','outer') if all_pairs[key]['correct']==28]
    if all_pairs['sides']==28:
        eligible.append('sides')
    by_pair = {str(i)+'-'+str(j):response.group([p for p in readings if (p['i'],p['j'])==(i,j)])
               for i,j in reader.PAIRS}
    return dict(slots=4,initial=initial,rejected=rejected,negative_count=8,
        false_partial=false_partial,false_return=false_return,negative_passed=initial==4 and rejected==8,
        overall=all_pairs,by_pair=by_pair,eligible=eligible,authority=False,qualification=False,new_trials=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and not (OUT/'scores.json').exists(),'unsealed observations')
    pred = read(OUT/'predictions.json')
    src = HOME/exp.ID
    report = read(src/'field/summary.json')
    check(sha(src/'field/summary.json')==sha(exp.OUT/'field/summary.json') and
          report['physical']==sha(exp.OUT/'lock.json')==sha(src/'lock.json') and
          report['scores']==sha(src/'field/scores.json') and report['verified']==4 and
          pred['physical']==[sha(HOME/m.ID/'lock.json') for m in (previous,exp)] and
          sha(previous.OUT/'lock.json')==pred['physical'][0] and list(pred['records'])==list(SLOTS),
          'changed evidence')
    files = read(src/'lock.json')
    receipt = read(src/'field/scores.json')
    rows = {k:assess(k,pred['records'][k],receipt[k],files) for k in SLOTS}
    result = summarize(rows)
    check(all(report['methods'][m]['joint']==result['overall']['shaft'][m] for m in eye.METHODS),
          'changed primary directions')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json'),
        parent=sha(src/'field/summary.json'),physical=pred['physical']))
    print(result['overall'],result['rejected'],result['eligible'],flush=True)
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
