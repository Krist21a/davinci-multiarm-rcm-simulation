"""Post hoc replay of normalized optical progress. Preserve the failed live screen."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
import phase4_return_contrast as contrast
import phase4_return_fraction as observer
from phase4_return_contrast import exp,previous,trial,reader,audit,eye,lock,check,sha,read,emit,ROOT,HOME,DATA,SLOTS

ID = 'phase4_return_fraction_v1'
OUT = DATA/ID
SOURCE = 'b83e140e890fdd8e5af149d8d1d46ce2daad1d3d0ddd73e232bac716d86f9c69'
CONTROL = 'cf3c7713b86ff06edba1d9bbb83b1219bdf958ae0f0499185aa152502fb53c19'
SEQUENCES = ((0,1,2,3),(0,1,2,3,4),(0,1,2,4))
METHODS = ('original',*observer.METHODS)


def plan():
    check(sha(HOME/exp.ID/'field/summary.json')==SOURCE and sha(HOME/contrast.ID/'summary.json')==CONTROL
          and sha(contrast.OUT/'lock.json')==read(HOME/contrast.ID/'summary.json')['lock']
          and read(contrast.OUT/'lock.json')==lock(contrast.OUT),'changed controls')
    paths = [Path(m.__file__) for m in (observer,eye,reader,reader.original,audit,contrast)]+[Path(__file__)]
    return dict(id=ID,post_hoc=True,source=SOURCE,control=CONTROL,slots=list(SLOTS),methods=list(METHODS),
        sequences=[list(v) for v in SEQUENCES],inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='After seeing the two missed intermediate states, replay two nonmetric methods. '
               'Keep the original optical side, initial motion, opposite-side veto, finite anchor '
               'comparisons, strict quarter-width categories and 0.12 mm end-state gates. '
               'Compare signed distance ratios to projection of the current image onto the '
               'home minus displaced image, for both binary silhouette and unit-normalized '
               'common interior intensity. No offset or fitted coefficient. Require both cues. '
               'At each shutter use only evidence up to that shutter. Also omit the penultimate '
               'frame without changing chronology so an early return or a moving opposite arm '
               'can occur at index 3. Require identical last decisions with and without the '
               'intermediate image, 4 partial, 4 returned, 8 rejected alternative continuations '
               'and no premature return. Never count omissions as extra trials or change the '
               'recorded score, estimate slip, or authorize movement.')


def select(ids,pairs,features,seq):
    check(tuple(seq) in SEQUENCES,'invalid comparison')
    table = {(p['i'],p['j']):p['result'] for p in pairs}
    sub = [dict(i=i,j=j,result=table[seq[i],seq[j]]) for i,j in reader.PAIRS if j<len(seq)]
    return observer.assess([ids[i] for i in seq],sub,[features[i] for i in seq])


def observe(module,slot,raw,files):
    pixels = [audit.replay.load(module.OUT/slot,files,k) for k in trial.KEYS]
    ids = [audit.camera.optics.fingerprint(p) for p in pixels]
    check(ids==[v['digest'] for v in raw['images']] and len(raw['pairs'])==7,'unbound observations')
    features = [eye.components(p) for p in pixels]
    rows = [select(ids,raw['pairs'],features,seq) for seq in SEQUENCES]
    check([r['original'] for r in rows[:2]]==raw['assessments'][1:],'changed comparison')
    return dict(ids=ids,rows=rows)


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'wrong registration')
    path = exp.OUT/'field'
    check(read(path/'lock.json')==audit.replay.lock(path)
          and sha(path/'lock.json')==read(HOME/exp.ID/'field/summary.json')['lock'],'changed images')
    main = read(path/'predictions.json')
    other = read(contrast.OUT/'predictions.json')
    records = {}
    for m in (exp,previous):
        check(sha(m.OUT/'lock.json')==sha(HOME/m.ID/'lock.json'),'changed source')
        files = read(m.OUT/'lock.json')
        records[m.ID] = {k:observe(m,k,main[k] if m==exp else other['records'][k]['negative'],files)
                         for k in SLOTS}
    check(spec==plan(),'changed plan')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(records):
    check(list(records)==[exp.ID,previous.ID] and all(list(v)==list(SLOTS) for v in records.values()),
          'missing branches')
    for k in SLOTS:
        a,b = [records[m.ID][k] for m in (exp,previous)]
        check(a['ids'][:3]==b['ids'][:3] and len(set(a['ids']+b['ids']))==7
              and len(a['rows'])==len(b['rows'])==3,'unpaired branches')
    result = {}
    for method in METHODS:
        def label(row):
            return row['original']['state'] if method=='original' else row['labels'][method]
        partial = returned = rejected = premature = invariant = 0
        for i,k in enumerate(SLOTS):
            a,b = [records[m.ID][k]['rows'] for m in (exp,previous)]
            side = eye.SIDES[trial.ORDERS[i][0]]
            partial += int(label(a[0])=='partial' and a[0]['original']['side']==side)
            returned += int(label(a[1])=='returned' and a[1]['original']['side']==side)
            rejected += sum(label(v)==reader.UNKNOWN for v in b[:2])
            premature += sum(label(v)=='returned' for v in (a[0],*b))
            invariant += sum(label(v[1])==label(v[2]) and
                             v[1]['original']['side']==v[2]['original']['side'] for v in (a,b))
        result[method] = dict(partial=partial,returned=returned,rejected=rejected,premature=premature,
            invariant=invariant,retain_for_testing=partial==returned==4 and rejected==invariant==8 and not premature)
    return dict(methods=result,post_hoc=True,new_trials=0,authority=False,qualification=False)


def score(pin):
    check(read(OUT/'start.json')==plan() and sha(OUT/'lock.json')==pin and
          read(OUT/'lock.json')==lock(OUT) and not (OUT/'scores.json').exists(),'unsealed comparison')
    records = read(OUT/'predictions.json')
    check(read(HOME/exp.ID/'field/summary.json')['verified']==4 and
          read(HOME/contrast.ID/'summary.json')['negative_passed'],'missing physical comparison')
    report = summarize(records)
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['methods'],flush=True)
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
