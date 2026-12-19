"""Compare frozen command-to-image calibration curves on held-out series and a new stage."""
import argparse
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','vision','tests','learn','build')]
import phase4_global_change_audit as past
from phase4_global_change_audit import HOME,ROOT,DATA,read,sha,check,emit,lock,SLOTS
import phase4_shaft_transfer as eye
from phase4_stage_views import HD,WIDE,TICKS

ID = 'phase4_shaft_transfer_v1'
OUT = DATA/ID
LIVE = 'phase4_stage_views_v1'
NEW = DATA/LIVE/'fixture'
GROUPS = (*past.GROUPS,past.NEW)
FIT = ('phase4_bank_challenge_v1','phase4_split_view_v1','phase4_bank_stress_v1')
BALANCE = HOME/'phase4_stationary_balance_v1'
PROTO = ROOT/'config/task'/(LIVE+'.json')
PINS = ('7d23297ec1a6c74197752db01eb312c7c40e33b54b63bcb80c5d2cff1c6f97f6',
        'df742be4a5da3edde7b3a923b430ac83542e947b12e2899b5dc1c722d853bff8')


def protocol(group):
    return ROOT/'config/task'/(group+'.json')


def plan():
    check(sha(PROTO)=='a045ff725bef3f910af8a46977383459a01fee10147a8c25ff1722cf4ac3ae6b' and
          sha(BALANCE/'summary.json')=='f8bfc58c594b865934efaede57aa0537f2f320b56d1a11a6971a661c5ebdba48','changed study')
    paths = [Path(__file__),Path(eye.__file__),PROTO,ROOT/'scripts/vision/phase4_left_motion.py',
             ROOT/'scripts/task/phase4_stage_views.py',Path(past.__file__)]
    for group in FIT:
        p = protocol(group)
        folder = HOME/group
        check(sha(folder/'registration.json')==read(folder/'lock.json')['registration.json'] and
              sha(p)==read(folder/'registration.json')['acquisition_sources'][p.relative_to(ROOT).as_posix()],
              'unverified original command sequence')
        paths.append(p)
    for suffix,pin in zip(('', 'third'),PINS,strict=True):
        folder = DATA/past.ID/suffix
        check(sha(folder/'lock.json')==pin and read(folder/'lock.json')==lock(folder),'changed inputs')
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},fit=list(FIT),
        groups=list(GROUPS),live=LIVE,visual=list(PINS),previous=sha(BALANCE/'summary.json'),
        design='Exploratory comparison. Use only the signed program increments from three previous '
        'fixtures for calibration. Per-side texture and silhouette. Pool opposite directions, give '
        'every nonzero commanded distance equal weight, zero intercept. Compare raw, linear and '
        'monotone piecewise linear responses, individually and by agreement. For each historical '
        'series leave the entire series out, remove identical wide image pairs and deduplicate '
        'training pairs. Keep all 104 historical observations including incomplete sequences. '
        'Lock the new per-side predictions before the paired mechanical audit. Classify each tool '
        'at the original 0.12 mm band. Report incorrect quiet, false motion, reversals, unknowns '
        'and every endpoint. No live authority. Require correct sides throughout the new batch '
        'and no incorrect quiet on history for a positive screen. Never equate motion with grip.')


def command(cfg,index,tick):
    check(cfg['step_m']==-.00005 and cfg['ticks']==[353,354,366,374,382] and tick in cfg['ticks'][1:],
          'unregistered training time')
    tokens = cfg['orders'][index]
    check(len(tokens)==14 and all(type(v) is int and abs(v)<=2 for v in tokens),'changed signs')
    prefix = tokens[:(tick-354)//2]
    return [round((prefix.count(k)-prefix.count(-k))*.05,6) for k in (1,2)]


def inputs(measured):
    return {k:measured[k]['sides'] for k in eye.CHANNELS}


def histories():
    stored = {}
    for name in ('','third'):
        stored.update(read(DATA/past.ID/name/'predictions.json'))
    check(list(stored)==list(GROUPS),'different series')
    result = {}
    for g,cases in stored.items():
        result[g] = {}
        for name,row in cases.items():
            ids = row['images']
            check(not row['authority'] and len(ids)==1+2*len(row['ticks']),'unexpected pair')
            result[g][name] = [dict(tick=t,ids=[ids[2],ids[4+2*j]],values=inputs(v['results']))
                              for j,(t,v) in enumerate(zip(row['ticks'][1:],row['observations'],strict=True))]
    check(sum(len(frames) for group in result.values() for frames in group.values())==104,
          'different historical population')
    return result


def calibrate(data,group):
    omit = {tuple(x['ids']) for items in data[group].values() for x in items}
    train = {}
    for k in FIT:
        if k==group:
            continue
        cfg = read(protocol(k))
        for n,seq in data[k].items():
            for x in seq:
                ids = tuple(x['ids'])
                if ids in omit:
                    continue
                sample = (x['values'],command(cfg,SLOTS.index(n),x['tick']))
                check(train.setdefault(ids,sample)==sample,'conflicting control')
    models = {c:[eye.fit([(v[c][j],y[j]) for v,y in train.values()]) for j in (0,1)] for c in eye.CHANNELS}
    return dict(train=[k for k in FIT if k!=group],unique=len(train),models=models)


def apply(data,group):
    spec = calibrate(data,group)
    answers = {}
    for k,seq in data[group].items():
        answers[k] = [dict(tick=x['tick'],ids=x['ids'],**eye.estimate(x['values'],spec['models'])) for x in seq]
    return dict(spec=spec,answers=answers)


def start():
    spec = plan()
    check(not (NEW/'predictions.json').exists(),'late calibration')
    data = histories()
    answers = {k:apply(data,k) for k in GROUPS}
    check(plan()==spec,'different history')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    emit(OUT/'predictions.json',answers)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def fresh(pin):
    check(sha(NEW/'lock.json')==pin and read(NEW/'lock.json')==lock(NEW)
          and read(NEW/'start.json')['config']==read(PROTO) and read(OUT/'start.json')==plan()
          and read(OUT/'lock.json')==lock(OUT),'different sealed optics')
    return dict(visual=pin,prior=sha(OUT/'lock.json'),id=LIVE)


def predict(pin):
    spec = fresh(pin)
    check(not (NEW/'scores.json').exists(),'already graded')
    inputs_by_series = histories()
    new = inputs_by_series[LIVE] = {}
    for name,group in read(NEW/'predictions.json').items():
        rows = new[name] = []
        if group is None:
            continue
        for i,k in enumerate(HD[1:],1):
            v = group['frames'][k]['view']
            check(not v['authority'] and group['frames'][k]['wide']==v['images'][4],'unpaired image')
            rows.append(dict(ids=[v['images'][2],v['images'][4]],tick=TICKS[i],values=inputs(v['measurements'])))
    result = apply(inputs_by_series,LIVE)
    check(fresh(pin)==spec,'different optics')
    out = OUT/'paired'
    out.mkdir(exist_ok=False)
    emit(out/'start.json',spec)
    emit(out/'predictions.json',result)
    emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


def stats(rows):
    report = {}
    target = [v for x in rows for v in x['truth']]
    for method in eye.METHODS:
        modes = report[method] = {}
        for mode in (*eye.CHANNELS,'agreement'):
            values = [v for x in rows for v in x['methods'][method]['labels'][mode]]
            pairs = list(zip(target,values,strict=True))
            modes[mode] = dict(correct=sum(a==b for a,b in pairs),
                false_quiet=sum(a!='quiet' and b=='quiet' for a,b in pairs),
                false_motion=sum(a=='quiet' and b in ('inward','outward') for a,b in pairs),
                reversed=sum({a,b}=={'inward','outward'} for a,b in pairs),
                unknown=values.count(eye.UNKNOWN))
            check(sum(modes[mode].values())==len(target),'unaccounted class')
    return dict(n=len(target),moving=sum(v!='quiet' for v in target),results=report)


def summarize(rows):
    check(list(rows)==[*GROUPS,LIVE] and all(list(r)==list(SLOTS) for r in rows.values()),
          'missing series')
    for g,table in rows.items():
        for seq in table.values():
            check(all(not r['authority'] and r['truth']==[eye.direction(x) for x in r['actual']]
                      and len(set(r['ids']))==2 for r in seq),'unbound scoring')
            if g==LIVE:
                check(not seq or [r['tick'] for r in seq]==list(TICKS[1:]),'different schedule')
    groups = {g:stats([x for seq in table.values() for x in seq]) for g,table in rows.items()}
    old = stats([x for g in GROUPS for seq in rows[g].values() for x in seq])
    fresh = groups[LIVE]
    check(old['n']==208,'missing comparison')
    candidates = [m+'/'+k for m in eye.METHODS for k,v in fresh['results'][m].items()
                  if v['correct']==16 and old['results'][m][k]['false_quiet']==0]
    return dict(groups=groups,history=old,current=fresh,candidates=candidates,
                endpoints=stats([x[-1] for x in rows[LIVE].values() if x]),
                authority=False,independent_trials=0,qualification=False)


def score(pin,paired):
    f = OUT/'paired'
    spec = read(f/'start.json')
    check(sha(f/'lock.json')==pin and read(f/'lock.json')==lock(f) and spec==fresh(spec['visual'])
          and sha(NEW/'summary.json')==paired and read(NEW/'summary.json')['lock']==spec['visual']
          and read(NEW/'summary.json')['scores']==sha(NEW/'scores.json') and
          sha(BALANCE/'scores.json')==read(BALANCE/'summary.json')['scores'] and
          not (OUT/'scores.json').exists(),'unsealed grading')
    data = read(OUT/'predictions.json')
    data[LIVE] = read(f/'predictions.json')
    past_records = read(BALANCE/'scores.json')
    new = read(NEW/'scores.json')
    records = {}
    for g,group in data.items():
        cases = records[g] = {}
        for name,seq in group['answers'].items():
            real = (new[name].get('rows',[])[1:] if g==LIVE else past_records[g][name])
            measured = cases[name] = []
            for x,y in zip(seq,real,strict=True):
                images = y['images'] if g==LIVE else y['views']
                check(x['tick']==y['tick'] and x['ids'][1]==images[1] and len(y['arms'])==2,
                      'wrong exposure')
                measured.append(dict(x,actual=y['arms'],truth=[eye.direction(v) for v in y['arms']]))
    result = summarize(records)
    check(spec==fresh(spec['visual']) and lock(f)==read(f/'lock.json'),'changed evidence')
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(result,history_lock=spec['prior'],fresh=pin,paired=paired,
                                 scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score',nargs=2)
    opt = parser.parse_args()
    if opt.start:
        start()
    elif opt.predict:
        predict(opt.predict)
    else:
        score(*opt.score)
