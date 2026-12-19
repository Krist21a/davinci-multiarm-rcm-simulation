"""Retrospective, no-authority test of a motion-conditioned separation interval."""
import argparse
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_approach_interval_reader as eye
import phase4_global_uncertainty_audit as history
from phase4_global_uncertainty_audit import HOME,DATA,ROOT,read,sha,check,emit,lock,SLOTS,CLASSES

ID = 'phase4_approach_interval_v1'
OUT = DATA/ID
CONTROL = 'phase4_open_registered_v1'
NEW = 'phase4_right_reserve_v3'
PINS = {CONTROL:'00b3d3fbc6838c13730af1b420e7e9b3d94eeee0d25e276d5ec00a321cfee9ab',
        NEW:'581ea59a8a1f3350c18c463cbaa730c5ed9d602ff2d0493bc6b62dc2aa340e39'}
PRIMARY = eye.interval.PRIMARY


def plan():
    cfg = ROOT/'config/task'/(NEW+'.json')
    check(sha(cfg)=='c8930e4160f13e6daa3bf750d70c9d1634fe7a651d126308bc1dd874c4e49838' and history.plan()['parent']==history.PIN,
          'wrong historical controls')
    for series,pin in PINS.items():
        p = HOME/series/'dual'
        check(sha(p/'summary.json')==pin==sha(DATA/series/'dual/summary.json')
              and sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(DATA/series/'dual/scores.json')
              and sha(p/'lock.json')==read(p/'summary.json')['lock'],'unsealed observations')
    paths = [Path(__file__),Path(eye.__file__),Path(eye.interval.__file__),Path(history.__file__),
             ROOT/'scripts/vision/phase4_left_motion.py',cfg]
    return dict(id=ID,legacy=history.PIN,controls=PINS,calibration=read(cfg)['calibration'],
        radii=read(cfg)['radii'],inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Retrospective after observing both failures. Compare the frozen gate, direct agreement '
        'and a purely diagnostic interval conditioned on a previous unambiguous inward observation and '
        'all three readings decreasing. Fit maximum absolute primary error on all such transitions in '
        'the original calibration cohorts. Exclude the held series, repeated material histories and '
        'identical paired inputs. Recompute training radii without the held series for the conditional '
        'fit. Only shadow currently unresolved direct quiet readings. Retain the frozen gate as reference. '
        'Evaluate all eight historical series, the paired control and new study. Count new false quiet '
        'and missed intervals, deduplicate histories, and report local vetoes separately. No motion or '
        'reclassification in the controller. No claim of independent validation or guaranteed coverage.')


def cohorts():
    data = {}
    for series,batch in read(history.PARENT/'scores.json').items():
        data[series] = {}
        for name,case in batch.items():
            data[series][name] = [dict(tick=x['tick'],geometry=x['history'],truth=x['relative']['full'],
                images=case['images'][:3]+case['images'][3+2*j:5+2*j],
                measured={m:x['results'][m]['mm'] for m in eye.interval.SOURCES},local=None)
                for j,x in enumerate(case['frames'])]
    for series in PINS:
        batch = read(HOME/series/'dual/scores.json')
        data[series] = {name:[dict(tick=x['tick'],geometry=x['geometry'],truth=x['relative']['full'],
              images=item['first']+x['images'],measured=x['estimates'],local=x['local'])
              for x in item['rows'] if 'accepted' in x] for name,item in batch.items()}
    check(all(list(batch)==list(SLOTS) for batch in data.values()),'missing slots')
    return data


def stream(batch):
    for name,seq in batch.items():
        previous = None
        for x in seq:
            check(len(set(x['images']))==len(x['images'])==5 and
                  (previous is None or x['tick']>previous['tick']),'missing or stale optical pair')
            yield name,previous,x
            previous = x


def fit(data,series,cfg):
    train = [k for k in cfg['calibration'] if k!=series]
    geometry = {x['geometry'] for _,_,x in stream(data[series])}
    images = {tuple(x['images']) for _,_,x in stream(data[series])}
    def allowed(x):
        return x['geometry'] not in geometry and tuple(x['images']) not in images
    samples = [(k,p,x) for k in train for _,p,x in stream(data[k]) if allowed(x)]
    def error(x,m):
        return abs(x['measured'][m]-x['truth']['mm'])
    radii = {m:max(error(x,m) for _,_,x in samples if x['measured'][m] is not None)
             for m in eye.interval.SOURCES}
    used = [(k,x) for k,p,x in samples if p and allowed(p) and
            eye.approaching(p['measured'],x['measured'],radii)]
    groups = sorted({k for k,_ in used})
    radius = max(error(x,PRIMARY) for _,x in used) if len(groups)>=2 else None
    return dict(groups=groups,n=len(used),unique=len({x['geometry'] for _,x in used}),
                radii=radii,radius=radius)


def predict(data,cfg):
    table = {}
    for series,batch in data.items():
        fit_result = fit(data,series,cfg)
        frames = {k:[] for k in SLOTS}
        for name,p,x in stream(batch):
            v = eye.classify(p and p['measured'],x['measured'],cfg['radii'],fit_result['radius'])
            frames[name].append(dict(v,tick=x['tick'],images=x['images']))
        table[series] = dict(fit=fit_result,frames=frames)
    return table


def grade(data,forecast):
    samples = []
    for series,batch in data.items():
        for name,seq in batch.items():
            for x,p in zip(seq,forecast[series]['frames'][name],strict=True):
                truth = x['truth']
                check(p['images']==x['images'] and p['tick']==x['tick'] and not p['authority'],
                      'different observation')
                label = CLASSES[truth['action']]
                test = p['bound']
                direct = p['direct'] and p['original']=='unresolved'
                check(not p['changed'] or direct and p['returning'] and test['state']=='quiet',
                      'unsupported shadow')
                samples.append(dict(series=series,slot=name,tick=p['tick'],geometry=x['geometry'],
                    local=x['local'],primary=x['measured'][PRIMARY],actual=truth['mm'],label=label,
                    original=p['original'],agreement=bool(direct),changed=p['changed'],shadow=p['shadow'],
                    returning=p['returning'],bounds=test and test['bounds'],
                    missed=bool(test and not test['bounds'][0]<=truth['mm']<=test['bounds'][1])))
    return samples


def summarize(samples):
    def counts(rows):
        return dict(n=len(rows),unique=len({r['geometry'] for r in rows}),
                    unresolved=sum(r['original']=='unresolved' for r in rows),
                    agreement=sum(r['agreement'] for r in rows),
                    false_agreement=sum(r['agreement'] and r['label']!='quiet' for r in rows),
                    added=sum(r['changed'] for r in rows),
                    unique_added=len({r['geometry'] for r in rows if r['changed']}),
                    false_added=sum(r['changed'] and r['label']!='quiet' for r in rows),
                    missed=sum(r['missed'] for r in rows),
                    local_normal=sum(r['changed'] and r['local']=='in_band' for r in rows))
    by_group = {k:counts([x for x in samples if x['series']==k]) for k in dict.fromkeys(r['series'] for r in samples)}
    check(list(by_group)[-2:]==list(PINS) and all(r['shadow']==('quiet' if r['changed'] else r['original'])
          and (not r['changed'] or r['bounds'] and r['returning'] and r['agreement']
               and r['original']=='unresolved' and -.12<=r['bounds'][0]<=r['bounds'][1]<=.12)
          for r in samples),'changed shadow label')
    return dict(groups=by_group,total=counts(samples),authority=False,qualification=False,independent_trials=0)


def run(pin):
    cfg,data = plan(),cohorts()
    predictions = predict(data,cfg)
    if not pin:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
        emit(OUT/'predictions.json',predictions)
        emit(OUT/'lock.json',lock(OUT))
        print('seal',sha(OUT/'lock.json'),flush=True)
        return
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
          and predictions==read(OUT/'predictions.json') and not (OUT/'scores.json').exists(),'changed forecasts')
    rows = grade(data,predictions)
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary['total'],summary['groups'][NEW],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    run(parser.parse_args().score)
