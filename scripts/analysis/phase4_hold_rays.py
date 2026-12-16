"""Same fixed camera-ray transform for HOLD approach and full first-shot READ histories."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import phase4_hold_drift as previous
from phase4_hold_drift import tracking,ROOT,live,read,sha,emit,audit,channel,TAGS,color,check
import phase4_native_rays as camera

ID = 'phase4_hold_rays_v1'
OUT = live.DATA/ID
HOME = live.HOME/previous.ID
PIN = 'beb88f7bd89fe160d27547696a106d15320c751cd9be321771a71b7134d32e79'
reader = color.base
SETTINGS = camera.ANGLES


def registration():
    plan = previous.registration()
    summary = read(HOME/'summary.json')
    lock = read(HOME/'lock.json')
    check(sha(HOME/'summary.json')==PIN==sha(previous.OUT/'summary.json')
          and summary['lock']==sha(HOME/'lock.json') and summary['scores']==sha(HOME/'scores.json')
          and lock['start']==sha(HOME/'start.json') and read(HOME/'start.json')==plan
          and all(sha(previous.OUT/f)==v for f,v in lock['files'].items())
          and summary['near']['disagree']==64 and summary['near']['closer']['flow']==64
          and abs(reader.host.K[2]-camera.F)<1.e-8 and reader.host.K[3]==.30,'changed observations')
    native = reader.registration()
    sources = dict(native['sources'],**plan['sources'])
    files = [Path(__file__),Path(previous.__file__),Path(camera.__file__),
             *(HOME/k for k in ('summary.json','start.json','lock.json','scores.json'))]
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,previous=PIN,settings=SETTINGS,hold=live.SLOTS,
                roles=list(TAGS),review=reader.rig.NAMES,hold_lock=plan['motion'],review_lock=native['inputs'],
                design='Diagnostic only on known histories. Direct native zero control. Test all previous '
                       '31 roll settings and all 24 nonzero centre offsets in [-2,2] pixels per axis '
                       'without roll. Each setting is fixed for every HOLD and READ exposure. Rotate '
                       'only the basis of the central 512 crop at the original centre of projection. '
                       'Select the nearest measured 70 degree pixel, rotate its noisy axial Z to match, '
                       'preserve invalids and original 300 mm far limit. No texture, masks, translation, '
                       'inferred depth or narrow pixels. Geometry-only maps computed before the clock. '
                       'Same frozen native workers. HOLD does not commit any references and records all '
                       'stops, no credit beyond the first failure. READ stops immediately at first refusal. '
                       'No actuator, new family, online claim or change of camera mount. A virtual '
                       'approximation cannot demonstrate that a fresh render or physical view works.',
                gates='Reproduce all 28 native measurements and 8 first refusals. For each fixed map '
                      'require 4/4 arrival references and 24/24 in-band follow-ups and unchanged width, '
                      'visibility, flow and time limits. Include mapping, transmission and decoding. '
                      'Keep separate from previous acquisition clocks. Also require the full READ '
                      'sequence on all eight paired histories: '+native['gates'])


def hold(ask,frames,lens):
    rows = {}
    first = None
    for tag in TAGS:
        meta,source = frames[tag]
        start = perf_counter_ns()
        pixels = lens.crop(source)
        digest = reader.optics.fingerprint(pixels)
        if first is None:
            first = pixels
        result = ask(camera.F,[first,pixels])
        rows[tag] = dict(result,ms=(perf_counter_ns()-start)*1.e-6,
                         meta=dict(stamp=meta['stamp'],source=meta['sha256'],digest=digest))
    return rows


def acquire():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    batch = read(live.OUT/'registration.json')
    files = {}
    lenses = [camera.Rays.build(s) for s in SETTINGS]
    def save(role,name,results):
        path = OUT/(role+'_'+name+'.json')
        emit(path,results)
        files[path.name] = sha(path)
        print('sealed',role,name,flush=True)
    with channel(reader.ADAPTER.v.optical.PY,tracking.WORKER) as ask:
        for name in live.SLOTS:
            frames = audit.images(live,name,batch)
            save('hold',name,[hold(ask,frames,lens) for lens in lenses])
    models,selection = reader.host.parameters()
    with reader.ADAPTER.run.__globals__['channel']() as pipe:
        for name,inputs in reader.frames():
            save('read',name,[reader.series(pipe,lens if i else None,inputs,models,selection)
                              for i,lens in enumerate(lenses)])
    check(registration()==plan,'changed registration')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('seal',sha(OUT/'lock.json'),flush=True)


def hold_score(groups):
    check(list(groups)==live.SLOTS,'missing HOLD history')
    scored = [tracking.assess(rows) for rows in groups.values()]
    counts = [sum(r[t]['action']=='in_band' for r in scored) for t in TAGS]
    continuing = [sum(r[t]['continuing'] for r in scored) for t in TAGS]
    durations = [s['ms'] for r in scored for s in r.values()]
    near = [r[t] for r in scored for t in previous.NEAR]
    return dict(counts=counts,continuing=continuing,near=sum(counts[2:6]),
                near_actions=dict(Counter(s['action'] for s in near)),
                consistent_14=sum(s['flow']['surviving']['agreement'][2] for s in near),
                late=sum(t>200. for t in durations),worst_ms=max(durations),passed=continuing==[4]*7)


def verify_hold(name,items,frames,lenses):
    control = read(tracking.OUT/(name+'.json'))[0]
    for data,lens in zip(items,lenses,strict=True):
        for tag,event in data.items():
            meta,source = frames[tag]
            check(event['meta']==dict(stamp=meta['stamp'],source=meta['sha256'],
                  digest=reader.optics.fingerprint(lens.crop(source))),'wrong HOLD pixels')
    for tag,r in items[0].items():
        check(all(r[k]==control[tag][k] for k in ('measurement','flow','meta')),'control did not reproduce')


def verify_review(items,inputs,lenses):
    initial = items[0][0]
    check(len(items[0])==1 and initial['row']['action']=='UNKNOWN'
          and initial['row']['reason']=='no_aperture' and not initial['accepted'],'wrong native READ')
    for i,(sequence,lens) in enumerate(zip(items,lenses,strict=True)):
        for event,frame in zip(sequence,inputs):
            wide = frame[3]
            check(event['digest']==reader.optics.fingerprint(lens.sample(wide) if i else wide)
                  and event['stamp']==frame[5].stamp and event['narrow']==frame[6],'unpaired READ')


def summarize(scores):
    check([v['setting'] for v in scores]==SETTINGS,'incomplete angle list')
    a,b = ([s[k] for s in scores] for k in ('hold','read'))
    return dict(hold_eligible=[s['setting'] for s in scores if s['hold']['passed']],
                read_eligible=[s['setting'] for s in scores if s['read']['passed']],
                both=[s['setting'] for s in scores if s['hold']['passed'] and s['read']['passed']],
                best_hold=[max(v['continuing'][i] for v in a) for i in range(len(TAGS))],
                best_near=max(v['near'] for v in a),best_agreement=max(v['consistent_14'] for v in a),
                best_read={k:max(v[k] for v in b) for k in ('refs','below','accurate','reached','clean')},
                worst_ms=max(max(v['worst_ms'] for v in a),max(v['max_ms'] for v in b)),
                late=sum(v['late'] for v in a+b),hold_calls=28*len(scores),read_calls=sum(v['calls'] for v in b),
                authority=False,qualification=False,new_families=0,online=False)


def score(pin):
    lock = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
          and registration()==read(OUT/'start.json') and len(lock['files'])==12
          and all(sha(OUT/k)==v for k,v in lock['files'].items()),'invalid observations')
    batch = read(live.OUT/'registration.json')
    lenses = [camera.Rays.build(s) for s in SETTINGS]
    runs = {n:read(OUT/('hold_'+n+'.json')) for n in live.SLOTS}
    for name,items in runs.items():
        verify_hold(name,items,audit.images(live,name,batch),lenses)
    trials = {n:read(OUT/('read_'+n+'.json')) for n in reader.rig.NAMES}
    for name,inputs in reader.frames():
        verify_review(trials[name],inputs,lenses)
    labels = read(reader.entry.INPUT/'scores.json')
    actual = {n:{(8,8,9):'PARTIAL',(9,9,9):'FULL'}[tuple(labels[n]['reviews'][-1]['state'])] for n in trials}
    scores = [dict(setting=setting,hold=hold_score({n:d[i] for n,d in runs.items()}),
                   read=reader.evaluate({n:d[i] for n,d in trials.items()},actual))
              for i,setting in enumerate(SETTINGS)]
    summary = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    args = cli.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
