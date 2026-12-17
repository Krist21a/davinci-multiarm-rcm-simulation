"""Localize the next diagonal on the two real parked WORK exposures after each first bite."""
from contextlib import nullcontext as source_context
from pathlib import Path
import sys

import numpy as np

import phase4_function_clock as history
from phase4_function_clock import HOME,DATA,ROOT,read,sha,check,emit,NAMES,source,recent,clock
import phase4_continuation_view as eye
from phase4_entry_surface_replay import archive,optics

ID = 'phase4_second_landmark_v1'
OUT = DATA/ID
BASE = HOME/history.ID
PIN = 'fc5ce163da7cdc69954d8a76c879eb91d6f983d5ae6d999de4cf1edddd8eea8d'
TAGS = ('post','park')
MISSING = dict(source.SHORT,**recent.SHORT)


def registration():
    summary = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==history.registration()
          and summary==dict(history.summarize(read(BASE/'scores.json')),scores=sha(BASE/'scores.json'),
                            start=sha(BASE/'start.json')) and summary['verified_bites']==46,
          'different first stroke histories')
    eye.work.calibration(list(archive.constants()))
    files = [Path(__file__),Path(history.__file__),Path(archive.__file__),Path(eye.__file__),
             Path(eye.work.__file__),Path(eye.window.__file__),Path(eye.work.bridge.__file__)]
    files.extend(ROOT/'scripts/vision'/('phase4_'+k+'.py') for k in
                 ('work_chart','work_chart_v2','work_chart_v3','plain_read','plain_work','optical_tip_v2',
                  'optical_tip'))
    for k in ('summary','scores','start'):
        file = BASE/(k+'.json')
        check(sha(file)==sha(history.OUT/file.name),'changed timing baseline')
        files.append(file)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                names=NAMES,missing=MISSING,
                design='Known development replay only. Use both original closed WORK frames from all 46 '
                       'histories with a real first bite. Preserve all 6 older interruptions. Independent '
                       'single-image camera calls receive measured pixels and locked calibration only. '
                       'Lock optical outputs first. For each pair require two closed measured landmarks '
                       'at prefix three, positions within 0.05 mm, both diagonal midpoint errors below '
                       '0.05 mm against the independent sheet and both below-target channels in agreement. '
                       'The surface target is the observed chart point plus 0.10 mm along the observed '
                       'axis. Use only the original post and park support samples as scoring references. '
                       'Require the original first-stroke and paired HOLD observations too. Compute both '
                       'functional and 200 ms counts, never use time or mechanical labels to infer a '
                       'location. No new simulation, movement, permission, qualification or retry.')


def image(name,tag):
    group,slot = name.split('/')
    root = DATA/name
    lock = read(HOME/group/'lock.json')
    path = root/(tag+'.npz')
    check(sha(path)==lock[slot+'/'+path.name] and sha(root/'run.json')==lock[slot+'/run.json'],'changed image')
    row = read(root/'run.json')[tag]
    index = TAGS.index(tag)
    check(row['steps']==248+index and row['stamp']==row['shutter']['stamp']
          and row['shutter']['serial']==11+index and row['jaws']==[0.,0.],'stale image')
    with np.load(path,allow_pickle=False) as record:
        check(record.files==['rgb','depth','valid'],'unregistered input')
        inputs = tuple(np.ascontiguousarray(record[k]) for k in record.files)
    check(row['digest']==optics.fingerprint(inputs) and np.array_equal(inputs[1]>0.,inputs[2]),'invalid capture')
    for part in inputs:
        part.flags.writeable = False
    return inputs


def smoke():
    registration()
    dims = eye.window.SHAPE
    inputs = np.zeros((*dims,3),np.uint8),np.zeros(dims,np.float32),np.zeros(dims,bool)
    for a in inputs:
        a.flags.writeable = False
    with eye.channel(*archive.constants()) as reader:
        reader.reset()
        out = eye.capture(reader,inputs)
        check(out['result']['landmark'] is None and not out['result']['bound'],'blank target')
    print('verified',ID,flush=True)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    with eye.channel(*archive.constants()) as reader:
        for name in NAMES:
            row = records[name] = {}
            if name in MISSING:
                continue
            for tag in TAGS:
                # Reset before every frame, even after a refusal. Never re-read an exposure.
                reader.reset()
                row[tag] = eye.capture(reader,image(name,tag))
    check(plan==registration(),'changed setup')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def target(item):
    mark,chart = item['landmark'],item['chart']
    if not (item['bound'] and item['jaw']=='closed' and mark and chart):
        return None
    check(mark==eye.work.chart.landmark(chart) and not mark['cross_checked'],'inconsistent target')
    if mark['prefix']!=3:
        return None
    v = np.asarray(chart['v'])
    centre = np.asarray(mark['point_m'])
    check(v.shape==centre.shape==(3,) and np.isfinite([v,centre]).all()
          and abs(np.linalg.norm(v)-1.)<1.e-6,'invalid target basis')
    return centre+.0001*v


def one(name,events,observed,held):
    check(list(events)==([] if name in MISSING else list(TAGS)),'missing or added exposure')
    if not events:
        check(not observed['closures'],'unrecorded first bite')
        return None
    group,slot = name.split('/')
    pose = source.sensor.validate_camera(read(HOME/group/'registration.json')['station'])
    R,t = pose
    with recent.settings() if name in recent.NAMES else source_context():
        nodes = source.support(name)
    result,positions = {},[]
    for i,tag in enumerate(TAGS):
        call = events[tag]
        item = call['result']
        check(item['digest']==optics.fingerprint(image(name,tag)) and
              call['timely_200_ms'] is (clock.elapsed(call['ms'])<=200.),'unbound result')
        point = target(item)
        error = None
        if point is not None:
            world = R@point+t
            positions.append(world)
            truth = (nodes[247+i,4,11]+nodes[247+i,5,12])*.5
            error = float(np.linalg.norm(world-truth)*1000.)
        result[tag] = dict(bound=item['bound'],closed=item['jaw']=='closed',
                           prefix=item['landmark']['prefix'] if item['landmark'] else None,
                           error_mm=error,ms=call['ms'],digest=item['digest'])
    check(result['post']['digest']!=result['park']['digest'],'reused image')
    shift = float(np.linalg.norm(positions[0]-positions[1])*1000.) if len(positions)==2 else None
    pair = read(HOME/group/'audit/scores.json')[slot]['second']
    support = all(held[k]['action']=='in_band' and held[k]['physical']['agrees'] for k in source.STEPS)
    reviewed = bool(observed['second']['functional'] and pair['prefix']==3
                    and pair['wide']=='BELOW_CERT' and pair['narrow']=='BELOW')
    before = bool(observed['verified_bite'] and observed['opening']['functional']
                  and observed['arrival']['functional'] and observed['binding']['functional'])
    return dict(result,shift_mm=shift,support=support,reviewed=reviewed,first=before)


def summarize(rows):
    check(list(rows)==NAMES and [n for n,v in rows.items() if not v]==list(MISSING),'changed coverage')
    pairs = [v for v in rows.values() if v]
    frames = [p[k] for p in pairs for k in TAGS]
    errors = [v['error_mm'] for v in frames if v['error_mm'] is not None]
    check(len(pairs)==46 and len(frames)==92 and all(np.isfinite(e) and e>=0. for e in errors),
          'invalid score')
    for pair in pairs:
        complete = all(pair[t]['error_mm'] is not None for t in TAGS)
        check(complete==(pair['shift_mm'] is not None) and (not complete or
              np.isfinite(pair['shift_mm']) and pair['shift_mm']>=0.),'invalid repeatability')
    stable = [p for p in pairs if p['shift_mm'] is not None and p['shift_mm']<=.05]
    accurate = [p for p in stable if max(p[k]['error_mm'] for k in TAGS)<.05]
    corroborated = [p for p in pairs if p['reviewed'] and p['first'] and p['support']]
    joint = [p for p in accurate if p['reviewed'] and p['first'] and p['support']]
    return dict(histories=len(rows),interruptions=len(MISSING),calls=len(frames),detected=len(errors),
                found=sum(v['prefix'] is not None for v in frames),closed=sum(v['closed'] for v in frames),
                median_mm=float(np.median(errors)) if errors else None,maximum_mm=max(errors,default=None),
                stable=len(stable),accurate=len(accurate),corroborated=len(corroborated),
                functional=len(joint),passed=len(joint)==len(rows),
                timely_200_ms=sum(clock.elapsed(v['ms'])<=200. for v in frames),
                strict=sum(max(p[k]['ms'] for k in TAGS)<=200. for p in joint),
                maximum_ms=max(v['ms'] for v in frames),authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    observed = read(BASE/'scores.json')
    inputs = {}
    for study in (recent.trial,recent):
        folder = HOME/study.ID
        check(sha(folder/'scores.json')==read(folder/'summary.json')['scores'],'different HOLD history')
        inputs.update(read(folder/'scores.json'))
    check(list(predictions)==list(observed)==list(inputs)==NAMES,'unbound results')
    rows = {n:one(n,predictions[n],observed[n],inputs[n]) for n in NAMES}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        smoke()
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
