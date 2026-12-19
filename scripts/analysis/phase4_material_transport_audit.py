"""Cross-history, matched RGB-D support transport with a separate post-lock material scorer."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_endpoint_reference as previous
from phase4_endpoint_reference import (HOME,ROOT,DATA,SLOTS,read,emit,check,sha,landmarks,
                                       prior,policy,width)
from phase4_parallax_screen import lock
import phase4_material_transport as eye

ID = 'phase4_material_transport_v1'
OUT = DATA/ID
PIN = '9c8c2185926c5db4000724156449d3c824d47cd808a9ae104350791e13c3681c'
SMALL = 'phase4_support_crossover_v1'
LARGE = 'phase4_support_resume_v3'
NORMAL = 'phase4_visual_resume_v16'
BATCHES = {SMALL:('field','dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539'),
           LARGE:('recovery','9e042c667a5be5c4a5fd27fb14e58f3b77e2af0e1ffb661645bfdbe0b5b69a37'),
           NORMAL:('resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818')}
METHODS = ['recorded']+[a+'_'+b for a in eye.METHODS for b in eye.MODES]


def tags(batch,slot):
    n = 5 if batch==SMALL else (2,4,2,5)[SLOTS.index(slot)]
    rest = ['third_park','fourth_park'] if batch==NORMAL else ['recovery_'+str(i) for i in range(n)]
    return ['arrival','second_park',*rest]


def plan():
    last = HOME/previous.ID
    check(sha(last/'summary.json')==PIN and sha(last/'scores.json')==read(last/'summary.json')['scores']
          and read(last/'start.json')==previous.plan(),'changed reference study')
    sources = {}
    for batch,(stage,pin) in BATCHES.items():
        p = HOME/batch
        summary = read(p/stage/'summary.json')
        check(sha(p/stage/'summary.json')==pin and sha(p/'lock.json')==summary['physical']
              and sha(p/stage/'scores.json')==summary['scores'] and sha(p/stage/'lock.json')==summary['lock']
              and sha(p/'registration.json')==read(p/'lock.json')['registration.json'],'changed history')
        sources[batch] = dict(summary=pin,physical=summary['physical'],frames={s:tags(batch,s) for s in SLOTS})
    paths = [Path(__file__)]+[Path(v.__file__) for v in (eye,eye.local,prior,previous)]
    paths += [ROOT/'scripts/vision'/(n+'.py') for n in ('phase4_endpoint_motion','phase4_plain_read',
              'phase4_transverse_observer','phase4_open_visible_entry','phase4_narrow_observer')]
    paths.append(ROOT/'scripts/learn/s1b_planes_v4.py')
    return dict(id=ID,parent=PIN,sources=sources,methods=METHODS,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Retrospective development. All 12 histories, 12 second parks, 20 unilateral '
               'observations, 13 historical bilateral protocol observations including two unperturbed '
               'pairs, and 8 later V16 parks. Input only noisy WORK arrays, optical loaded anchors and '
               'optical transverse axis. No slot, step, later landmark, tool position or tissue label. '
               'Match three classes of non-metal contours with robust oriented distances for each end. '
               'Two radii 64/96 px, forward/backward cycle <=1.5 HD px, require agreement within 0.15 mm. '
               'Estimate direct vs via second park, transverse-only vs measured surface, always '
               're-lift native sheet and keep original loaded reference. No depth control may yield '
               'evidence. Report all missing observations. Compare to the actual archived material '
               'reader, independently of which action was taken. Grade class on fixed rows 4..7 and '
               'separately on the observed subset, columns 1..14. Keep >=3 rows, 8..18 mm, '
               '0.12 mm band, 0.15 mm MAD. Report gate errors, distinct physical pairs and '
               '200 ms timings. Keep for consideration only if every loaded and recovery class '
               'matches, every same-row class matches, no missing readings, no erroneous pulls or '
               'incorrect clearances, and no worse than baseline for later V16 parks. Last post-cut '
               'width is passive. No new motion, slip inference or qualification.')


def history(batch,k):
    folder = DATA/batch/k
    p = HOME/batch
    files = read(p/'lock.json')
    check(sha(folder.parent/'lock.json')==sha(p/'lock.json') and
          sha(folder/'run.json')==files[k+'/run.json'],'wrong history')
    d = read(folder/'run.json')
    keys = tags(batch,k)
    check([v for v in d if v.startswith('recovery_')]==[v for v in keys if v.startswith('recovery_')]
          and d['observations']['arrival']['steps']==144 and d['second_park']['steps']==353,
          'different chronology')
    return folder,d,files


def record(d,key):
    return d['observations']['arrival'] if key=='arrival' else d[key]


def observe(batch,k):
    folder,d,files = history(batch,k)
    a = record(d,'arrival')
    ref = a['call']['result']
    check(ref['bound'] and ref['observed'] and ref['digest']==a['digest'],'unbound axis')
    arrays = dict(points=landmarks(d['hold']['arrival']['reply']),axis=np.asarray(ref['u'],float))
    images = []
    for i,key in enumerate(tags(batch,k)):
        path = folder/(key+'.npz')
        check(sha(path)==files[k+'/'+path.name],'wrong image')
        with np.load(path,allow_pickle=False) as f:
            check(f.files==['rgb','depth','valid'],'extra channels')
            frame = tuple(f[n] for n in f.files)
            for name,image in zip(f.files,frame,strict=True):
                arrays[f'{name}_{i}'] = image
        images.append(eye.fingerprint(frame))
        check(images[-1]==record(d,key)['digest'],'unbound exposure')
    buf = BytesIO()
    np.savez(buf,**arrays)
    r = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                        input=buf.getvalue(),capture_output=True,timeout=180)
    check(r.returncode==0,r.stderr[-900:].decode(errors='replace'))
    result = json.loads(r.stdout)
    check(result['images']==images and result['negatives']==len(images),'image binding')
    return result


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'repeat prediction')
    rows = {}
    for batch in BATCHES:
        rows[batch] = {}
        for k in SLOTS:
            result = rows[batch][k] = observe(batch,k)
            print(batch,k,len(result['results']),flush=True)
    check(spec==plan(),'changed protocol')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)

def recorded(d,key):
    if key.startswith('recovery_'):
        entry = d[key]['event']
    elif key=='second_park':
        entry = d['hold'][key]
    else:
        entry = d['cycles']['2' if key=='third_park' else '3']['hold'][key]
    m = entry['reply']['current']['measurement']
    return dict(rows=m['rows'],pair=m['pair'],mm=m['e_out_mm'],mad=m['MAD_out_mm'],action=m['action'])


def validate(m):
    rows = m['rows']
    check(rows==sorted(set(rows)) and set(rows)<=set(range(4,8)),'invalid row')
    if len(rows)<3:
        check(m['action']=='missing' and m['mm'] is None and m['mad'] is None,'unreported absence')
    else:
        check(np.isfinite([m['mm'],m['mad']]).all() and m['mad']>=0. and
              prior.audit.span.policy.expected_action(m['mm'],m['mad'])==m['action'],'bad decision')


def grade(batch,k,pred):
    folder,d,files = history(batch,k)
    names = tags(batch,k)
    check(pred['images']==[record(d,key)['digest'] for key in names] and
          sha(folder/'support.npz')==files[k+'/support.npz'],'unpaired frame')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        nodes = f['nodes']
    check(nodes.shape[1:]==(14,24,3) and np.isfinite(nodes).all(),'changed material')
    rows = []
    for key,r in zip(names[1:],pred['results'],strict=True):
        tick = d[key]['steps']
        check(144<tick<=len(nodes) and (not rows or tick>rows[-1]['tick']),'stale capture')
        state = nodes[[143,tick-1]]
        def actual(cols,selected):
            arr = state[:,4:8][:,:,cols]
            delta = width(arr[0])-width(arr[1])
            return policy(np.where(np.isin(np.arange(4,8),selected),delta,np.nan))
        ref = actual([1,14],list(range(4,8)))
        records = dict(recorded=recorded(d,key))
        for name,item in r['readings'].items():
            for q,m in item['combined'].items():
                check(item['agreed'] or m['action']=='missing','disagreement ignored')
                records[name+'_'+q] = dict(m,pair=[1,14])
        subset = {}
        for name,m in records.items():
            validate(m)
            check(m['pair'] in ([1,14],[1,22],[9,22]) or m['action']=='missing','unknown interval')
            subset[name] = actual(m['pair'] or [1,14],m['rows'])
        rows.append(dict(key=key,tick=tick,history=sha256(state.tobytes()).hexdigest(),
                         reference=ref,same=subset,methods=records,ms=r['ms']))
    return dict(negatives=pred['negatives'],frames=rows)


def metrics(frames,method):
    correct = refused = pulls = missed = false = same = clear = veto = 0
    errors = []
    for v in frames:
        ref = v['reference']
        sub = v['same'][method]
        m = v['methods'][method]
        for item in (ref,sub,m):
            validate(item)
        expected,action = ref['action'],m['action']
        used = action not in ('dispersion','missing')
        correct += int(used and expected==action)
        same += int(used and sub['action']==action)
        refused += int(not used)
        pulls += int(expected=='would_pull')
        missed += int(expected=='would_pull' and action!=expected)
        false += int(expected!='would_pull' and action=='would_pull')
        clear += int(action=='in_band' and expected!='in_band')
        veto += int(action=='overstretch_veto' and expected!='overstretch_veto')
        if m['mm'] is not None and ref['mm'] is not None:
            errors.append(abs(m['mm']-ref['mm']))
    return dict(n=len(frames),correct=correct,same=same,refused=refused,pulls=pulls,missed=missed,
                false_pull=false,false_clear=clear,false_overstretch=veto,measured=len(errors),
                mae_mm=float(np.mean(errors)) if errors else None)


def summarize(rows):
    check(list(rows)==list(BATCHES),'omitted cohort')
    parks,later = [],{key:[] for key in BATCHES}
    negatives = 0
    for batch,paths in rows.items():
        check(list(paths)==list(SLOTS),'omitted slot')
        for k,path in paths.items():
            keys = tags(batch,k)
            check([v['key'] for v in path['frames']]==keys[1:] and path['negatives']==len(keys),
                  'incomplete frame or control')
            negatives += path['negatives']
            for i,v in enumerate(path['frames']):
                check(list(v['same'])==list(v['methods'])==(METHODS if i else METHODS[:3])
                      and v['reference']['rows']==[4,5,6,7] and len(v['history'])==64 and
                      0.<v['ms']<1.e6,'invalid fields')
                (later[batch] if i else parks).append(v)
    def group(frames):
        return dict(n=len(frames),distinct=len(set(v['history'] for v in frames)),
                    scores={key:metrics(frames,key) for key in frames[0]['methods']})
    all_frames = parks+sum(later.values(),[])
    groups = {k:group(v) for k,v in dict(park=parks,unilateral=later[SMALL],bilateral=later[LARGE],
                                          subsequent=later[NORMAL]).items()}
    retained = {}
    for key in METHODS[1:]:
        ok = True
        for name,g in groups.items():
            m = g['scores'][key.replace('bridge','direct') if name=='park' else key]
            ok &= (m['correct']==m['same']==g['n'] if name!='subsequent' else
                   m['correct']>=g['scores']['recorded']['correct'] and not m['false_pull']
                   and not m['false_clear'] and not m['refused'])
        retained[key] = ok
    elapsed = [v['ms'] for v in all_frames]
    return dict(groups=groups,n=len(all_frames),distinct=len(set(v['history'] for v in all_frames)),
                missing_depth=negatives,consider=retained,median_ms=float(np.median(elapsed)),
                within_200_ms=sum(t<=200. for t in elapsed),new_trials=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed estimates')
    predictions = read(OUT/'predictions.json')
    rows = {batch:{k:grade(batch,k,predictions[batch][k]) for k in SLOTS} for batch in BATCHES}
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,parent=PIN,scores=sha(OUT/'scores.json'),lock=pin))
    for name,g in summary['groups'].items():
        print(name,g['n'],{k:[v['correct'],v['refused'],v['missed'],v['false_pull']]
                            for k,v in g['scores'].items()},flush=True)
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
