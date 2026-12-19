"""Contact proxy versus material motion. Replay optics first, then open the measured nodes."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_jaw_origin as eye
import phase4_material_transport_audit as parent
from phase4_material_transport_audit import ROOT,HOME,DATA,SLOTS,read,emit,check,sha,lock,landmarks,width,policy
from phase4_hold_face import source,CHOICE

ID = 'phase4_jaw_origin_v1'
OUT = DATA/ID
GROUPS = {
    'phase4_support_crossover_v1':['field','dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539'],
    'phase4_bank_challenge_v1':['field','b4f424e0fb9252e8530c61c2a96fe8000a3258f4b24d081415fbf142ebe63bdf'],
    'phase4_split_view_v1':['field','b77b1acdfc2e33e2e6208b1f00b2b8ff46050c500950ad5f1a60b2a20b86bc6b'],
    'phase4_bank_stress_v1':['field','f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921'],
    'phase4_peak_return_v1':['field','1a589d5f42426a706236a786499f9d3e1e9b36e617708a1a01307246d01a959d'],
    'phase4_split_recovery_v1':['recovery','68c0a8acfdf1b66763aacb0cc12046125705d93bbe7d6b8d58367b6daa4912d8'],
    'phase4_visual_resume_v12':['resume','5de1feab17c9c79fafa1c8e2af187bc8f420d85e8d5de9f7614ebcaf3dd7dae7'],
    'phase4_visual_resume_v13':['resume','ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d'],
    'phase4_visual_resume_v14':['resume','a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b'],
    'phase4_visual_resume_v15':['resume','defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e'],
    'phase4_visual_resume_v16':['resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818'],
}
METHODS = ('recorded',*eye.METHODS)
LATE = ('near','confirm','stage','settled','post','park')
CATEGORIES = ('steady','changed','bilateral','approach','placed','third','terminal')
SHIFTS = (-.35,-.25,-.15,-.10,.10,.15,.25,.35)


def schedule(files,slot):
    names = {Path(k).stem for k in files if k.startswith(slot+'/') and k.endswith('.npz')}
    keys = sorted(k for k in names if k.startswith('recovery_') and k[9:].isdigit())
    keys += [p+'_'+q for p in ('third','fourth') for q in LATE if p+'_'+q in names]
    if not keys:
        return []
    check('arrival' in names and 'second_park' in names,'missing starting view')
    return ['arrival','second_park',*keys]


def plan():
    schedule_map = {}
    for name,(stage,pin) in GROUPS.items():
        p = HOME/name/stage
        s = read(p/'summary.json')
        files = read(p.parent/'lock.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==s['scores']
              and sha(p/'lock.json')==s['lock'] and sha(p.parent/'lock.json')==s['physical']
              and sha(p.parent/'registration.json')==files['registration.json'],'unbound parent')
        schedule_map[name] = {k:schedule(files,k) for k in SLOTS}
    paths = [Path(__file__),*(Path(m.__file__) for m in (eye,eye.bank,eye.bank.aperture,
             eye.bank.aperture.direct,eye.bank.prior,eye.local,source,parent,parent.prior))]
    paths += [ROOT/'scripts/vision'/(n+'.py') for n in ('phase4_endpoint_motion',
              'phase4_hold_contour_fit','phase4_plain_read','phase4_narrow_observer','phase4_open_visible_entry')]
    return dict(id=ID,groups=GROUPS,frames=schedule_map,methods=list(METHODS),shifts=list(SHIFTS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Exploratory after examining archived jaw motion and a subset of the return errors. '
            'Include every recovery, third/fourth closed approach, placement, post and park view '
            'in the eleven cohorts. No imputation for truncated histories. The isolated optical '
            'reader receives WORK RGB, noisy depth, validity, calibrated optical axes and measured '
            'stations only. Estimate transverse translation from forward and reverse jaw gradients. '
            'Compare direct jaw-to-inner span with the old chord and a new jaw origin plus the '
            'right-lip increment. Axis vs 3D chord. Require current local depth, original image '
            'identity and at least three common rows; the jaw is only an indirect landmark. '
            'Report agreement and interval coverage, fixed vs observed row classes, distinct '
            'mechanical pairs, missed veto, false clear, extra risks versus recorded. Compare '
            'synthetic scalar shifts on the left gauge and observations; an arithmetic sensitivity '
            'test only. Separate passive terminal observations. Screening needs all active classes '
            'correct on both row sets with no added adverse shifted decisions. No action or new '
            'trial, no qualification. Do not combine an unresolved decision with previous readings.')


def history(name,k):
    root = DATA/name
    p = root/k
    files = read(HOME/name/'lock.json')
    check(sha(root/'lock.json')==sha(HOME/name/'lock.json') and
          sha(p/'run.json')==files[k+'/run.json'],'changed run')
    return p,files,read(p/'run.json')


def event(d,tag):
    if tag in ('arrival','second_park'):
        return d['hold'][tag]
    if tag.startswith('recovery_'):
        return d[tag]['event']
    return d['cycles']['2' if tag.startswith('third_') else '3']['hold'][tag]


def load(p,files,d,tag):
    f = parent.record(d,tag)
    stored = event(d,tag)
    path = p/(tag+'.npz')
    check(f['stamp']==f['shutter']['stamp'] and sha(path)==files[p.name+'/'+path.name],
          'changed exposure')
    with np.load(path,allow_pickle=False) as z:
        check(z.files==list(eye.FIELDS[:3]),'unknown channels')
        packet = tuple(z[key] for key in z.files)
    view = source.select(packet[:2],source.axes(CHOICE))
    check(eye.fingerprint(packet)==f['digest'] and stored['ids']==[d['hold']['arrival']['ids'][0],
          source.sensor.optics.fingerprint(view)],'changed optical reference')
    reply = stored['reply']
    check(reply['facts']==d['hold']['arrival']['reply']['facts'],'wrong reference points')
    if tag=='arrival':
        current = reply
    elif tag.startswith('recovery_'):
        current = reply['current']['baseline']
    elif 'supplement' in stored:
        current = stored['supplement']['direct']
        check(current['current'] is None and current['points']==reply['current']['points'],
              'different independent measurement')
    else:
        current = reply['current']
    return (*packet,landmarks(current))


def inputs(name,k,keys):
    p,files,d = history(name,k)
    ref = parent.record(d,'arrival')['call']['result']
    check(ref['observed'] and ref['bound'] and d['second_park']['steps']==353 and
          parent.record(d,'arrival')['steps']==144 and ref['digest']==parent.record(d,'arrival')['digest'],
          'missing reference')
    arrays = dict(axes=np.array([ref[a] for a in ('front_m','u','v')]),half=np.array(ref['half_mm']))
    for i,tag in enumerate(keys):
        for field,x in zip(eye.FIELDS,load(p,files,d,tag),strict=True):
            arrays[f'{field}_{i}'] = x
    return arrays,[parent.record(d,key)['digest'] for key in keys]


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'changed plan')
    raw = {}
    for name,cases in spec['frames'].items():
        table = raw[name] = {}
        for k,keys in cases.items():
            if not keys:
                table[k] = None
                continue
            arrays,ids = inputs(name,k,keys)
            buf = BytesIO()
            np.savez(buf,**arrays)
            del arrays
            job = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                input=buf.getvalue(),capture_output=True,timeout=180)
            check(job.returncode==0,job.stderr[-700:].decode(errors='replace'))
            result = json.loads(job.stdout)
            check(result['images']==ids and result['negatives']==2*(len(keys)-1)
                  and len(result['outputs'])==len(keys)-2 and not result['authority'],'incomplete observation')
            table[k] = result
            del buf
        print(name,[len(x['outputs']) if x else 0 for x in table.values()],flush=True)
    check(plan()==spec,'changed input')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)



def category(stage,tag):
    if tag.startswith('recovery'):
        return 'bilateral' if stage=='recovery' else 'steady' if tag=='recovery_0' else 'changed'
    end = tag.split('_')[-1]
    if end in ('near','confirm'):
        return 'approach'
    if end in ('stage','settled'):
        return 'placed'
    return 'third' if tag.startswith('third') else 'terminal'


def material(nodes,tick):
    state = nodes[[143,tick-1]]
    z = state[:,4:8][:,:,[1,14]]
    delta = width(z[0])-width(z[1])
    check(np.isfinite(delta).all(),'invalid gauge')
    return delta,sha256(state.tobytes()).hexdigest()


def grade(name,k,pred,keys):
    if not keys:
        check(pred is None,'invented observation')
        return None
    p,files,d = history(name,k)
    check(sha(p/'support.npz')==files[k+'/support.npz'] and schedule(files,k)==keys
          and pred['images']==[parent.record(d,t)['digest'] for t in keys],'different sample')
    with np.load(p/'support.npz',allow_pickle=False) as support:
        nodes = support['nodes']
    ref,identifier = material(nodes,353)
    start = pred['origin']
    original = event(d,'second_park')['reply']['current']['measurement']
    check(original['rows']==start['original']['rows'] and
          abs(original['e_out_mm']-start['original']['mm'])<1.e-8,'different initial reading')
    rows = []
    for key,result in zip(keys[2:],pred['outputs'],strict=True):
        tick = d[key]['steps']
        check(353<tick<=len(nodes) and (not rows or tick>rows[-1]['tick']),'wrong shutter order')
        delta,signature = material(nodes,tick)
        obs = event(d,key)['reply']['current']['measurement']
        base = dict(pair=obs['pair'],rows=obs['rows'],mm=obs['e_out_mm'],mad=obs['MAD_out_mm'],
                    action=obs['action'])
        methods = dict(recorded=base,**result['methods'])
        same = {}
        for m,reading in methods.items():
            cols = reading.get('pair') or [1,14]
            check(cols in ([1,14],[9,22],[1,22]),'different sample')
            pts = nodes[[143,tick-1]][:,4:8][:,:,cols]
            expected = width(pts[0])-width(pts[1])
            same[m] = policy(np.where(np.isin(np.arange(4,8),reading['rows']),expected,np.nan))
        rows.append(dict(key=key,tick=tick,history=signature,section=category(GROUPS[name][0],key),
            reference=policy(delta),methods=methods,same=same,agreement=result['agreement'],
            match=result['match'],increment=result['increment'],ms=result['ms']))
    return dict(origin=dict(start,reference=policy(ref),history=identifier),
                frames=rows,images=pred['images'],negatives=pred['negatives'])


def decision(m,shift=0.):
    if m['action'] in ('dispersion','missing'):
        return m['action']
    value = m['mm']+shift
    return 'would_pull' if value>.12 else 'overstretch_veto' if value<-.12 else 'in_band'


def risk(x,y):
    return (x!=y and x in ('would_pull','in_band'),y=='overstretch_veto' and x in ('would_pull','in_band'))


def metrics(items,k):
    summary = parent.metrics(items,k)
    new = shifted = missed = missed_over = detected = 0
    for v in items:
        methods = v['methods']
        for delta in (0.,*SHIFTS):
            expected = decision(v['reference'],delta)
            a,b = [decision(methods[m],delta) for m in (k,'recorded')]
            added = any(x and not y for x,y in zip(risk(a,expected),risk(b,expected),strict=True))
            if delta:
                shifted += int(added)
                missed += int(risk(a,expected)[1])
            else:
                new += int(added)
                missed_over += int(risk(a,expected)[1])
                detected += int(a==expected=='overstretch_veto')
    return dict(summary,new_risks=new,shift_added=shifted,shift_missed_veto=missed,
                missed_veto=missed_over,detected_veto=detected)


def group(items):
    ref = [x['reference']['action'] for x in items]
    values = [x['agreement'] for x in items]
    return dict(n=len(items),distinct=len({x['history'] for x in items}),
        classes={k:ref.count(k) for k in ('would_pull','overstretch_veto','in_band')},
        used=sum(a['action']!='unresolved' for a in values),
        agree=sum(a['action']==b for a,b in zip(values,ref,strict=True)),
        covered=sum(bool(a['bounds'] and a['bounds'][0]<=b['reference']['mm']<=a['bounds'][1])
                    for a,b in zip(values,items,strict=True)),
        metrics={k:metrics(items,k) for k in METHODS})


def summarize(rows):
    check(list(rows)==list(GROUPS),'missing cohort')
    all_frames,origins,negatives = [],[],0
    breakdown = {}
    for name,cases in rows.items():
        check(list(cases)==list(SLOTS),'missing attempts')
        files = read(HOME/name/'lock.json')
        batch = []
        for k,case in cases.items():
            keys = schedule(files,k)
            if not keys:
                check(case is None,'unobserved trajectory')
                continue
            frames = case['frames']
            check([x['key'] for x in frames]==keys[2:] and case['negatives']==2*(len(keys)-1)
                  and len(set(case['images']))==len(keys)==len(case['images']),'omitted frame')
            for f in frames:
                check(f['section']==category(GROUPS[name][0],f['key']) and
                      list(f['methods'])==list(f['same'])==list(METHODS) and f['ms']>0.,'changed method')
                for v in f['methods'].values():
                    parent.validate(v)
                votes = [f['methods'][m] for m in eye.DIRECT+eye.BRIDGE]
                good = all(x['action'] not in ('missing','dispersion') for x in votes)
                mm = [x['mm'] for x in votes]
                bounds = [min(mm),max(mm)] if good else None
                ok = bool(bounds and bounds[1]-bounds[0]<=.15 and len({x['action'] for x in votes})==1
                          and len(set.intersection(*(set(x['rows']) for x in votes)))>=3)
                check(f['agreement']==dict(bounds=bounds,action=votes[0]['action'] if ok else 'unresolved'),
                      'changed corroboration')
            origins.append(case['origin'])
            negatives += case['negatives']
            batch.extend(frames)
        all_frames.extend(batch)
        breakdown[name] = group(batch)
    def accuracy(k):
        errors = []
        for x in origins:
            m = x['original'] if k=='original' else x['methods'][k]
            parent.validate(m)
            if m['mm'] is not None:
                errors.append(m['mm']-x['reference']['mm'])
        return dict(measured=len(errors),mae=float(np.mean(np.abs(errors))) if errors else None,
                    bias=float(np.mean(errors)) if errors else None)
    by_stage = {k:group([f for f in all_frames if f['section']==k]) for k in CATEGORIES}
    active = group([f for f in all_frames if f['section']!='terminal'])
    eligible = [k for k,m in active['metrics'].items() if k not in ('recorded','original_bank')
               and m['correct']==m['same']==active['n'] and all(active['classes'].values())
               and not m['shift_added'] and not m['new_risks']]
    ms = [x['ms'] for x in all_frames]
    return dict(attempts=len(GROUPS)*len(SLOTS),reached=len(origins),origins={k:accuracy(k)
        for k in ('original',*eye.DIRECT)},n=len(all_frames),unique=len({f['history'] for f in all_frames}),
        ms=float(np.median(ms)),within_200_ms=sum(v<=200. for v in ms),negatives=negatives,
        sections=by_stage,active=active,by_group=breakdown,eligible=eligible,
        authority=False,new_trials=0,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed study')
    source = read(OUT/'predictions.json')
    names = read(OUT/'start.json')['frames']
    scores = {n:{k:grade(n,k,p,names[n][k]) for k,p in cases.items()} for n,cases in source.items()}
    report = summarize(scores)
    check(read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan(),'changed inputs')
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--start']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected visual digest')
        score(sys.argv[2])
