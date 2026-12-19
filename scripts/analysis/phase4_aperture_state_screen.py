"""Separate translation from widening without using actuator data or qualifying a motion."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_aperture_response as parent
from phase4_aperture_response import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,base,physical,
    photo,images,response,PARK,KINDS,ROWS,schedule,width)
import phase4_entry_witness as earlier
import phase4_aperture_state as eye

ID = 'phase4_aperture_state_v1'
OUT = DATA/ID
PIN = '04cd23cce3c6433e198898177c78d761387d5c8ac8ef5ffd8836d49c635cd023'
EXTRA = earlier.TRIAL_NAMES[:-1]
KEYS = parent.KEYS+[g+'/'+s for g in EXTRA for s in SLOTS]
MODES = ('mid','skin')
UNKNOWN = eye.UNKNOWN
STATES = ('inward','outward','opening','quiet',UNKNOWN)


def plan():
    p = HOME/parent.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==parent.plan()
          and s==dict(parent.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and not s['eligible'],'changed aperture evidence')
    check(earlier.plan()['trials']==EXTRA+['phase4_visual_resume_v12']
          and len(KEYS)==len(set(KEYS))==92,'incomplete source chain')
    files = [Path(m.__file__) for m in (parent,earlier,eye)]+[Path(__file__)]
    return dict(id=ID,parent=PIN,earlier=earlier.LATEST,extra=EXTRA,slots=list(SLOTS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Paired shadow study on all previous aperture histories plus earlier V2-11. Historical '
          'transfer only, not independent trials. At identical pixels and depth tolerances compare the '
          'midplane with the optically measured face offset on visible skin only. Repeat every midplane '
          'observation and displacement from V1. Require left jaw cycle, corner, both lips and three '
          'common levels. Never infer the right grip. Compare every later exposure to second park, '
          'and every consecutive recovery pair in chronological order separately. Perturb each '
          'resolved record by removing jaw or corner, reversing either translation witness or opening '
          'direction for translation states, imposing a 0.6 mm jaw conflict at rest. Require abstention. '
          'After locking, classify change on rows 4-7 from the corresponding source: full 1:22 '
          'contraction or expansion beyond 0.12 mm first, else gap 11:12 increase beyond 0.12 or '
          'quiet within 0.12, MAD at most 0.15. Include original loaded local and outer status, '
          'intact and missing-depth controls, missing observations, errors, gained and lost calls. '
          'Report net motion and adjacent motion separately, including repeated physical pairs. '
          'An outward increment is not absolute overstretch. Require zero false calls, zero control '
          'acceptance and coverage of all active parked pairs before further testing. No motion, '
          'no authority, no qualification and no replacement for safety or the HD veto.')


def challenges(delta,jaw,state):
    """Count deliberate conflicts separately from genuine image negatives."""
    if state==UNKNOWN:
        return []
    tests = [(delta,None),(dict(delta,corner_mm=None),jaw)]
    if state in ('inward','outward'):
        tests.extend([(delta,-jaw),(dict(delta,corner_mm=-delta['corner_mm']),jaw),
                      (dict(delta,opening_mm=-delta['opening_mm']),jaw)])
    else:
        tests.extend([(delta,-.6),(delta,.6)])
    return [eye.classify(d,j) for d,j in tests]


def compare(first,last,u,k,centre):
    track = images.optical.track(first['image'],last['image'],centre,'jaw',images.SCALE)
    pair = [first['digest'],last['digest']]
    measurements = {m:eye.measure(first[m],last[m],u,k,track,pair) for m in MODES}
    return dict(track=track,measurements=measurements)


def observe(key,previous):
    p,files,d = base.history(key)
    order = schedule(d)
    if PARK not in d:
        return None
    arr = d['observations']['arrival']
    loaded = arr['call']['result']
    check(loaded['digest']==arr['digest'] and loaded['bound'] and loaded['observed'],'wrong optical frame')
    k = images.K
    xyz = np.asarray(d['hold']['arrival']['reply']['facts']['xyz'],float)[:,0]
    check((xyz[:,2]>0.).sum()>=3,'uncertain left hand region')
    centre = np.median(images.optical.rays(xyz[xyz[:,2]>0.],k),axis=0)
    axes = [np.asarray(loaded[t],float) for t in ('front_m','u','v')]
    m = d['hold'][PARK]['reply']['current']['measurement']
    check(m['action']=='in_band' and m['pair']==[1,14] and len(m['rows'])>=3
          and d['hold'][PARK]['timing']['functional'],'unverified parked reference')
    def image(tag):
        row = arr if tag=='arrival' else d[tag]
        check(row['shutter']['stamp']==row['stamp'],'changed shutter')
        return photo(p,files,tag,row['digest'])[:2]
    def capture(tag):
        inputs = image(tag)
        r = arr if tag=='arrival' else d[tag]
        return dict(digest=r['digest'],image=inputs,mid=parent.eye.observe(inputs,*axes,k,centre),
                    skin=eye.observe(inputs,*axes,k,centre,loaded['half_mm']))
    initial = capture(PARK)
    intact = capture('arrival')
    blank = (initial['image'][0],np.zeros_like(initial['image'][1]))
    absent = eye.observe(blank,*axes,k,centre,loaded['half_mm'])
    check(not any(absent['sections']) and absent['corner'] is None,'empty depth accepted')
    if key in parent.KEYS:
        check(previous and initial['mid']==previous['reference'] and intact['mid']==previous['control']
              and list(order)==list(previous['observations']),'different readout')
    seen = {arr['digest'],initial['digest']}
    results = {}
    last = None
    for t,(kind,tick) in order.items():
        shot = capture(t)
        check(shot['digest'] not in seen,'duplicate exposure')
        seen.add(shot['digest'])
        net = compare(initial,shot,axes[1],k,centre)
        if previous:
            old = previous['observations'][t]
            check(old['shot']==shot['mid'] and old['delta']==net['measurements']['mid']['delta']
                  and old['track']==net['track'] and old['jaw_mm']==net['measurements']['mid']['jaw_mm'],
                  'changed optical comparison')
        item = results[t] = dict(kind=kind,tick=tick,mid=shot['mid'],skin=shot['skin'],net=net)
        if kind=='recovery':
            if last:
                item['adjacent'] = compare(last,shot,axes[1],k,centre)
            last = shot
    return dict(loaded=arr['digest'],park=initial['digest'],support=m,observations=results,
        reference={m:initial[m] for m in MODES},intact={m:intact[m] for m in MODES})


def predict():
    spec = plan()
    check(not OUT.exists() and sha(parent.OUT/'lock.json')==sha(HOME/parent.ID/'lock.json')
          and read(parent.OUT/'lock.json')==lock(parent.OUT),'already registered or wrong input')
    previous = read(parent.OUT/'predictions.json')
    check(list(previous)==parent.KEYS,'incomplete comparison')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    results = {}
    for key in KEYS:
        results[key] = observe(key,previous.get(key))
        print(key,0 if not results[key] else len(results[key]['observations']),flush=True)
    check(plan()==spec,'changed registration')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def label(outer,gap):
    if outer['mad']>.15:
        return UNKNOWN
    if outer['mm']>.12:
        return 'inward'
    if outer['mm']<-.12:
        return 'outward'
    if gap['mad']>.15 or gap['mm']>.12:
        return UNKNOWN
    return 'opening' if gap['mm']<-.12 else 'quiet'


def evaluate(item,first,second,ids,axis,a,b):
    import hashlib
    motion = hashlib.sha256(np.stack((a,b)).tobytes()).hexdigest()
    outer,gap = [width(a,b,ROWS,*pair) for pair in ((1,22),(11,12))]
    readings = {}
    for mode in MODES:
        row = item['measurements'][mode]
        check(row==eye.measure(first[mode],second[mode],axis,images.K,item['track'],ids),'different pair')
        readings[mode] = dict(delta=row['delta'],state=row['state'],jaw_mm=row['jaw_mm'])
    return dict(motion=motion,outer=outer,gap=gap,expected=label(outer,gap),**readings)


def grade_one(key,raw):
    p,files,d = base.history(key)
    order = schedule(d)
    check((raw is None)==(PARK not in d),'missing trajectory')
    if raw is None:
        return None
    arr = d['observations']['arrival']
    axis = np.asarray(arr['call']['result']['u'],float)
    check(raw['loaded']==arr['digest'] and raw['park']==d[PARK]['digest']
          and list(order)==list(raw['observations']) and raw['support']==d['hold'][PARK]['reply']['current']['measurement']
          and all(sha(p/t)==files[p.name+'/'+t] for t in ('support.npz','result.json')),'changed measurements')
    with np.load(p/'support.npz',allow_pickle=False) as data:
        nodes = data['nodes']
    monitor = read(p/'result.json')['monitor']
    check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes).all(),'bad step sequence')
    loaded,park = nodes[143],nodes[352]
    check(physical.grade(raw['support'],loaded,park) and monitor[352]['time_s']==d[PARK]['stamp'],'wrong base')
    results = {}
    prev = None
    for t,(kind,tick) in order.items():
        r = raw['observations'][t]
        c = nodes[tick-1]
        check((r['kind'],r['tick'])==(kind,tick) and monitor[tick-1]['time_s']==d[t]['stamp']
              and ('adjacent' in r)==(kind=='recovery' and prev is not None),'wrong time')
        ids = [raw['park'],d[t]['digest']]
        net = evaluate(r['net'],raw['reference'],r,ids,axis,park,c)
        results[t] = dict(kind=kind,tick=tick,net=net,local=width(loaded,c,raw['support']['rows'],1,14),
                          loaded_outer=response.spans(loaded,c)['outer'])
        if kind=='recovery':
            if prev:
                ids = [d[prev]['digest'],d[t]['digest']]
                before = raw['observations'][prev]
                results[t]['adjacent'] = evaluate(r['adjacent'],before,r,ids,axis,nodes[before['tick']-1],c)
            prev = t
    def visible(tag):
        return {m:sum(s is not None for s in raw[tag][m]['sections']) for m in MODES}
    return dict(intact=visible('intact'),parked=visible('reference'),observations=results)


def metrics(records,mode):
    states = Counter()
    errors = Counter()
    abstain = Counter()
    tests = []
    residual = []
    for v in records:
        a = v[mode]
        d,j,s = a['delta'],a['jaw_mm'],a['state']
        expected = v['expected']
        check(s==eye.classify(d,j) and expected==label(v['outer'],v['gap']),'changed state')
        states[s] += 1
        if s==UNKNOWN:
            abstain[expected] += 1
        elif s!=expected:
            errors[expected+'->'+s] += 1
        tests.extend(challenges(d,j,s))
        if d['opening_mm'] is not None:
            residual.append(abs(d['opening_mm']+v['gap']['mm']))
    return dict(measured=len(residual),median_abs_mm=float(np.median(residual)) if residual else None,
        states=dict(states),correct=len(records)-sum(errors.values())-states[UNKNOWN],errors=dict(errors),
        abstain=dict(abstain),controls=len(tests),accepted=sum(x!=UNKNOWN for x in tests))


def section(records):
    def correct(v,m):
        return v['expected']!=UNKNOWN and v[m]['state']==v['expected']
    return dict(total=len(records),distinct_pairs=len({v['motion'] for v in records}),
        expected=dict(Counter(v['expected'] for v in records)),
        gained=sum(correct(v,'skin') and not correct(v,'mid') for v in records),
        lost=sum(correct(v,'mid') and not correct(v,'skin') for v in records),
        **{m:metrics(records,m) for m in MODES})


def summarize(rows):
    check(list(rows)==KEYS,'wrong cohort')
    valid = [r for r in rows.values() if r]
    frames = [v for r in valid for v in r['observations'].values()]
    check(all(v['kind'] in KINDS and ('adjacent' not in v or v['kind']=='recovery') for v in frames),
          'unknown context')
    sections = {k:section([v['net'] for v in frames if v['kind']==k]) for k in KINDS}
    sections['adjacent'] = section([v['adjacent'] for v in frames if 'adjacent' in v])
    sections['transfer'] = section([v['net'] for k,r in rows.items() if r and k not in parent.KEYS
                                    for v in r['observations'].values()])
    intact = {m:sum(v['intact'][m]>=3 for v in valid) for m in MODES}
    missing = {m:sum(v['parked'][m]<3 for v in valid) for m in MODES}
    eligible = [m for m in MODES if not intact[m] and not missing[m] and
                all(not s[m]['errors'] and not s[m]['accepted'] for s in sections.values())
                and all(sections[k][m]['correct']==sections[k]['total']>0 for k in ('recovery','third','adjacent'))]
    return dict(histories=len(rows),references=len(valid),intact_false=intact,missing_reference=missing,
        depth_controls=len(valid),frames=len(frames),sections=sections,eligible=eligible,
        absolute_outer=dict(Counter(v['loaded_outer']['action'] for v in frames)),
        authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed or scored')
    records = read(OUT/'predictions.json')
    check(list(records)==KEYS,'omitted data')
    rows = {k:grade_one(k,v) for k,v in records.items()}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:v for k,v in result.items() if k!='sections'},flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
