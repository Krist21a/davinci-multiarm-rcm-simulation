"""Can fresh stationary RGB-D pairs after support recovery still localize the next closed approach?"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_return_projection as prior
from phase4_return_projection import ROOT,HOME,DATA,SLOTS,check,read,sha,emit,lock
import phase4_recovery_response as response
import phase4_waypoint_contours as images
import phase4_second_live as live
import phase4_next_stroke as path
import phase4_challenge_fixture as fixture
import run_phase4_relax_probe_v11 as trial

ID = 'phase4_recovery_reentry_v1'
OUT = DATA/ID
GROUPS = {**prior.GROUPS,trial.ID:'0666a4d80a1b0c0c6ce46b692c50b12bdd46a6d0957c5fa1e7bd69317e35e056'}
KEYS = [group+'/'+slot for group in GROUPS for slot in SLOTS]
PARK = ('second_post','second_park')
COLUMNS = (1,9,14,22)
RAYS = (1,9,14,18,20,21,22)


def plan():
    for group,pin in GROUPS.items():
        p = HOME/group
        q = p/'recovery'
        s = read(q/'summary.json')
        check(sha(q/'summary.json')==pin and sha(q/'scores.json')==s['scores']
              and sha(q/'lock.json')==s['lock'] and sha(p/'lock.json')==s['physical']
              and read(p/'lock.json')['registration.json']==sha(p/'registration.json'),'unbound recovery')
    sources = [Path(x.__file__) for x in (prior,images,images.optical,images.work,images.base,response,response.physical,
        live.sensor,live.eyes,live.eyes.work,live.eyes.window,path,path.stage,fixture,trial)]
    sources += [Path(__file__),ROOT/'scripts/task/phase4_functional_path.py']
    return dict(id=ID,groups=GROUPS,columns=list(COLUMNS),rays=list(RAYS),
        sources={f.relative_to(ROOT).as_posix():sha(f) for f in sources},
        design='Post hoc. Keep all V9 to V11 slots, including stops. Compare the existing two-frame '
               'row-five closed approach at the checkpoint with the last two independently readable '
               'normal stationary images after completed recovery only. No reuse of the previous pose '
               'as the new target. Freeze optical proposals and all HD station availability before '
               'testing geometry and clearance at 16 poses against both material states. Also compare '
               'depth at projected material rays on the original loaded image and all support images. '
               'Classify foreground only when a majority of a 3 by 3 window is valid and its median '
               'is more than 3 mm closer. At each support exposure compare all three material widths and '
               'the actual last actuator readback to distinguish movement and settling. A near depth does not prove a trackable landmark. No motion, '
               'autonomous resume, independent jaw control, clinical inference or qualification.')


def photo(p,files,tag,digest):
    f = p/(tag+'.npz')
    check(sha(f)==files[p.name+'/'+f.name],'changed RGB-D')
    with np.load(f,allow_pickle=False) as data:
        check(data.files==['rgb','depth','valid'],'unexpected fields')
        arrays = tuple(data[k] for k in data.files)
    _,depth,valid = arrays
    check(np.isfinite(depth).all() and np.array_equal(depth>0.,valid) and valid.any()
          and images.work.sensor.optics.fingerprint(arrays)==digest,'different optical packet')
    for a in arrays:
        a.flags.writeable = False
    return arrays


def confirmed(d):
    rec = d['recovery']
    if not rec['complete']:
        return []
    tags = rec['observed'][-2:]
    check(2<=len(rec['observed'])<=8 and not rec['failed'],'incomplete recovery')
    check(rec['observed']==['recovery_'+str(i) for i in range(len(rec['observed']))],'bad order')
    prev = d['third']['guards'][-1]['arms']
    rows = []
    for tag,transition in zip(tags,('CONFIRM_SECOND_READ','COMPLETE'),strict=True):
        r = d[tag]
        q = r['arms']['psm2']
        a = r['before']
        m = r['event']['reply']['current']
        check(r['consumed'] and r['decision']['transition']==transition
              and m['mode']=='baseline' and m['baseline']['measurement']['action']==
              m['transverse']['result']['guarded']['action']==r['decision']['action']=='in_band'
              and a==r['after'] and a['closed'] and a['parked'] and a['closures']==2
              and a['sensor']==r['shutter']['sensor']==d['third']['sensor'] and q==prev['psm2']
              and a['stamp']==r['stamp']==r['shutter']['stamp']
              and 2*a['epoch']==len(rec['events']) and 2*rec['epoch']==len(rec['increments'])
              and a['tick']==rec['steps']-1+len(rows)
              and r['shutter']['serial']==21+rec['observed'].index(tag)
              and r['arms']==d[tags[0]]['arms']
              and abs(r['stamp']-d['second_park']['stamp']-.05*(a['tick']-353))<1.e-7,'not a stationary, confirmed pair')
        rows.append(dict(q=q['q'],jaws=q['joints'],steps=a['tick'],consumed=True,
                         **{k:r[k] for k in ('shutter','stamp','digest')}))
    check(len({d[k]['digest'] for k in (*PARK,*tags)})==4,'reused confirmation')
    return rows


def seen(facts):
    xyz = np.asarray(facts['xyz'])
    check(xyz.shape==(4,4,3) and np.isfinite(xyz).all(),'bad optical stations')
    return {str(c):(xyz[:,i,2]>0.).tolist() for i,c in enumerate(COLUMNS)}


def optical(key,reader,constants):
    p,files,d,events = images.history(key)
    rec = d.get('recovery')
    if not rec:
        check(not events,'recovery observations before checkpoint')
        return {}
    check(rec['checkpoint']==fixture.checkpoint(d) and rec['observed']==list(events)
          and rec['observed']==['recovery_'+str(i) for i in range(len(events))],'bad checkpoint')
    station = read(HOME/p.parent.name/'registration.json')['station']
    reads = {'arrival':dict(tick=144,digest=d['observations']['arrival']['digest'],
                            seen=seen(d['hold']['arrival']['reply']['facts']))}
    for tag,event in events.items():
        r = d[tag]
        now = event['reply']['current']
        check(event['reply']==r['event']['reply'] and now['transverse']['ids']==[
              reads['arrival']['digest'],r['digest']],'changed recovery input')
        reads[tag] = dict(tick=r['before']['tick'],digest=r['digest'],seen=seen(now['baseline']['facts']))

    def compare(tags,rows):
        frames = []
        for tag,r in zip(tags,rows,strict=True):
            a = photo(p,files,tag,r['digest'])
            reader.reset()
            frames.append(live.eyes.capture(reader,a))
        pair = dict(tags=list(tags),steps=[r['steps'] for r in rows],ids=[r['digest'] for r in rows])
        try:
            proposal = path.approach(frames,rows,station,*constants)
            check(proposal['prefix']==5,'different observed prefix')
        except ValueError as exc:
            return dict(pair,refusal=str(exc))
        return dict(pair,plan=proposal)

    entry = dict(reads=reads,complete=rec['complete'],park=compare(PARK,[d[t] for t in PARK]))
    rows = confirmed(d)
    if rows:
        entry['return'] = compare(rec['observed'][-2:],rows)
    return entry


def predict():
    spec = plan()
    constants = trial.first.reach.constants()[:2]
    with live.sensor.channel(*trial.first.archive.constants()) as reader:
        raw = {k:optical(k,reader,constants) for k in KEYS}
    check(spec==plan(),'changed optical comparison')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def depth_test(rgb,depth,point,k):
    check(np.shape(point)==(3,) and np.isfinite(point).all() and point[2]>0.,'bad ray')
    u,v = np.rint(images.optical.rays(point[None,:],k)[0]).astype(int)
    h,w = depth.shape
    if not (0<u<w-1 and 0<v<h-1):
        return dict(state='outside')
    sub = np.s_[v-1:v+2,u-1:u+2]
    local = depth[sub]
    ok = np.isfinite(local)&(local>0.)
    if ok.sum()<5:
        return dict(state='missing')
    delta = float(1000.*(point[2]-np.median(local[ok])))
    return dict(state=('foreground' if delta>3. else 'behind' if delta< -3. else 'near'),
                gap_mm=delta,metal=bool(images.optical.metal(rgb[sub]).sum()>=5),
                face=bool(images.optical.face(rgb[sub]).sum()>=5))


def certify(pair,nodes,u,v,model):
    if 'plan' not in pair:
        return dict(pair,corroborated=False)
    proposal = pair['plan']
    arc = [model.pose(q) for q in np.linspace(proposal['start_q'],proposal['goal_q'],16)]
    samples = []
    for step in pair['steps']:
        front = nodes[step-1,5,11:13].mean(0)
        end = path.stage.geometry(model,arc[-1],front,u,v)
        alignment = path.stage.alignment(model,arc[-1],front,u,v)
        gap = min(path.clearance(model,pose,front,v) for pose in arc)
        samples.append(dict(step=step,ok=bool(end['ok']),aligned=bool(alignment['admissible']),
                            min_clearance_mm=float(gap)))
    return dict(pair,geometry=samples,corroborated=all(
        s['ok'] and s['aligned'] and s['min_clearance_mm']>=.4 for s in samples))


def grade(raw):
    check(list(raw)==KEYS,'changed cohort')
    model = trial.first.reach.constants()[0]
    rows = {}
    for key,item in raw.items():
        p,files,d,events = images.history(key)
        score = read(HOME/p.parent.name/'recovery/scores.json')[p.name]
        check(bool(item)==bool(d.get('recovery')) and len(events)==len(score['recovery']['shots'])
              and sha(p/'support.npz')==files[p.name+'/support.npz'],'changed support record')
        with np.load(p/'support.npz',allow_pickle=False) as f:
            nodes,u,v = f['nodes'],f['u'],f['v']
        check(nodes.shape==(score['support']['steps'],14,24,3) and np.isfinite(nodes).all(),
              'bad material record')
        row = rows[key] = dict(history=sha256(nodes.tobytes()).hexdigest(),verified=score['verified'])
        if not item:
            check(not score['verified'],'missing verified recovery')
            continue
        check(list(item['reads'])==['arrival',*events] and item['complete']==d['recovery']['complete']
              and item['complete']==('return' in item) and len(nodes)==d['recovery']['steps'],
              'changed support history')
        R,t = images.work.sensor.validate_camera(read(HOME/p.parent.name/'registration.json')['station'])
        row.update(complete=item['complete'],reads={})
        for tag,m in item['reads'].items():
            tick = m['tick']
            source = d['observations'][tag] if tag=='arrival' else d[tag]
            check((tick==144 if tag=='arrival' else tick==source['before']['tick'])
                  and m['digest']==source['digest'],'unsynchronized exposure')
            rgb,z,_ = photo(p,files,tag,m['digest'])
            check(z.shape==images.work.work.SHAPE,'wrong projection')
            rays = {str(c):[depth_test(rgb,z,x,images.K) for x in (nodes[tick-1,4:8,c]-t)@R] for c in RAYS}
            r = row['reads'][tag] = dict(m,rays=rays)
            if tag!='arrival':
                r['spans'] = response.spans(nodes[143],nodes[tick-1])
                moves = [e for e in d['recovery']['increments'] if e['readback'] and e['end']<tick]
                if moves:
                    k = moves[-1]['end']
                    r['readback'] = dict(step=k,spans=response.spans(nodes[143],nodes[k-1]))
        for label in ('park','return'):
            if label not in item:
                continue
            pair = item[label]
            tags = list(PARK) if label=='park' else list(events)[-2:]
            last = 353 if label=='park' else len(nodes)
            check(pair['steps']==[last-1,last] and pair['tags']==tags and pair['ids']==[
                d[k]['digest'] for k in tags],'changed comparison images')
            row[label] = certify(pair,nodes,u,v,model)
    return rows


def coverage(entries):
    measured,projected = {},{}
    for c in map(str,COLUMNS):
        counts = [sum(x['seen'][c]) for x in entries]
        measured[c] = dict(rows=sum(counts),three=sum(n>=3 for n in counts))
    for c in map(str,RAYS):
        xs = [r for x in entries for r in x['rays'][c]]
        check(len(xs)==4*len(entries),'missing rays')
        projected[c] = dict(states=dict(Counter(r['state'] for r in xs)),
            metal_foreground=sum(r['state']=='foreground' and r['metal'] for r in xs),
            face_near=sum(r['state']=='near' and r['face'] for r in xs))
    return dict(photos=len(entries),measured=measured,projected=projected)


def summarize(rows):
    check(list(rows)==KEYS,'incomplete comparison')
    results = {}
    for label in ('park','return'):
        pairs = {k:r[label] for k,r in rows.items() if label in r}
        for key,pair in pairs.items():
            check(('plan' in pair)!=('refusal' in pair) and ('plan' in pair)==('geometry' in pair),
                  'missing verdict')
            if 'plan' in pair:
                p = pair['plan']
                check(p['prefix']==5 and p['steps']==pair['steps'][-1] and p['digests']==pair['ids']
                      and .4<=p['min_clearance_mm'] and 0.<p['travel_mm']<13.
                      and [s['step'] for s in pair['geometry']]==pair['steps'],'invalid plan')
            check(pair['corroborated']==bool('plan' in pair and all(s['ok'] and s['aligned'] and
                  s['min_clearance_mm']>=.4 for s in pair['geometry'])),'unsupported restart')
        proposed = sum('plan' in x for x in pairs.values())
        count = sum(x['corroborated'] for x in pairs.values())
        results[label] = dict(evaluated=len(pairs),proposed=proposed,corroborated=count,
            unsupported=proposed-count,refused={k:x['refusal'] for k,x in pairs.items() if 'refusal' in x})
    check(all(('return' in r)==r.get('complete',False) and not (r['verified'] and 'return' not in r)
              for r in rows.values()),'invalid follow-up')
    viable = [r for r in rows.values() if r['verified'] and r['return']['corroborated']]
    return dict(slots=len(rows),histories=len({r['history'] for r in rows.values()}),
        verified=sum(r['verified'] for r in rows.values()),supported_after_recovery=len(viable),
        distinct_supported=len({r['history'] for r in viable}),pairs=results,
        loaded=coverage([r['reads']['arrival'] for r in rows.values() if 'reads' in r]),
        support=coverage([v for r in rows.values() for k,v in r.get('reads',{}).items() if k!='arrival']),
        executed_third=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
