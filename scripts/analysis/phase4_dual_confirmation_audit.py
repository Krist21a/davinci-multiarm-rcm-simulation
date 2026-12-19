"""Reconstruct every dual observation before reading physical state or awarding recovery."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_dual_confirmation as session
import phase4_repeat_paired_audit as baseline
import phase4_jaw_origin_audit as original
from phase4_jaw_origin_audit import ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS
import phase4_pull_cadence as material
from phase4_split_recovery import packet,camera

LABEL = dict(in_band='quiet',overstretch_veto='outward',would_pull='inward',dispersion='dispersion')
START = 353


def plan(exp,pin):
    root = exp.OUT
    q = root/'recovery'
    config = read(exp.SPEC)
    check(read(root/'registration.json')==exp.registration() and read(root/'lock.json')==exp.seal()
          and sha(q/'lock.json')==pin and read(q/'lock.json')==exp.independent.replay.lock(q)
          and read(q/'start.json')['physical']==sha(root/'lock.json')
          and read(root/'registration.json')['binding']['dual_confirmation']==config,
          'unsealed acquisition or baseline observations')
    sources = [Path(m.__file__) for m in (exp.dual,session,session.reader,session.reader.change,session.reader.interval,
               baseline,original,material,camera,packet,session.wide)]
    return dict(id=exp.ID,config=config,physical=sha(root/'lock.json'),recovery=pin,
        primary=sha(root/'audit/predictions.json'),slots=list(SLOTS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),*sources]})


def evidence(folder,files,filename):
    p = folder/filename
    check(sha(p)==files[folder.name+'/'+filename],'changed evidence')
    return p


def image(folder,files,key,digest):
    with np.load(evidence(folder,files,key+'.npz'),allow_pickle=False) as f:
        check(f.files==['rgb','depth','valid'],'unexpected observation channels')
        frame = tuple(f[k] for k in f.files)
    check(camera.optics.fingerprint(frame)==digest and np.array_equal(frame[1]>0.,frame[2]),'changed image')
    for x in frame:
        x.flags.writeable = False
    return frame


def schedule(d):
    rec = d['recovery']
    keys = rec['observed']
    check(0<len(keys)<=8 and keys==['recovery_'+str(i) for i in range(len(keys))]
          and list(d['dual_evidence'])==keys,'missing dual observation')
    result = [(k,session.key(j),j) for j,k in enumerate(keys,1)]
    for n in (2,3):
        for i in session.LATE:
            tag = session.bridge.chain.tags(n)[i]
            if tag in d:
                result.append((tag,'dual_'+tag,10*n+i))
    check({k for k in d if k.startswith(('dual_','split_wide_'))}==
          {'dual_evidence',session.key(0),*(b for _,b,_ in result)},'different shutters')
    return result


def content(view):
    return {k:v for k,v in view.items() if k!='ms'}


def observe(folder,files,axes,radii):
    d = read(evidence(folder,files,'run.json'))
    entry = d['observations']['arrival']
    check(axes==entry['call']['result'] and axes['digest']==entry['digest'] and entry['steps']==144
          and d['second_park']['steps']==START,'different measured axis or origin')
    def pixels(k):
        return image(folder,files,k,d[k]['digest'])
    refs = [image(folder,files,'arrival',entry['digest']),pixels('second_park'),pixels(session.key(0))]
    loaded = d['hold']['arrival']['reply']
    rows = {}
    for hd,tag,j in schedule(d):
        value = session.read_pair(axes,loaded,[*refs,pixels(hd),pixels(tag)],radii)
        row = dict(wide=tag,serial=j,view=value)
        if hd in d['dual_evidence']:
            prior = d['dual_evidence'][hd]
            accepted = session.match(d[hd].get('decision'),value)
            check(content(prior['view'])==content(value) and prior['accepted']==accepted
                  and prior['wide']==tag and prior['tick']==d[hd]['steps'],'failed optical replay')
            row['accepted'] = accepted
        rows[hd] = row
    return rows


def predict(exp,pin):
    out = exp.OUT/'dual'
    spec = plan(exp,pin)
    check(not (exp.OUT/'recovery/scores.json').exists(),'already graded')
    out.mkdir(exist_ok=False)
    emit(out/'start.json',spec)
    primary = read(exp.OUT/'audit/predictions.json')
    files = read(exp.OUT/'lock.json')
    rows = {}
    for name in SLOTS:
        rows[name] = observe(exp.OUT/name,files,primary[name]['work']['arrival']['result'],spec['config']['radii'])
        print('replayed',name,len(rows[name]),flush=True)
    check(plan(exp,pin)==spec,'changed replay inputs')
    emit(out/'predictions.json',rows)
    emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


def verify(exp,pin):
    out = exp.OUT/'dual'
    spec = read(out/'start.json')
    check(sha(out/'lock.json')==pin and read(out/'lock.json')==lock(out)
          and plan(exp,spec['recovery'])==spec and list(read(out/'predictions.json'))==list(SLOTS),
          'unsealed dual evidence')
    return spec


def prefix(exp,name,d):
    cfg = read(exp.SPEC)
    control = cfg['controls'][SLOTS.index(name)]
    old = {p.ID:p for p in (exp.previous,exp.parent_run)}[control]
    with patch.object(baseline,'exp',old):
        result = baseline.prefix(exp,name,d)
    a,b = (read(evidence(m.OUT/name,read(m.OUT/'lock.json'),'result.json')) for m in (old,exp))
    n = result['steps']
    check(n==len(a['monitor']) and n>=START and len(b['monitor'])>=START,
          'unverified paired history')
    old_score = read(HOME/control/'recovery/scores.json')[name]
    check(old_score['recovery']['injected'] and old_score['support']['steps']==n,'wrong active parent')
    flags = result['flags']
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 physics=a['physics_sha256']==b['physics_sha256']==a['controller_sha256']==b['controller_sha256'])
    result.update(source=control,matched=all(flags.values()),old_confirmed=old_score['recovery']['confirmed'],
                  old_restart=old_score['recovery']['restarted'],old_closures=old_score['closures'])
    return result


def summarize_baseline(rows,batch):
    result = baseline.base.summarize(rows,batch)
    for r in rows.values():
        p = r['prefix']
        check(all(p['flags'].values())==p['matched'] and p['steps']+p['additional_steps']==r['support']['steps']
              and p['flags']['pixels']==(not p['mismatched']) and r['recovery']['injected'],
              'invalid active pairing')
        for k,s in r['stationary'].items():
            check(k in ('third_confirm','fourth_confirm') and s['accepted']==r['hold'][k]['functional']
                  and s['verified']==bool(s['accepted'] and len(s['material'])==5 and
                     all(x and x['agrees'] for x in s['material'].values()) and r['hold'][k]['verified']
                     and r['hold'][k.replace('_confirm','_near')]['verified']),'wrong stationary proof')
    return dict(result,matched=sum(r['prefix']['matched'] for r in rows.values()),independent_trials=0,
                paired_auditor=sha(Path(__file__)))


def score(exp,pin):
    spec = verify(exp,pin)
    check(not (exp.OUT/'recovery/scores.json').exists(),'repeated scoring')
    with patch.multiple(baseline,prefix=prefix,summarize=summarize_baseline):
        baseline.score(exp,spec['recovery'])


def shutter(d,r,files,name,hd,key,serial):
    v = d[key]
    target = d['third']
    source = d[hd]
    tick,stamp = source['steps'],source['stamp']
    p,lens = v['before'],v['lens']
    check(v['paired_digest']==source['digest'] and v['hd']==hd and v['serial']==serial
          and stamp==r['monitor'][tick-1]['time_s'] and abs(stamp-target['stamp']-.05*(tick-START))<1.e-7
          and p==v['after'] and v['clock']==camera.assess(True,v['clock']['ms'])
          and v['sha256']==files[name+'/'+key+'.npz'],'unbound paired shutter')
    if serial<5:
        at = camera.feedback.Exposure(**dict(v['instant'],ecm=tuple(v['instant']['ecm'])))
        check(at.epoch==0 and at.ecm==packet.HOME and at.tick==tick and at.stamp==stamp
              and at.sensor==target['sensor'] and v['entropy']==[d['seed'],353,serial],'stale shutter')
        pose = camera.check_proof(p,at,target['render_targets']['wide'])
    else:
        check(v['steps']==tick and v['stamp']==stamp and v['entropy']==[d['seed'],463,serial],
              'unbound supplemental shutter')
        session.wide.validate(p,target,stamp)
        matrix = np.asarray(p['head']).reshape(3,4)
        pose = matrix[:,:3],matrix[:,3]
    check(packet.s.station(pose)==target['returned']==d['station_audit'] and lens['start']==stamp
          and lens['restored'] is True and packet.base.matches(lens['original'],packet.REVIEW)
          and packet.base.matches(lens['wide'],packet.FIELD) and lens['wide']==[*p['size'],p['angle']]
          and packet.base.matches(lens['final'],tuple(lens['original'])),'camera changed')
    return v['clock']['ms']


def grade(exp,name,pred,b):
    files = read(exp.OUT/'lock.json')
    folder = exp.OUT/name
    d,r = [read(evidence(folder,files,k+'.json')) for k in ('run','result')]
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp,u = f['nodes'],f['tcp'],f['u']
    rec = b['recovery']
    seq = schedule(d)
    check(list(pred)==[hd for hd,_,_ in seq] and len(nodes)==len(tcp)==b['support']['steps']
          and rec['injected'] and len(d['dual_evidence'])==len(rec['shots']) and
          all(a['failures']==a['collision_blocks']==0 and a['max_drift_m']<=.0005 for a in r['rcm'])
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and r['outcome']==b['outcome'],
          'unexpected motion, observation or shutdown')
    park = session.key(0)
    origin_ms = shutter(d,r,files,name,'second_park',park,0)
    ids = [d['observations']['arrival']['digest'],d['second_park']['digest'],d[park]['digest']]
    initial = tcp[START-1]
    rows = []
    for i,(hd,key,j) in enumerate(seq):
        v,at = pred[hd],d[hd]['steps']
        shot_ms = shutter(d,r,files,name,hd,key,j)
        image_pair = [d[hd]['digest'],d[key]['digest']]
        check(v['wide']==key and v['serial']==j and v['view']['images']==ids[:3]+image_pair
              and len(set(ids+image_pair))==len(ids)+2 and at>(rows[-1]['tick'] if rows else START),
              'stale or mismatched image')
        ids.extend(image_pair)
        view = v['view']
        truth = material.spans(nodes[START-1],nodes[at-1])
        absolute = material.spans(nodes[143],nodes[at-1])
        measured = {m:view['measurements'][m]['mm'] for m in session.reader.interval.SOURCES}
        est = session.reader.interval.screen(measured,read(exp.SPEC)['radii'])
        check(est==view['uncertainty'] and not view['authority'] and view['missing']==4,
              'changed uncertainty or negative control')
        label = est['labels']['combined']
        arms = (1000.*((tcp[at-1,:,:,3]-initial[:,:,3])@u)*[1.,-1.]).tolist()
        geometry = sha256(np.ascontiguousarray(nodes[[143,START-1,at-1]]).tobytes()).hexdigest()
        item = dict(tag=hd,tick=at,images=image_pair,geometry=geometry,relative=truth,loaded=absolute,
                    inward_mm=arms,estimates=measured,intervals=est,label=label,wide_ms=shot_ms,
                    read_ms=view['ms'],correct=label==LABEL[truth['full']['action']])
        if hd in d['dual_evidence']:
            recorded = d['dual_evidence'][hd]
            shot = rec['shots'][i]
            decision = shot.get('decision')
            accepted = session.match(decision,view)
            check(shot['tick']==at and accepted==recorded['accepted']==v['accepted'] and
                  content(view)==content(recorded['view']) and recorded['elapsed_ms']>0. and
                  d[hd]['consumed']==shot['consumed']==bool(decision) and
                  (accepted or (i+1==len(seq) and not rec['restarted'] and len(nodes)==at)),
                  'rejected observation followed by motion or changed endorsement')
            motion = decision and decision['transition']=='RECOVER_TENSION'
            events = [a for a in rec['events'] if a['start']>=at and
                      a['start']<(d[seq[i+1][0]]['steps'] if i+1<len(seq) else len(nodes)+1)]
            check(len(events)==(len(decision['micro_m'])*2 if motion and accepted else 0) and
                  all(t['readback'] and t['accepted'] for t in events),'unverified or unexpected recovery')
            item.update(local=shot['measured']['action'],transition=decision['transition'] if decision else None,
                accepted=accepted,requested_mm=decision['requested_m']*1000. if motion else 0.,
                elapsed_ms=recorded['elapsed_ms'],events=len(events))
        else:
            check(rec['restarted'] and 'accepted' not in v and hd in b['hold'] and
                  np.array_equal(tcp[at-1],tcp[rec['end']-1]),'unconfirmed continuation')
            item.update(local=b['hold'][hd]['action'],consumed=d[hd]['consumed'])
        rows.append(item)
    if rec['restarted']:
        session.confirmed(d)
    return dict(rows=rows,origin_ms=origin_ms,first=ids[:3],prefix=b['prefix'],restarted=rec['restarted'],
                local_verified=rec['confirmed'],steps=len(nodes),support=b['support'],closures=b['closures'],
                error=b['error'],lost=b['damage']['lost'],verified=b['verified'],released=b['released'],
                withdrawn=b['withdrawn'],exact=b['damage']['exact'],off_axis=len(b['damage']['off_centre']))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing attempts')
    recovery,late = [],[]
    restarts = pairs = original = 0
    for item in rows.values():
        seq = [v for v in item['rows'] if 'accepted' in v]
        after = [v for v in item['rows'] if 'accepted' not in v]
        p = item['prefix']
        check(item['rows']==seq+after and [v['tag'] for v in seq]==['recovery_'+str(i) for i in range(len(seq))]
              and 0<len(seq)<=8 and p['matched']==all(p['flags'].values()) and
              (not after or item['restarted']) and p['steps']+p['additional_steps']==item['steps'],
              'invalid paired history')
        original += int(p['matched'])
        ids = item['first']+[k for x in item['rows'] for k in x['images']]
        check(len(ids)==len(set(ids)) and all(x['label']==x['intervals']['labels']['combined'] and
              x['correct']==(x['label']==LABEL[x['relative']['full']['action']]) for x in item['rows']),
              'reused frame or different class')
        for x in seq:
            request = x['transition']=='RECOVER_TENSION'
            check((x['events']>0)==(request and x['accepted']) and (x['requested_mm']>0.)==request and
                  (not x['accepted'] or x['label']==('inward' if request else 'quiet')),
                  'unverified motion or resumption')
        if item['restarted']:
            a,b = seq[-2:]
            check(a['tick']+1==b['tick'] and a['transition']=='CONFIRM_SECOND_READ'
                  and b['transition']=='COMPLETE' and all(x['accepted'] for x in seq)
                  and a['label']==b['label']=='quiet','missing dual confirmation')
            restarts += 1
            pairs += int(item['local_verified'] and a['correct'] and b['correct'])
        recovery.extend(seq)
        late.extend(after)
    def metrics(samples):
        return dict(n=len(samples),correct=sum(x['correct'] for x in samples),
            unique_material=len({x['geometry'] for x in samples}),
            false_motion=sum(not x['correct'] and x['label'] in ('inward','outward') for x in samples),
            unknown=sum(x['label']=='unresolved' for x in samples),
            false_quiet=sum(not x['correct'] and x['label']=='quiet' for x in samples),
            within_200_ms=sum(x['read_ms']<=200. for x in samples))
    exact = all(x['correct'] for x in recovery)
    same_restarts = all(x['restarted']==x['prefix']['old_restart'] for x in rows.values())
    complete = all(x['verified'] and x['withdrawn'] and x['released'] and x['lost']==18 and
                   x['closures']==4 and x['exact'] and x['off_axis']==0 for x in rows.values())
    return dict(attempts=len(rows),matched=original,recovery=metrics(recovery),later=metrics(late),
        endorsed_requests=sum(v['events']>0 for v in recovery),
        baseline_refusals=sum(v['transition'] is None for v in recovery),
        extra_vetoes=sum(v['transition'] is not None and not v['accepted'] for v in recovery),
        combined_200_ms=sum(v['elapsed_ms']<=200. for v in recovery),negatives=4*(len(recovery)+len(late)),
        restarted=restarts,paired_confirmations=pairs,same_restarts=same_restarts,
        matched_check=original==4 and same_restarts and pairs==restarts==2 and exact,
        complete=complete,withdrawn=sum(v['withdrawn'] for v in rows.values()),
        off_axis=sum(v['off_axis'] for v in rows.values()),
        steps=sum(v['steps'] for v in rows.values()),third=sum(v['closures']>=3 for v in rows.values()),
        fourth=sum(v['closures']==4 for v in rows.values()),released=sum(v['released'] for v in rows.values()),
        verified=sum(v['verified'] for v in rows.values()),qualification=False,independent_trials=0)


def compare(exp,pin):
    root = exp.OUT
    p,q = root/'dual',root/'recovery'
    spec = verify(exp,sha(p/'lock.json'))
    recorded = read(q/'scores.json')
    report = summarize_baseline(recorded,read(root/'registration.json'))
    check(pin==sha(q/'summary.json') and read(q/'summary.json')==dict(report,physical=spec['physical'],
          lock=spec['recovery'],scores=sha(q/'scores.json'),scorer=sha(Path(exp.independent.__file__)),
          timing=sha(Path(exp.independent.timing.__file__))) and not (p/'scores.json').exists(),
          'unverified original recovery or repeated score')
    pred = read(p/'predictions.json')
    rows = {name:grade(exp,name,pred[name],recorded[name]) for name in SLOTS}
    summary = summarize(rows)
    check(summary['verified']==report['verified'] and summary['restarted']==report['resumed'] and
          summary['endorsed_requests']==report['active_requests'] and sha(q/'summary.json')==pin and
          read(p/'lock.json')==lock(p) and exp.seal()==read(root/'lock.json'),'changed evidence')
    emit(p/'scores.json',rows)
    emit(p/'summary.json',dict(summary,lock=sha(p/'lock.json'),scores=sha(p/'scores.json'),recovery_pin=pin))
    print('seal',sha(p/'summary.json'),flush=True)
