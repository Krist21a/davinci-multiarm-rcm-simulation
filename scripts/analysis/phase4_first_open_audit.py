"""Replay all stationary and closed exposures before reading the tool and support sidecars."""
from unittest.mock import patch

import numpy as np

import phase4_entry_bind_audit as audit
import phase4_first_stage_audit_v2 as stage
import phase4_entry_bind as bind
from phase4_closed_stage_audit import (check,read,sha,emit,archive,host,shutter,window,optics,
                                       pairs,grip,SLOTS,geo,reach)
import phase4_first_open as gate
import phase4_open_window as optical


def frame(folder,name,pin):
    path = folder/(name+'.npz')
    check(sha(path)==pin,'unbound WORK')
    with np.load(path,allow_pickle=False) as z:
        check(z.files==['rgb','depth','valid'],'non-optical fields')
        return host.packet.packet('work',tuple(z[k] for k in z.files))


def predict(exp,pin):
    batch = audit.closed.verify(exp,pin)
    lock = read(exp.OUT/'lock.json')
    out = exp.REPORT
    out.mkdir(exist_ok=False)
    emit(out/'start.json',dict(lock=sha(exp.OUT/'lock.json'),registration=lock['registration.json'],
                               protocol=batch['binding'],sources=batch['acquisition_sources']))
    sensor = exp.sensor
    models,selection = bind.host.parameters()
    predictions = {}
    with (patch.object(sensor,'OUT',exp.OUT),patch.dict(sensor.packet.VIEWS,exp.camera.VIEWS),
          sensor.ADAPTER.run.__globals__['channel']() as pipe,
          exp.entry.roi.channel(models,selection) as narrow):
        for name in SLOTS:
            folder = exp.OUT/name
            entry = read(folder/'run.json').get('pair')
            predictions[name] = None
            if not entry:
                continue
            bind.reset(pipe,narrow)
            def pixels(kind):
                return sensor.load(folder,'arrival',1,kind,entry['frames'],lock)
            wide = pixels('wide')
            rgb,z = bind.response.mapped(wide[0]),wide[1]
            R,t = sensor.validate_camera(entry)
            row = bind.host.wide_read(pipe,(rgb,z),(0,4),True,dict(R=R,t=t))
            row.update(post_bite_mm=None)
            check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),'replay commitment')
            detail = pixels('narrow')
            predictions[name] = dict(wide=row,wide_hash=bind.host.optics.fingerprint((rgb,z)),
                                     narrow=narrow.read(detail),narrow_hash=bind.host.optics.fingerprint(detail))
    with (patch.dict(host.packet.VIEWS,work=window.VIEW),exp.entry.wall.channel(archive.constants()) as closed,
          optical.channel(archive.constants()) as opened):
        for name in SLOTS:
            folder = exp.OUT/name
            log = read(folder/'run.json')
            bundle = predictions[name] = dict(pair=predictions[name],work={},open=None)
            closed.reset()
            for tag in log['captures']:
                arrays = frame(folder,tag,lock[name+'/'+tag+'.npz'])
                bundle['work'][tag] = closed.read(arrays)
            if 'open' in log:
                opened.reset()
                arrays = frame(folder,'open',lock[name+'/open.npz'])
                bundle['open'] = opened.read(arrays)
    audit.closed.verify(exp,pin)
    emit(out/'predictions.json',predictions)
    emit(out/'lock.json',{k:sha(out/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(out/'lock.json'),flush=True)


def mechanics(folder,log,r,batch):
    check(r['batch_sha256']==sha(folder.parent/'registration.json')==log['registration_sha256']
          and r['run_sha256']==sha(folder/'run.json') and r['dedicated']['exited']
          and r['dedicated']['ports_free'] and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and log['slot']==folder.name and log['authorized'] is False and log['closures']==0
          and log['mode']=='visual_first_open_only' and not log['returned'] and not log['confirmed']
          and not r['tissue']['cut_events'] and not r['tissue']['cut'] and not r['tissue']['seam_releases']
          and log['spent'] is bool(log.get('opening',{}).get('issued')) and log['closed'] is not log['spent']
          and log['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and len(r['moves'])<=3,'invalid live fixture')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        frame = geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])>=128
          and pairs.joint.digest(nodes,tcp,*frame[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name],'changed preload')
    stats = grip.verify_support(r,nodes,frame) if len(nodes)>128 else dict(steps=len(nodes))
    unchanged = read(folder/'uncut.json')==read(folder/'final.json')
    alarms = [a for a in r['rcm'] if a['failures'] or a['collision_blocks'] or a['max_drift_m']>.0005]
    healthy = all(all(h['state']=='stable' for h in m['health'].values()) for m in r['monitor'])
    check(not r['tissue']['torn'] and unchanged and not alarms and healthy,'mechanical violation')
    return stats,nodes,frame


class Locked:
    def __init__(self,pred):
        self.pred = pred

    def reset(self):
        self.replies = iter(self.pred.values())

    def read(self,inputs):
        row = next(self.replies)
        check(row['result']['digest']==optics.fingerprint(inputs),'swapped WORK')
        return row


def guard(exp,event,row):
    check(len(event['work'])==1,'unverified WORK guard')
    control,actual = event['ordinary'],event['work'][0]
    exp.sync.review.validate(control,False,row['stamp'])
    exp.sync.review.validate(actual,True,row['stamp'])
    check(control['digest']==actual['digest'] and actual['ns']<=row['parts_ns'][0],
          'changed same-time safety inputs')


def opening(exp,folder,batch,log,r,pred):
    arm = log['opening']
    obs = log['observations']
    last = obs['settled']
    ticket = gate.proposal(log['pair'],obs,last['stamp'],last['q'])
    row = log['open']
    shot = row['shutter']
    stamp = row['stamp']
    meta = r['checkpoints']['visual_open']
    check(arm['ticket']==ticket and arm['value']==.5 and arm['issued'] and log['spent']
          and len(r['moves'])==3 and all(m['closed'] and m['accepted'] for m in r['moves'])
          and arm['steps']==row['steps']==len(r['monitor'])==gate.AT_OPEN
          and abs(stamp-last['stamp']-.15)<1.e-7 and row['q']==ticket['q']
          and np.allclose(row['jaws'],.5,atol=1.e-6,rtol=0.)
          and arm['stamp']==stamp==meta['t']==r['monitor'][-1]['time_s']
          and not meta['closures'] and not meta['edges']['newly_dead_edges']
          and row['jaws']==arm['after']['psm2']['joints'] and not log['ready']
          and shot['sensor']==last['shutter']['sensor'],'incorrect stationary opening')
    gate.stationary(arm['before'],arm['after'])
    shutter.validate(shot,shot['sensor'],stamp,9,'work')
    exp.lens.validate_session(row['lens'],9)
    check(all(shutter.matches(shot[k],exp.lens.WORK) for k in ('before','during','after')),'wrong WORK pose')
    arrays = frame(folder,'open',row['sha256'])
    call = row['call']
    token = optics.fingerprint(arrays)
    check(token==row['digest']==call['result']['digest']==pred['result']['digest']
          and token not in ticket['exposures']+ticket['review']
          and len(row['parts_ns'])==6 and min(row['parts_ns'])>0
          and row['ms']==sum(row['parts_ns'])*1.e-6 and 0.<call['ms']<=row['parts_ns'][3]*1.e-6,
          'open capture mismatch')
    guard(exp,log['open_guard'],row)
    model,_,_ = reach.constants()
    matched = pred['result']==call['result'] and not pred['late']
    decision = None
    try:
        decision = gate.inspect(row,ticket,last['decision']['entrance'],model,batch['station'])
    except ValueError:
        check(not row['consumed'],'invalid open reading accepted')
    check(decision==row['decision'] and row['consumed'] is gate.valid(decision,row['ms'])
          and (row['consumed'] and log['state']=='OPEN_HELD_FOR_SCORING' and r['outcome']=='completed'
               and r['phase']=='complete' and r['passed'] or not row['consumed'] and r['outcome']=='rejected'),
          'opening verdict mismatch')
    side = log['open_sidecar']
    check(side['stamp']==stamp,'stale open score')
    actual = geo.array(side['tcp'],(3,4))[:,3]
    earlier = geo.array(log['scoring_sidecars']['settled']['tcp'],(3,4))[:,3]
    R,t = exp.sensor.validate_camera(log['station_audit'])
    movement = float(np.linalg.norm(actual-earlier)*1000.)
    errors = {}
    packet = pred['result']
    for key in ('rough_m','tip_m'):
        if packet.get(key) is not None:
            errors[key] = float(np.linalg.norm(R@geo.array(packet[key],(3,))+t-actual)*1000.)
    good = (matched and row['consumed'] and errors.get('rough_m',1.)<=.4 and errors.get('tip_m',1.)<.05)
    return dict(passed=good,accepted=row['consumed'],reason=row.get('refusal'),matched=matched,
                jaw=packet.get('jaw'),observed=packet.get('observed',False),width=packet.get('width'),
                samples=packet.get('samples'),decision=decision,ms=row['ms'],reader_ms=call['ms'],
                parts_ns=row['parts_ns'],coarse_mm=errors.get('rough_m'),tip_mm=errors.get('tip_m'),
                tcp_displacement_mm=movement,stamp=stamp)


def grade_slot(exp,name,batch,pred,models,selection,runtime):
    folder = exp.OUT/name
    log,r = read(folder/'run.json'),read(folder/'result.json')
    obs = log['observations']
    stage.receipts(log)
    exp.at(exp.sensor.validate_camera(log['station_audit']),batch['station'])
    check(list(log['guard_records'])==list(obs)==list(pred['work']) and obs and r['controller_sha256']==
          r['physics_sha256']==batch['controllers']['monitored'],'missing mechanical evidence')
    for tag,row in obs.items():
        event = log['guard_records'][tag]
        check(event['visits']==[],'unexpected secondary station')
        if 'parts_ns' in row:
            guard(exp,event,row)
        else:
            check(not row['consumed'] and len(event['work'])==1,'missing closed clock')
            exp.sync.review.validate(event['ordinary'],False,row['stamp'])
            exp.sync.review.validate(event['work'][0],True,row['stamp'])
            check(event['work'][0]['digest']==event['ordinary']['digest'],'guard mismatch')
    pair = log.get('pair')
    check(bool(pair)==bool(pred['pair'])==bool(obs.get('arrival',{}).get('consumed')),'missing first shot')
    grade = stage.original.audit(folder,batch,Locked(pred['work']),runtime)
    grade['binding'] = audit.pair_grade(exp,pair,log,batch,pred['pair'],models,selection) if pair else None
    if not pair or not pair['accepted']:
        check(r['outcome']=='rejected' and len(r['moves'])<=1 and len(obs)<=3
              and not grade['approached'] and grade['support']['steps']<=144,'advanced after refusal')
    check(bool(log.get('open'))==bool(pred['open'])==log['spent']
          and r['truth']['contact_monitor']['snapshot']==len(obs)+int(log['spent'])+
          (len(pair['guards']) if pair else 0),'missing safety transaction')
    grade['opening'] = opening(exp,folder,batch,log,r,pred['open']) if log['spent'] else None
    if not log['spent']:
        check(r['outcome']=='rejected' and grade['support']['steps']<=177
              and not log.get('opening',{}).get('issued'),'invalid stop before opening')
    return grade


def summarize(grades):
    check(list(grades)==SLOTS,'missing condition')
    prefix = stage.original.summarize(grades)
    pairs = [g['binding'] for g in grades.values() if g['binding']]
    opened = [g['opening'] for g in grades.values() if g['opening']]
    commits = sum(p['accepted'] and p['matched'] and p['negatives']==6 for p in pairs)
    timely = sum(p['elapsed_ms']<=200. for p in pairs)
    valid = sum(o['passed'] for o in opened)
    ready = (commits==4 and prefix['shots']==prefix['replayed']==prefix['timely']==prefix['accurate']==32
             and prefix['support_steps']==720 and not prefix['closures'] and prefix['static_passed']==8
             and prefix['near']==prefix['near_accurate']==prefix['q5_directions']==prefix['optical']==16
             and prefix['projected']==prefix['exact']==prefix['intact']==8 and not prefix['off_centre']
             and prefix['min_room_mm']>0. and prefix['longest_mm']<=3. and valid==4)
    return dict(closed_prefix=prefix,pairs=len(pairs),commits=commits,matched=sum(p['matched'] for p in pairs),
                negatives=sum(p['negatives'] for p in pairs),excursion_timely=timely,
                opened=len(opened),replayed=sum(o['matched'] for o in opened),
                timely=sum(o['ms']<=200. for o in opened),verified=valid,stationary_passed=ready,
                passed=ready and timely==4,advance_authority=False,cut_authority=False,
                qualification=False,new_families=0)


def score(exp,pin):
    batch = audit.verify(exp,pin)
    out = exp.REPORT
    predictions = read(out/'predictions.json')
    check(list(predictions)==SLOTS,'changed replay coverage')
    models,selection = bind.host.parameters()
    runtime = stage.native.LuaRuntime()
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          patch.multiple(stage.original,mechanics=mechanics,Sequence=stage.control.Sequence)):
        grades = {n:grade_slot(exp,n,batch,predictions[n],models,selection,runtime) for n in SLOTS}
    report = summarize(grades)
    audit.verify(exp,pin)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(report,lock=pin,scores=sha(out/'scores.json'),physical=sha(exp.OUT/'lock.json')))
    print(report,flush=True)
