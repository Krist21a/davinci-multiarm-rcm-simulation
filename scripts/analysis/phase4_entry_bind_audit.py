"""Separate optical replay before grading a sealed closed simulation prefix."""
from copy import deepcopy
from unittest.mock import patch

import phase4_closed_stage_audit as closed
from phase4_closed_stage_audit import read,sha,emit,check,SLOTS,archive,host,shutter,window
import phase4_entry_bind as bind
import phase4_role_sync as sync


def predict(exp,lock,batch):
    out = exp.REPORT
    out.mkdir(exist_ok=False)
    emit(out/'start.json',dict(lock=sha(exp.OUT/'lock.json'),registration=lock['registration.json'],
                               protocol=batch['binding'],sources=batch['acquisition_sources']))
    sensor = exp.sensor
    models,selection = bind.host.parameters()
    predictions = {}
    with (patch.object(sensor,'OUT',exp.OUT),patch.dict(sensor.packet.VIEWS,exp.camera.VIEWS),
          sensor.ADAPTER.run.__globals__['channel']() as pipe,
          bind.host.projected.channel(models,selection) as narrow):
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
    emit(out/'predictions.json',predictions)
    emit(out/'lock.json',{k:sha(out/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(out/'lock.json'),flush=True)


def controls(entry,models,selection):
    def stopped(item):
        try:
            bind.checked(bind.host.Veto(models,selection),item)
        except bind.fsm.Stop:
            return True
        return False
    accepted = not stopped(entry)
    if not accepted:
        return False,0
    cases = [('work','tick',4),('work','mm',.81),('wide','attempt_at_pause',2),
             ('narrow','ready_ms',200.01),('wide','ready_to_reply_ms',200.01)]
    for key,field,value in cases:
        changed = deepcopy(entry)
        changed[key][field] = value
        check(stopped(changed),'negative control accepted')
    check(stopped(dict(entry,narrow_hash=entry['wide_hash'])),'duplicate accepted')
    return True,len(cases)+1


def pair_grade(exp,entry,log,batch,prediction,models,selection):
    obs = log['observations']
    work = bind.credential({t:obs[t] for t in closed.ORDER[:3]})
    accepted = entry['accepted']
    check(entry['work']==work and entry['stamp']==work['stamp'] and entry['sensor']==work['sensor']
          and entry['pose']==batch['binding']['review'] and accepted is entry['committed']
          and entry['returned']==log['station_audit'] and list(entry['frames'])==list(exp.KINDS)
          and (accepted or len(obs)==3 and not log['returned'] and not log['confirmed']),
          'misbound review or continued after refusal')
    exp.at(exp.sensor.validate_camera(entry),batch['review'])
    guards = entry['guards']
    check(len(guards)==5+int(accepted),'missing station guard')
    for i,g in enumerate(guards):
        home = i in (0,len(guards)-1)
        check(set(g['arms'])=={'psm1','psm2','psm3'} and g['arms']==guards[0]['arms'],
              'unverified three-arm station')
        target = batch['station'] if home else entry
        exp.at(exp.sensor.validate_camera(g['actual']),target)
        sync.validate(g['sample'],True,entry['stamp'])
        check(g['pose']==(batch['binding']['camera'] if home else entry['pose']),'wrong ECM joints')
        if not home:
            check(g['actual']=={k:entry[k] for k in ('cam_R','cam_t')}
                  and g['sample']['digest']==guards[1]['sample']['digest'],'different optical station')
    for i,kind in enumerate(exp.KINDS):
        image = entry['frames'][kind]
        exp.receipt(image['shutter'],work['sensor'],work['stamp'],i+1)
        parts = image['parts_ns']
        check(len(parts)==4 and all(type(t) is int and t>0 for t in parts)
              and sum(parts)*1.e-6==image['acquisition_ms']==entry['acquisition_ms'][i]
              and entry[kind]['ready_to_reply_ms' if not i else 'ready_ms']>=sum(parts[2:])*1.e-6,
              'unaccounted image time')
    check(entry['wide_digest']==entry['frames']['wide']['digest']
          and entry['narrow_hash']==entry['frames']['narrow']['digest']
          and entry['elapsed_ms']>=sum(entry['acquisition_ms'])+sum(g['sample']['ns'] for g in guards)*1.e-6
          and abs(entry['processing_ms']-entry['wide']['ready_to_reply_ms']-entry['narrow']['ready_ms'])<1.e-6,
          'different input or incomplete clocks')
    def core(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms')}
    match = (core(entry['wide'])==core(prediction['wide'])
             and entry['narrow']['result']==prediction['narrow']['result']
             and not prediction['narrow']['late'] and prediction['wide']['ready_to_reply_ms']<=200.
             and all(entry[k]==prediction[k] for k in ('wide_hash','narrow_hash')))
    verdict,negative = controls(entry,models,selection)
    check(verdict is accepted,'different commitment')
    return dict(accepted=accepted,matched=match,negatives=negative,wide=entry['wide']['action'],
                reason=entry['wide'].get('reason'),narrow=entry['narrow']['result'].get('decision'),
                discrepancy_mm=work['mm'],stamp=work['stamp'],refusal=entry.get('refusal'),
                acquisition_ms=entry['acquisition_ms'],processing_ms=entry['processing_ms'],
                elapsed_ms=entry['elapsed_ms'],guards=len(guards))


def score(exp,batch,pin):
    out = exp.REPORT
    pred = read(out/'predictions.json')
    models,selection = bind.host.parameters()
    grades = {}
    original = closed.mechanics
    def mechanics(folder,log,result,registered):
        # The camera returns through the original signed pose. Verify against the original home first.
        exp.at(exp.sensor.validate_camera(log['station_audit']),registered['station'])
        return original(folder,log,result,dict(registered,station=log['station_audit']))
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          patch.object(closed,'mechanics',mechanics),exp.wall.channel(archive.constants()) as camera):
        for name in SLOTS:
            folder = exp.OUT/name
            log,result = read(folder/'run.json'),read(folder/'result.json')
            obs = log['observations']
            check(log['restored'] is True and list(log['guard_records'])==list(obs) and obs
                  and result['controller_sha256']==result['physics_sha256']==batch['controllers']['monitored'],
                  'missing shutter or mechanical evidence')
            for i,(tag,row) in enumerate(obs.items(),1):
                exp.lens.validate_session(row['lens'],i)
                check(all(shutter.matches(row['shutter'][k],exp.lens.WORK) for k in ('before','during','after')),
                      'WORK lens mismatch')
                event = log['guard_records'][tag]
                check(event['visits']==[] and len(event['work'])==1,'unverified work guard')
                control,actual = event['ordinary'],event['work'][0]
                sync.validate(control,False,row['stamp'])
                sync.validate(actual,True,row['stamp'])
                check(control['digest']==actual['digest'] and (not row['consumed']
                      or actual['ns']<=row['parts_ns'][0]),'mismatched same-time safety checks')
            grade = grades[name] = closed.audit(folder,batch,camera)
            entry = log.get('pair')
            check(bool(entry)==bool(pred[name])==bool(obs.get('arrival',{}).get('consumed')),'missing first shot')
            grade['binding'] = pair_grade(exp,entry,log,batch,pred[name],models,selection) if entry else None
            check(result['truth']['contact_monitor']['snapshot']==len(obs)+(len(entry['guards']) if entry else 0),
                  'missing safety transaction')
            if entry and not entry['accepted']:
                check(result['outcome']=='rejected' and len(result['moves'])==1
                      and grade['support']['steps']==144,'advanced after veto')
    motion = closed.summarize(grades)
    pairs = [g['binding'] for g in grades.values() if g['binding']]
    passed = bool(motion['passed'] and motion['timely']==motion['replayed']==motion['accurate']==16
                  and len(pairs)==4 and all(p['accepted'] and p['matched'] and p['negatives']==6 for p in pairs))
    timely = sum(p['elapsed_ms']<=200. for p in pairs)
    summary = dict(motion=motion,pairs=len(pairs),accepted=sum(p['accepted'] for p in pairs),
                   replayed=sum(p['matched'] for p in pairs),negatives=sum(p['negatives'] for p in pairs),
                   excursion_timely=timely,binding_passed=passed,passed=passed and timely==4,
                   cut_authority=False,qualification=False,lock=pin,physical=sha(exp.OUT/'lock.json'))
    verify(exp,pin)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(summary,scores=sha(out/'scores.json')))
    print(summary,flush=True)


def verify(exp,pin):
    out = exp.REPORT
    check(sha(out/'lock.json')==pin and read(out/'lock.json')==
          {k:sha(out/(k+'.json')) for k in ('start','predictions')},'different pair predictions')
    plan = read(out/'start.json')
    batch = closed.verify(exp,plan['lock'])
    check(plan==dict(lock=sha(exp.OUT/'lock.json'),registration=sha(exp.OUT/'registration.json'),
                     protocol=batch['binding'],sources=batch['acquisition_sources']),'different predictions')
    return batch


def run(exp,pin,scoring):
    if scoring:
        score(exp,verify(exp,pin),pin)
    else:
        batch = closed.verify(exp,pin)
        predict(exp,read(exp.OUT/'lock.json'),batch)
        closed.verify(exp,pin)
