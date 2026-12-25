"""Rebuild the third-stroke interlocks from archived pixels before consulting contact or damage."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_bite_v3 as trial
import phase4_field_bite_feedback_audit as audit
import phase4_field_bite_feedback as feedback
import phase4_field_stage_replay as stage
from run_phase4_field_bite_v3 import (ROOT,HOME,DATA,SLOTS,read,sha,check,emit,previous,task)
import phase4_field_bite as transfer
import phase4_field_open_support as compare
from phase4_field_stage_replay import (arrival,parent,camera,lock,view,verified_file,crop,full_wall,
                                       s,KEYS,support,prior)
from phase4_field_bite import NAMES,STEPS

ID = 'phase4_field_bite_replay_v3'
OUT = DATA/ID
FIELD = trial.OUT/'field'


def plan(pin):
    check(sha(trial.SPEC)==trial.PIN and sha(FIELD/'lock.json')==pin and read(FIELD/'lock.json')==lock(FIELD)
          and read(FIELD/'start.json')['physical']==sha(trial.OUT/'lock.json')
          and trial.seal()==read(trial.OUT/'lock.json'),'changed episode')
    modules = (trial,audit,arrival,prior,transfer,transfer.old,stage,stage.audit,full_wall,s,s.live,task,
               task.eyes,task.eyes.work,parent,view,support,transfer.timeline,transfer.progress,audit.chain,audit.history,
               compare,feedback,audit.earlier)
    sources = [Path(__file__),task.WORKER,*[Path(x.__file__) for x in modules]]
    return dict(id=ID,source=pin,physical=sha(trial.OUT/'lock.json'),spec=trial.PIN,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        design=read(trial.SPEC)['assessment'],
        diagnostic='Compare original and same-angle support at shutter 25. Independently check both post images.',
        independent_trials=0,authority=False,qualification=False)


def pixels(n,d,files,k,shape):
    f = verified_file(trial.OUT,n,files,k+'.npz')
    with np.load(f,allow_pickle=False) as data:
        check(data.files==['rgb','depth','valid'],'unexpected image inputs')
        rgb,z,valid = arrays = tuple(data[x] for x in data.files)
    check(d[k]['sha256']==files[n+'/'+k+'.npz'] and rgb.shape==shape+(3,) and z.shape==valid.shape==shape
          and np.array_equal(z>0.,valid) and camera.optics.fingerprint(arrays)==d[k]['digest'],
          'unverified image')
    for a in arrays:
        a.flags.writeable = False
    return arrays


def frames(n,d,files,row,wall,ask,model):
    cycle = d.get('camera_stroke')
    keys = [k for k in NAMES if k in d]
    check(keys==list(NAMES[:len(keys)])==[k for k in NAMES if k+'_work' in d]
          and keys==list((cycle or {}).get('images',{}))==list((cycle or {}).get('hold',{})),
          'incomplete stroke evidence')
    if not cycle:
        return {}
    proof = row['placement']['staged']['proof']
    check(proof==cycle['proof'] and cycle['approach']==row['remote']['choice']['selected'],'wrong plan')
    folder = trial.OUT/n
    station = row['remote']['items'][KEYS[-1]]['row']
    reference = crop(folder,files,'arrival',d['observations']['arrival']['digest'])
    out = {}
    for i,k in enumerate(keys):
        window = k+'_work'
        native = pixels(n,d,files,k,(1440,1920))
        work = pixels(n,d,files,window,(1088,1152))
        shot = d[k]
        witness = d[window]
        tag = shot['native']
        check(witness['steps']==shot['steps']==STEPS[i] and witness['stamp']==shot['stamp']
              and witness['digest']==shot['work_digest'] and witness['shutter']==shot['shutter']
              and tag['entropy']==[d['seed'],transfer.STREAM,8+i] and tag['valid']==int(native[2].sum())
              and tag['initial']['target']==d['third']['render_targets']['wide'],'unsynchronized capture')
        with patch.dict(audit.old.shutter.VIEWS,work=audit.old.window.VIEW):
            audit.old.shutter.validate(witness['shutter'],d['third']['sensor'],shot['stamp'],25+i,'work')
        s.session(witness['lens'],25+i)
        transfer.optics(tag,shot,8+i,station)
        wall.reset()
        image = task.eyes.capture(wall,native)
        live = cycle['images'][k]
        check(image['result']==live['result'] and live['result']['digest']==shot['digest'],
              'different native reading')
        previous_frame = ('second_open',NAMES[0]+'_work','second_park',NAMES[2]+'_work')[i]
        last = crop(folder,files,previous_frame,d[previous_frame]['digest'])
        _,_,event = support.read(ask,reference,last,work,True)
        comparison = None
        if i==0:
            old = cycle.get('opening_recheck')
            check(bool(old)==compare.eligible(event)==feedback.eligible(event),'changed recovery schedule')
            baseline = stage.hold(event,old['baseline'] if old else cycle['hold'][k])
            windows = {tag:crop(folder,files,tag+'_window',d[tag+'_window']['digest']) for tag in transfer.STAGE}
            comparison = compare.alternate(ask,reference,windows,work,event,shot,row['placement'],
                                           image,proof,station,model)
            comparison['original'] = baseline
            if old:
                result = feedback.same_angle(ask,reference,windows,work,event,shot,d['placement'])
                check(old['accepted']==result['accepted']==comparison['pair'] and
                      list(old['events'])==list(transfer.STAGE),'unmatched recovery')
                for tag,candidate in result['events'].items():
                    readback = stage.hold(candidate,old['events'][tag])
                    alternative = comparison['candidates'][tag]
                    check(readback==dict(alternative,timing=readback['timing']),'different recovered span')
                if result['accepted']:
                    event = result['events'][transfer.STAGE[-1]]
                    check(cycle['hold'][k]==old['events'][transfer.STAGE[-1]],'wrong support selection')
            comparison['used'] = bool(old and old['accepted'])
        evidence = stage.hold(event,cycle['hold'][k])
        reason,decision = None,None
        try:
            local = {j:v for j,v in shot.items() if j not in ('decision','reason','consumed')}
            local['consumed'] = False
            seen = {tag:z['image'] for tag,z in out.items()}
            sample = dict(proof=proof,hold={k:event},images=seen)
            decision = feedback.decide(local,image,sample,i,station,model,d.get(NAMES[2]))
            check(not local['consumed'],'mutated receipt')
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            reason = str(exc)
        check(shot['consumed']==(reason is None) and reason==shot.get('reason')
              and decision==shot.get('decision'),'different optical verdict')
        out[k] = dict(step=STEPS[i],serial=25+i,stamp=shot['stamp'],work=witness['digest'],
                      image=image,live_ms=live['ms'],support=evidence,decision=decision,reason=reason)
        if i==0:
            out[k]['comparison'] = comparison
    return out


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists() and not (FIELD/'scores.json').exists(),'predict before scoring')
    files = read(trial.OUT/'lock.json')
    batch = read(trial.OUT/'registration.json')
    constants = trial.first.reach.constants()
    logs = {n:read(verified_file(trial.OUT,n,files,'run.json')) for n in SLOTS}
    with patch.multiple(parent,trial=trial,FIELD=FIELD):
        wide = parent.wide_images(files,logs)
    rows = {}
    with (patch.object(arrival,'trial',trial),patch.object(view,'trial',trial),patch.object(stage,'trial',trial),
          transfer.old.isolated.native().channel(*trial.first.archive.constants()) as worker,
          full_wall.channel(*trial.first.archive.constants()) as wall,s.live.instruments() as (ask,_)):
        for n,d in logs.items():
            remote = arrival.remote(n,d,wide[n],files,worker,batch['station'],constants)
            near = arrival.close(n,d,remote,files,worker,ask,batch['station'],constants,batch['binding']['settings'])
            extra = stage.observe(n,d,remote,near,files,wall,ask,batch,constants)
            row = rows[n] = dict(wide=wide[n],remote=remote,close=near,placement=extra)
            row['frames'] = frames(n,d,files,row,wall,ask,constants[0])
            if len(row['frames'])==4 and all(z['decision'] for z in row['frames'].values()):
                transfer.chain.path.pair([row['frames'][k]['image'] for k in NAMES[2:]],
                    [d[k] for k in NAMES[2:]],remote['items'][KEYS[-1]]['row'],constants[0],'remote')
    archive,_,measured,pairs,_ = audit.replay.verify(trial,pin)
    check(archive==batch,'changed acquisition')
    with patch.object(stage,'trial',trial):
        for n,row in rows.items():
            d = logs[n]
            item = row['reservation'] = stage.reservation(audit.second_review(d),batch,measured[n],pairs[n],
                                                         row,constants[0])
            check((item and item['proposal'])==d.get('camera_stroke',{}).get('reserve'),
                  'different live clearance')
    check(cfg==plan(pin) and not (FIELD/'scores.json').exists(),'changed source or early score')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(n,row,files,physical,model):
    with np.load(verified_file(trial.OUT,n,files,'support.npz'),allow_pickle=False) as raw:
        x,u,v = raw['nodes'],raw['u'],raw['v']
    d = read(verified_file(trial.OUT,n,files,'run.json'))
    detail = {}
    for i,(k,shot) in enumerate(row['frames'].items()):
        step = shot['step']
        pose = model.pose(np.asarray(d[k]['q']))
        station = row['remote']['items'][KEYS[-1]]['row']
        R,t = np.asarray(station['cam_R']),np.asarray(station['cam_t'])
        m = shot['image']['result']
        truth = support.source.review.grade(shot['support']['measurement'],x[143],x[step-1])
        prefix = 5 if i<2 else physical['damage']['prefix']
        front = x[step-1,prefix,11:13].mean(0)
        def error(key,point):
            if m.get(key) is None:
                return None
            delta = 1000.*(R@np.asarray(m[key])+t-point)
            return dict(norm_mm=float(np.linalg.norm(delta)),lateral_mm=float(delta@u),axial_mm=float(delta@v))
        info = detail[k] = dict(support=truth,tip=error('tip_m',pose[:,3]),front=error('front_m',front),
                                 prefix=prefix,landmark=(m.get('landmark') or {}).get('prefix'))
        if i==0:
            info['alternatives'] = {key:support.source.review.grade(value['measurement'],x[143],x[step-1])
                                    for key,value in shot['comparison']['candidates'].items()}
        if i<2:
            # The next-central-row clearance is measured on the contemporaneous moving sheet.
            info['room_mm'] = float(min(transfer.chain.clearance(model,pose,p,v) for p in x[step-1,7,11:13])-.30)
    return detail


def summarize(rows,reviews,physical):
    check(list(rows)==list(reviews)==list(physical)==list(SLOTS),'wrong population')
    counts = dict(episodes=len(rows),paired=0,limiter=0,open_images=0,accepted_open=0,post_images=0,
                  accepted_post=0,agreed_support=0,false_support=0,online_200_ms=0,replay_200_ms=0,
                  false_progress=0,confirmed=0,off_axis=0,missing_only=0,alternative_pairs=0,
                  used=0,verified_recoveries=0,false_recoveries=0,post_pairs=0)
    results = {}
    for n,row in rows.items():
        base = physical[n]
        act = base['stroke']
        pair = base['paired']
        counts['paired'] += pair['matched']
        counts['off_axis'] += len(base['damage']['off_centre'])
        frames = row['frames']
        scores = reviews[n]
        item = row['reservation']
        check(list(frames)==list(scores)==list(NAMES[:len(frames)])
              and (item and item['proposal'])==(act and act['reserve'])
              and len(frames)==(len(act['frames']) if act else 0),'unmatched receipt')
        ok = []
        errors = []
        if act:
            counts['limiter'] += 1
            check(row['placement']['staged']['reason'] is None and item['reason'] is None
                  and row['placement']['staged']['proof']['end_q']==act['reserve']['end_q']
                  and item['proposal']['digests']==[row['placement']['rows'][k]['digest'] for k in transfer.STAGE],
                  'wrong permission')
        diagnostic = None
        for i,(k,shot) in enumerate(frames.items()):
            actual = act['frames'][i]
            image = shot['image']
            decision = shot['decision']
            reason = shot['reason']
            truth = scores[k]
            check(shot['step']==actual['step']==STEPS[i] and shot['serial']==actual['serial']==25+i
                  and shot['stamp']==actual['stamp'] and shot['work']==actual['work']!=actual['digest']
                  and image['result']['digest']==actual['digest'] and actual['name']==k
                  and actual['reason']==reason and actual['accepted']==(reason is None)==bool(decision)
                  and image['timely_200_ms']==(0.<=image['ms']<=200.) and shot['live_ms']>=0.
                  and truth['prefix']==(5 if i<2 else base['damage']['prefix']),'unbound optical reading')
            counts['online_200_ms'] += shot['live_ms']<=200.
            counts['replay_200_ms'] += image['timely_200_ms']
            verified = prior.confirmed(shot['support'],truth['support'])
            counts['agreed_support'] += verified
            counts['false_support'] += shot['support']['accepted'] and not verified
            counts['open_images' if i<2 else 'post_images'] += 1
            if i==0:
                sample = shot['comparison']
                options = sample['candidates']
                both = all(v['accepted'] for v in options.values())
                valid = [prior.confirmed(option,truth['alternatives'][tag]) for tag,option in options.items()]
                used = sample['used']
                check(not sample['authority'] and list(options)==list(transfer.STAGE) and sample['pair']==both
                      and sample['eligible'] in (True,False) and
                      (not sample['eligible'] or sample['baseline']=='missing' and sample['direct']=='in_band'
                       and not sample['original']['accepted'])
                      and all(x['ids']==shot['support']['ids'] for x in options.values())
                      and (sample['reason'] is None)==bool(sample['decision'])
                      and (not decision or decision==sample['decision'])
                      and used==bool(sample['eligible'] and both)
                      and sample['possible']==bool(used and sample['decision'])
                      and (not used or shot['support']['accepted'] and all(v['accepted'] for v in options.values()))
                      and (used or sample['original']==shot['support']),
                      'unsupported counterfactual')
                counts['missing_only'] += sample['eligible']
                counts['alternative_pairs'] += both
                counts['used'] += used
                counts['verified_recoveries'] += used and all(valid)
                counts['false_recoveries'] += used and not all(valid)
                diagnostic = dict(eligible=sample['eligible'],pair=both,confirmed=all(valid),used=used,
                                  reason=sample['reason'],direct=sample['direct'],cross=sample['cross'])
            if decision:
                check(image['result']['bound'] and image['result']['jaw']==('open' if i<2 else 'closed')
                      and decision['digest']==actual['digest'] and decision['encoder_mm']<=.40 and truth['tip']
                      and abs(decision['encoder_mm']-truth['tip']['norm_mm'])<1.e-7
                      and shot['support']['accepted'],'unsupported blade observation')
                counts['accepted_open' if i<2 else 'accepted_post'] += 1
                if i>=2:
                    check(decision['prefix']==7,'unconfirmed post observation')
                    counts['false_progress'] += not (truth['prefix']==7 and base['damage']['exact'])
            else:
                errors.append(dict(key=k,reason=reason))
            ok.append(bool(verified and decision and (i!=0 or not used or all(valid))))
        exact = base['closures']==3 and base['damage']['exact'] and base['damage']['lost']==14
        verified = bool(exact and pair['matched'] and base['attempt']['matched'] and act and act['complete'] and act['confirmed']
                        and base['support']['safe'] and base['outcome']=='completed'
                        and not base['damage']['off_centre'] and all(v['passed'] for v in base['damage']['events'])
                        and len(ok)==4 and all(ok))
        post = bool(len(frames)==4 and all(x['decision'] for x in frames.values()))
        check(post==bool(act and act['confirmed']),'wrong post pair')
        counts['post_pairs'] += post
        counts['confirmed'] += verified
        results[n] = dict(confirmed=verified,attempted=bool(act),exact=bool(exact),errors=errors,
                          scenario=base['scenario'],refusal=base['approach_reason'],comparison=diagnostic,post=post)
    return dict(counts=counts,results=results,authority=False,qualification=False,independent_trials=0,
                active_recovery=0,complete_cuts=0)


def score(pin):
    def verify():
        field = read(FIELD/'summary.json')
        start = read(OUT/'start.json')
        check(sha(OUT/'lock.json')==pin==field['optical'] and read(OUT/'lock.json')==lock(OUT)
              and start==plan(start['source']) and not (OUT/'scores.json').exists()
              and field['physical']==start['physical'] and field['lock']==start['source']
              and field['scores']==sha(FIELD/'scores.json') and field['scorer']==sha(Path(audit.__file__)),
              'changed assessment')
        return sha(FIELD/'summary.json')
    h = verify()
    files = read(trial.OUT/'lock.json')
    physical = read(FIELD/'scores.json')
    rows = read(OUT/'predictions.json')['rows']
    model = trial.first.reach.constants()[0]
    reviews = {n:grade(n,row,files,physical[n],model) for n,row in rows.items()}
    summary = summarize(rows,reviews,physical)
    check(h==verify(),'changed source')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(summary,parent=h,scores=sha(OUT/'scores.json'),lock=pin))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
