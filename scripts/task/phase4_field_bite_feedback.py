"""Two independent support correspondences at the same camera pose and a transactional post read."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import phase4_field_bite_retry as prior
from phase4_field_bite import (old,s,check,eyes,support,camera,KEYS,STAGE,RENDER,NAMES,STEPS,STREAM,
                               optics,inspect,chain,World,NOISE)


def eligible(baseline):
    """Reconsider missing correspondence only. Retain every measured alarm."""
    if not support.missing(baseline) or 'supplement' not in baseline:
        return False
    extra = baseline['supplement']
    tests = [extra['cross'],*(m['measurement'] for m in extra['spans'].values())]
    return bool(not extra['accepted'] and extra['independent']['action']=='in_band'
                and all(x['action'] in ('missing','in_band') for x in tests))


def same_angle(ask,reference,previous,work,baseline,row,placed):
    """Only missing flow may use the two agreed supports. Never replace the initial span zero."""
    check(eligible(baseline) and row['steps']==391 and row['shutter']['serial']==25
          and row['stamp']==row['shutter']['stamp'] and list(previous)==list(placed['hold'])==list(STAGE)
          and row['work_digest']==camera.optics.fingerprint(work)
          and np.allclose(row['jaws'],.5,rtol=0.,atol=1.e-6)
          and camera.optics.fingerprint(reference)==baseline['ids'][0],'invalid recheck')
    events = {}
    for i,k in enumerate(STAGE):
        last,hold,shot = previous[k],placed['hold'][k],placed['rows'][k]
        check(shot['steps']==387+i and shot['shutter']['serial']==6+i and shot['consumed']
              and shot['shutter']['epoch']==row['epoch'] and shot['shutter']['sensor']==row['shutter']['sensor']
              and shot['stamp']==shot['shutter']['stamp'] and abs(row['stamp']-shot['stamp']-.05*(4-i))<1.e-7
              and np.allclose(shot['q'],row['q'],rtol=0.,atol=1.e-6) and shot['jaws']==[0.,0.]
              and hold['timing']['functional'] and hold['reply']['current']['measurement']['action']=='in_band'
              and hold['ids']==[baseline['ids'][0],camera.optics.fingerprint(last)],'unbound placement witness')
        _,_,event = support.read(ask,reference,last,work,True)
        check(event['ids']==baseline['ids'] and event['initial_reply']==baseline['initial_reply']
              and event['adjacent']['ids']==[hold['ids'][1],baseline['ids'][1]],'wrong reference')
        events[k] = event
    check(len({v['adjacent']['ids'][0] for v in events.values()})==2,'repeated same-angle witness')
    accept = all(v['timing']['functional'] and v['reply']['current']['measurement']['action']=='in_band'
                 for v in events.values())
    return dict(baseline=baseline,events=events,accepted=accept)


def decide(row,image,cycle,i,far,model,post=None):
    """The live record is unchanged until every check on a private read transaction succeeds."""
    check(not row['consumed'] and not row.get('decision') and not row.get('reason')
          and cycle['hold'][NAMES[i]]['timing']['functional'],'support refused at '+NAMES[i])
    view = dict(row,consumed=True) if i>=2 else row
    decision = inspect(view,image,cycle['proof'],i,far,model)
    if i==3:
        check(post and post['consumed'] and post['decision']['prefix']==7 and post['steps']==459,
              'missing first closed observation')
        chain.path.pair([cycle['images'][NAMES[2]],image],[post,view],far,model,'remote')
    return decision


class Trial(prior.Trial):
    def after_image(self,reader,at,obstacle,i):
        w,p,d = self.w,self.port,self.data
        cycle = d['camera_stroke']
        key = NAMES[i]
        pos,serial,tick = (18,19,23,23)[i],25+i,STEPS[i]
        before = self.state_at(tick,pos,serial-1,at.ecm)
        stamp = w.sim.getSimulationTime()
        check(key not in d and key not in self.open_images and before==cycle['actions'][-1]['after']
              and len(cycle['hold'])==i and w.receiver.stamp<stamp,'invalid image request')
        if obstacle is not None:
            check(obstacle.serial==7+i and obstacle.properties()==d['field']['obstacle']['properties'],
                  'changed optical disturbance')
            obstacle.serial += 1
            if obstacle.condition.scenario=='occlusion_moving':
                obstacle.offset(8+i)
            point = obstacle.positions[-1]
            actual = w.sim.getObjectPosition(obstacle.obstacle,-1)
            check(np.allclose(point['position'],actual,atol=1.e-7,rtol=0.),'unbound obstruction')
            cycle['positions'].append(dict(point,serial=8+i,stamp=stamp))
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = s.first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            copied,z,valid,pending = s.first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            work = s.first.host.packet.packet('work',(rgb,z,valid))
            check(copied.result()[0] is rgb and digest==camera.optics.fingerprint(work)
                  and all(not x.flags.writeable for x in work),'invalid resident image')
        window = key+'_work'
        self.open_images[window] = work
        d[window] = dict(stamp=stamp,steps=tick,digest=digest,shutter=shutter,lens=w.receiver.session)
        surface = w.receiver.targets['wide']
        arrays,receipt = RENDER(w.sim,surface,at.sensor,old.NATIVE,[d['seed'],STREAM,8+i])
        self.open_images[key] = arrays
        row = d[key] = dict(steps=tick,stamp=stamp,shutter=shutter,q=p.q().tolist(),jaws=p.grip().tolist(),
                             digest=receipt['digest'],work_digest=digest,epoch=at.epoch,native=receipt,consumed=False)
        far = d['recheck']['rows'][KEYS[-1]]
        optics(receipt,row,8+i,far)
        reader.reset()
        image = cycle['images'][key] = eyes.capture(reader,arrays)
        previous = ('second_open',NAMES[0],'second_park',NAMES[2])[i]
        _,current,event = support.read(self.ask_hold,self.reference,self.history.frames[previous],work,True)
        self.history.frames[key] = current
        if i==0 and eligible(event):
            previous = {k:self.history.frames[k] for k in STAGE}
            recovery = cycle['opening_recheck'] = same_angle(self.ask_hold,self.reference,previous,work,
                                                              event,row,d['placement'])
            if recovery['accepted']:
                event = recovery['events'][STAGE[-1]]
        cycle['hold'][key] = event
        ref = d['hold']['arrival']
        check(event['ids']==[ref['ids'][0],support.source.sensor.optics.fingerprint(current)]
              and all(event['reply'][k]==ref['reply'][k] for k in ('facts','points','measurement'))
              and row['digest']==image['result']['digest'] and self.state_at(tick,pos,serial,at.ecm)==before
              and stamp==w.sim.getSimulationTime(),'unbound support or shutter')
        try:
            row['decision'] = decide(row,image,cycle,i,far,s.first.reach.constants()[0],d.get(NAMES[2]))
            row['consumed'] = True
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            row['reason'] = str(exc)
        print('stroke image',key,row['consumed'],row.get('reason'),flush=True)
        self.sample('visual_'+key,True)
        if i<2:
            check(row['consumed'],row.get('reason','unverified open view'))
