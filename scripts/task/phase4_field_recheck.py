"""One additional 50 ms stationary shutter after an image-directed camera step. No tool motion."""
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_field_pairs as paired
import phase4_field_step as step
import phase4_resume_view as resume
import phase4_pair_landmarks as framing
import phase4_continuation_view as eyes
import phase4_next_stroke as path
from phase4_field_step import (camera,check,fixture,scene,conditions,HOME,OFFSET,reader,s)

KEYS = ('field_2','field_3')
WORKER = resume.WORKER
LIMIT = 357


def refusal(item):
    view = item['framing']
    m = item['capture']['result']
    if not view['clear']:
        return view['reason']
    if not (m['bound'] and m['jaw']=='closed' and m['chart'] and m['chart']['observed']
            and m['chart']['state']=='remote' and m['landmark'] and m['landmark']['prefix']==5):
        return 'no five-row position'
    return None


def schedule(item,at):
    """A stationary confirmation may never spend the tick reserved for camera return."""
    camera.validate(at)
    reject = refusal(item)
    if reject is not None:
        return reject
    if at.tick+1+int(at.ecm!=HOME)>LIMIT:
        return 'insufficient time to restore'
    return None


def sample(work,arrays,wide):
    work.reset()
    start = perf_counter_ns()
    frame = eyes.capture(work,arrays)
    result = framing.observe(arrays,wide)
    elapsed = (perf_counter_ns()-start)*1.e-6
    check(frame['result']['digest']==camera.optics.fingerprint(arrays) and not result['authority'],
          'unbound sensor result')
    return dict(capture=frame,framing=result,clock=camera.assess(True,elapsed))


def record(at,serial,tag,pose,q,jaws,item):
    """Construct a consumed camera observation only from a real, matching child exposure."""
    R,t = camera.check_proof(pose,at,tag['initial']['target'])
    m = item['capture']['result']
    check(tag['initial']==tag['final'] and tag['key']==KEYS[serial-2] and tag['tick']==at.tick
          and tag['initial']['stamp']==at.stamp and tag['initial']['head']==at.sensor
          and tag['initial']['pose']==pose['head'] and tag['digest']==m['digest']
          and tag['entropy'][-1]==serial and tag['stream']==1936 and tag['wide']!=m['digest']
          and paired.sensor.matches(tag['during']['lens'],(*paired.sensor.NATIVE[:2],np.deg2rad(36.)))
          and np.allclose(jaws,[0.,0.],atol=1.e-6,rtol=0.),'unverified WORK capture')
    shutter = dict(sensor=at.sensor,surface=tag['initial']['target'],serial=serial,
                   stamp=at.stamp,epoch=at.epoch,role='stationary_native')
    return dict(shutter=shutter,q=q,jaws=jaws,stamp=at.stamp,steps=at.tick,digest=m['digest'],
                wide=tag['wide'],consumed=m['bound'],cam_R=R.tolist(),cam_t=t.tolist())


def propose(items,rows,anchor,model,limits):
    check(list(items)==list(rows)==list(KEYS),'missing independent exposure')
    a,b = (rows[k] for k in KEYS)
    check(a['shutter']['epoch']==b['shutter']['epoch'] and
          a['shutter']['surface']==b['shutter']['surface'] and
          [a['shutter']['serial'],b['shutter']['serial']]==[2,3] and
          a['steps']+1==b['steps'] and abs(b['stamp']-a['stamp']-.05)<1.e-7
          and all(np.allclose(a[k],b[k],atol=1.e-7,rtol=0.) for k in ('cam_R','cam_t'))
          and a['q']==b['q']==anchor['work']['q'] and a['jaws']==b['jaws']==anchor['work']['jaws']
          and a['shutter']['sensor']==b['shutter']['sensor']==anchor['sensor']
          and anchor['accepted'] and anchor['verdict']['status']=='BELOW_CERT'
          and anchor['verdict']['closures']==2 and anchor['verdict']['prefix']==5
          and len({a['digest'],b['digest'],a['wide'],b['wide'],anchor['work']['digest'],
                   anchor['work']['post_digest']})==6,'stale image pair or changed station')
    for k in KEYS:
        stop = refusal(items[k])
        if stop is not None:
            return dict(reason=stop,plan=None)
    try:
        plan = path.approach([items[k]['capture'] for k in KEYS],[a,b],b,model,limits)
        check(plan['prefix']==5 and plan['repeat_mm']<=.40 and plan['stamp']==b['stamp']
              and plan['digests']==[a['digest'],b['digest']],'inconsistent approach')
        return dict(reason=None,plan=plan)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return dict(reason=str(exc),plan=None)


class Trial(paired.Trial):
    def recheck(self,eye,worker,at,obstacle):
        w,d = self.w,self.data
        probe = d['recheck'] = dict(rows={},items={},authority=False,complete=False)
        for i,key in enumerate(KEYS,2):
            if i==2:
                wide = d['field']['measurements'][i]['result']
            else:
                before = at
                w.steps(1)
                at = self.field_state()
                check(at.tick==before.tick+1 and abs(at.stamp-before.stamp-.05)<1.e-7 and
                      at.ecm==before.ecm and at.epoch==before.epoch and at.sensor==before.sensor,
                      'movement before extra observation')
                if obstacle:
                    probe['position'] = obstacle.before_work()
                check(self.field_state()==at and key not in self.open_images and key not in d,'invalid extra shot')
                lens = probe['lens'] = {}
                with step.base.full(w.sim,eye.surface,lens),step.base.format_wide():
                    frames,receipt = eye.expose(at)
                d[key] = receipt
                self.open_images[key] = frames
                start = perf_counter_ns()
                wide = step.read_image(self.measure,i,frames)
                probe['wide'] = dict(result=wide,digest=receipt['digest'],
                                    clock=camera.assess(True,(perf_counter_ns()-start)*1.e-6))
                for kind,view in paired.VIEWS:
                    name = key+'_'+kind
                    check(name not in d and name not in self.open_images,'repeated shutter')
                    px,proof = paired.sensor.render(w.sim,eye.surface,at.sensor,view,[d['seed'],353,i])
                    check(self.field_state()==at and proof['initial']['pose']==receipt['before']['head'],
                          'arm motion during secondary read')
                    d[name] = dict(proof,wide=receipt['digest'],key=key,tick=at.tick)
                    self.open_images[name] = px
            name = key+'_native'
            check(eye.previous==at and at==self.field_state(),'stale WORK observation')
            q,jaws = self.port.q().tolist(),self.port.grip().tolist()
            item = probe['items'][key] = sample(worker,self.open_images[name],wide)
            probe['rows'][key] = record(at,i,d[name],d[key]['before'],q,jaws,item)
            check(self.field_state()==at and self.port.q().tolist()==q and self.port.grip().tolist()==jaws,
                  'motion during image processing')
            if i==2:
                stop = schedule(item,at)
                if stop is not None:
                    probe['decision'] = dict(reason=stop,plan=None)
                    break
            else:
                probe['decision'] = propose(probe['items'],probe['rows'],d['third'],*s.first.reach.constants()[:2])
        check(self.field_state()==at,'motion during candidate planning')
        probe.update(complete=True,end=at.tick)
        print('two exposures',len(probe['items']),probe['decision']['reason'],flush=True)
        return at

    def challenge(self):
        point = fixture.checkpoint(self.data)
        with (patch.object(reader,'WORKER',WORKER),reader.channel() as measure,
              eyes.work.channel(*s.first.archive.constants()) as worker):
            check(self.w.sim.getSimulationTime()==point['stamp'],'motion during startup')
            self.measure = measure
            try:
                self.observe_field(worker)
            finally:
                del self.measure

    def observe_field(self,worker):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = True
        self.phase('field_rehearsal')
        rec = d['field'] = dict(checkpoint=point,frames=[],moves=[],positions=[],measurements=[],complete=False)
        eye = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        self.see(eye,'field_reference',0)
        condition = conditions(self.batch)[w.args.challenge]
        obstacle = None

        def change(kind,goal,at):
            before = self.field_state()
            check(before==at,'stale command')
            if kind=='optical':
                check(rec['frames']==['field_reference','field_1'] and len(rec['measurements'])==2
                      and rec['measurements'][1]['digest']==d['field_1']['digest']
                      and tuple(rec['decision']['target'])==goal,'unbound camera command')
            record = dict(kind=kind,start=before.tick,before=list(before.ecm),target=list(goal),accepted=False)
            rec['moves'].append(record)
            w.change(goal,before,kind)
            after = self.field_state()
            check(after.epoch==before.epoch+1 and after.tick==before.tick+1 and after.ecm==goal,
                  'unverified camera arrival')
            record.update(end=after.tick,after=list(after.ecm),accepted=True)

        if condition.scenario.startswith('occlusion_'):
            obstacle = scene.Obstacle(self,condition,self.field_state)
            rec['obstacle'] = obstacle.install()
        elif condition.scenario=='view_bias':
            change('offset',OFFSET,self.field_state())
        w.steps(1)
        if obstacle:
            rec['positions'].append(obstacle.before_work())
        at = self.see(eye,'field_1',1)
        request = rec['decision']
        if request['status']=='REQUEST':
            change('optical',tuple(request['target']),at)
        else:
            check(request==dict(status='STATIONARY'),'wrong optical decision')
            w.steps(1)
        if obstacle:
            rec['positions'].append(obstacle.before_work())
        at = self.see(eye,'field_2',2)
        at = self.recheck(eye,worker,at,obstacle)
        if at.ecm!=HOME:
            change('restore',HOME,at)
        final = self.field_state()
        check(final.ecm==HOME and not eye.failed and len(eye.seen)==2+len(d['recheck']['rows']) and final.tick<=LIMIT,'unrestored camera or missing field')
        self.sample('visual_field',True)
        rec.update(complete=True,steps=final.tick)
