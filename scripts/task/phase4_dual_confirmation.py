"""An additional image-only veto on an existing two-cut recovery. No motion generator."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

import phase4_split_recovery as prior
from phase4_split_recovery import bridge,camera,check
import phase4_third_crossover as wide
import phase4_dual_confirmation_reader as reader

WORKER = Path(reader.__file__).resolve()
LATE = (0,1,2,3,6,7)


def key(i):
    check(type(i) is int and 0<=i<=8,'wrong confirmation index')
    return 'split_wide_'+str(i)


def match(event,view):
    """Never grant an action. Only test a request already issued by the original policy."""
    check(not view['authority'] and not view['uncertainty']['authority'] and view['missing']==4,
          'changed optical witness')
    state = view['uncertainty']['labels']['combined']
    if event is None:
        return False
    request = (event['transition'],event['action'])
    if request==('RECOVER_TENSION','would_pull'):
        return state=='inward' and event['requested_m']>0.
    if request in (('CONFIRM_SECOND_READ','in_band'),('COMPLETE','in_band')):
        return state=='quiet' and event['requested_m']==0. and not event['micro_m']
    return False


def read_pair(axes,loaded,frames,radii):
    check(len(frames)==5 and axes['bound'] and axes['observed']
          and list(radii)==list(reader.interval.SOURCES),'unbound optical calibration')
    arrays = dict(axis=np.asarray(axes['u'],float),stations=np.array(loaded['facts']['xyz'],float)[:,[0,2]])
    ids = []
    for prefix,frame in zip(('ref','hd_0','wide_0','hd_1','wide_1'),frames,strict=True):
        ids.append(camera.optics.fingerprint(frame))
        for kind,x in zip(reader.change.FIELDS,frame,strict=True):
            arrays[prefix+'_'+kind] = x
    check(axes['digest']==ids[0] and len(set(ids))==5,'stale pair')
    buf = BytesIO()
    np.savez(buf,**arrays)
    job = subprocess.run([sys.executable,'-I','-B',str(WORKER),*map(str,radii.values())],
                         input=buf.getvalue(),capture_output=True,timeout=90)
    check(job.returncode==0,job.stderr[-700:].decode(errors='replace'))
    value = json.loads(job.stdout)
    check(value['images']==ids and value['ms']>0. and value['missing']==4 and
          list(value['measurements'])==list(reader.change.METHODS),'unbound estimate')
    return value


def confirmed(log):
    rec = log['recovery']
    tags = rec['observed'][-2:]
    records = log['dual_evidence']
    check(rec['complete'] and len(tags)==2 and list(records)==rec['observed'] and
          all(v['accepted'] for v in records.values()),'missing synchronous evidence')
    ids = set()
    for hd,transition in zip(tags,('CONFIRM_SECOND_READ','COMPLETE'),strict=True):
        row = log[hd]
        p = records[hd]
        j = rec['observed'].index(hd)+1
        image = log[key(j)]
        check(p['wide']==key(j) and p['tick']==row['steps'] and image['paired_digest']==row['digest']
              and p['view']['images']==[log['observations']['arrival']['digest'],log['second_park']['digest'],
              log[key(0)]['digest'],row['digest'],image['digest']] and row['consumed']
              and row['decision']['transition']==transition and match(row['decision'],p['view']),
              'missing quiet pair')
        ids.update(p['view']['images'][-2:])
    check(len(ids)==4 and log[tags[1]]['steps']==log[tags[0]]['steps']+1 and
          log[tags[0]]['arms']==log[tags[1]]['arms'],'repeated or unpaired restart image')


class Trial(prior.Trial):
    def extra(self,tag,hd,j,guard):
        w,d = self.w,self.data
        pair = d['third']
        h = w.receiver.targets['wide']
        before = guard()
        check(tag not in self.open_images and tag not in d and d[hd]['steps']==len(self.raw)
              and w.cam==pair['sensor'] and h==pair['render_targets']['wide']
              and not w.markers and w.truth.strict and d[hd]['stamp']==w.sim.getSimulationTime(),
              'wrong observation instant')
        frames,record = wide.capture(w.sim,h,pair,d[hd]['stamp'],d['seed'],j)
        check(guard()==before and w.sim.getSimulationTime()==d[hd]['stamp'],'motion during extra shutter')
        self.open_images[tag] = frames
        d[tag] = dict(record,hd=hd,paired_digest=d[hd]['digest'],steps=d[hd]['steps'],stamp=d[hd]['stamp'])

    def expose_support(self,i,policy,measure):
        d,w = self.data,self.w
        log = d.setdefault('dual_evidence',{})
        hd,tag = 'recovery_'+str(i),key(i+1)
        check(len(log)==i and hd not in log,'stale confirmation sequence')
        start = perf_counter_ns()
        decision = None
        try:
            decision = super().expose_support(i,policy,measure)
        finally:
            if 'event' in d.get(hd,{}):
                at = self.fixed_view()
                pose = bridge.arms(w)
                if i+1>=len(prior.KEYS):
                    self.extra(tag,hd,i+1,lambda:(self.fixed_view(),bridge.arms(w)))
                check(d[tag]['paired_digest']==d[hd]['digest'] and d[tag]['hd']==hd
                      and at.tick==d[hd]['steps'] and at.stamp==d[hd]['stamp'],'missing co-timed image')
                view = read_pair(d['observations']['arrival']['call']['result'],d['hold']['arrival']['reply'],
                    [self.loaded_work,*(self.open_images[x] for x in ('second_park',key(0),hd,tag))],
                    self.batch['binding']['dual_confirmation']['radii'])
                check(at==self.fixed_view() and pose==bridge.arms(w) and
                      view['images'][1:]==[d[x]['digest'] for x in ('second_park',key(0),hd,tag)],
                      'unverified image sequence')
                log[hd] = dict(tick=at.tick,wide=tag,view=view,accepted=match(decision,view),
                               elapsed_ms=(perf_counter_ns()-start)*1.e-6)
        check(log[hd]['accepted'],'uncertain or conflicting dual view before motion')
        return decision

    def restart(self):
        confirmed(self.data)
        return super().restart()

    def observe_chain(self,n,i,model):
        # Only record images at the closed, stationary checks. They never change a refusal.
        try:
            return super().observe_chain(n,i,model)
        finally:
            hd = bridge.chain.tags(n)[i]
            if n in (2,3) and i in LATE and hd in self.open_images and hd in self.data:
                count = (1,1,2,2,3,4,8,8)[i]
                def fixed():
                    check(self.port.closed(),'open cutter at a stationary observation')
                    return self.ensure(n,bridge.chain.STEPS[i],i+1,count)
                self.extra('dual_'+hd,hd,10*n+i,fixed)
