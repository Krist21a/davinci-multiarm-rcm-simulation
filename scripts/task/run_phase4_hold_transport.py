"""Measure a passive native HOLD in the stopped simulation before each WORK decision."""
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import run_phase4_hold_approach as baseline
from run_phase4_hold_approach import (ROOT,HOME,DATA,read,sha,emit,check,pilot,registry,first,SLOTS,
                                     old,AUX,ROLES,packet,visibility)
import phase4_hold_approach_audit as offline
import verify_phase4_hold_camera as build

ID = build.ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'c82b5007fb9d955b3b08e14ca846c62855ebdd8c5e30308f909c396dff09dd67'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
WORKER = ROOT/'scripts/learn/phase4_hold_session.py'
WIDE = dict(width=1280,height=960,angle=math.radians(70),omit=True)
lens = old.retained
original = baseline.capture


def registration():
    cfg = read(SPEC)
    batch = baseline.registration()
    prior = HOME/baseline.ID
    build_dir = HOME/ID/'build'
    summary = read(prior/'hold/summary.json')
    base = batch['passive_hold']
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149800
          and all(cfg[k]==base[k] for k in ('n','slots','camera','roles','steps','scope'))
          and cfg['motion']==sha(prior/'lock.json')==sha(baseline.OUT/'lock.json')
          and read(baseline.OUT/'lock.json')==baseline.seal()
          and cfg['summary']==sha(prior/'hold/summary.json')==sha(baseline.OUT/'hold/summary.json')
          and cfg['baseline']==summary['lock']==sha(prior/'hold/lock.json')
          and sha(prior/'hold/scores.json')==summary['scores'] and summary['motion']
          and not summary['passed'] and summary['shots']==32 and summary['complete']==0
          and cfg['build']==sha(build_dir/'summary.json')
          and sha(build_dir/'start.json')==read(build_dir/'summary.json')['start']
          and build.local is first.local and lens.LUA==build.WORK,'changed baseline')
    seeds,spans,_,_ = registry.inventory()
    declared = (cfg['seed_base'],cfg['seed_base']+cfg['n'])
    check(spans.count(declared)==1 and seeds.intersection(range(*declared))=={declared[0]}
          and all(b<=declared[0] or a>=declared[1] for a,b in spans if (a,b)!=declared),'overlap')
    files = [SPEC,Path(__file__),WORKER,offline.WORKER,ROOT/'scripts/analysis/phase4_hold_transport_audit.py',
             prior/'lock.json',*(prior/'hold'/k for k in ('summary.json','scores.json','lock.json')),
             build_dir/'start.json',build_dir/'summary.json']
    batch.update(stage=ID,module=build.verify(cfg['build']),passive_hold=cfg,
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    batch['acquisition_sources'].update(read(build_dir/'start.json')['sources'])
    batch['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return batch


def validate(reply,sensor,stamp,seq,work):
    expected = lens.NORMAL if seq==1 else lens.WORK
    check(type(seq) is int and 1<=seq<=len(ROLES) and work==old.control.ORDER.index(ROLES[seq-1])
          and type(reply) is dict and set(reply)=={'sensor','stamp','serial','work','before','during','after','seconds'}
          and all(type(reply[k]) is int for k in ('sensor','serial','work'))
          and reply['sensor']==sensor and reply['serial']==seq and reply['work']==work
          and type(reply['stamp']) in (int,float) and reply['stamp']==stamp
          and first.shutter.matches(reply['during'],WIDE)
          and all(first.shutter.matches(reply[k],expected) for k in ('before','after'))
          and first.shutter.matches(reply['before'],reply['after'])
          and set(reply['seconds'])==set(lens.CLOCKS)
          and all(type(v) in (int,float) and math.isfinite(v) and v>=0.
                  for v in reply['seconds'].values()),'wrong wide shutter')


class Paired(lens.Retained):
    wide_count = 0
    wide_stamp = -1

    def wide(self,sensor,stamp,tag):
        check(not self.failed,'previous camera failure')
        self.failed = True
        seq = self.wide_count+1
        check(type(sensor) is int and sensor>=0 and self.sensor in (None,sensor)
              and type(stamp) in (int,float) and math.isfinite(stamp) and stamp>=0.
              and stamp>max(self.stamp,self.wide_stamp) and seq<=len(ROLES)
              and tag==ROLES[seq-1] and self.sequence==old.control.ORDER.index(tag),'wrong stop')
        self.sensor = sensor
        if AUX not in self.buffers:
            with patch.object(first.local,'SIZES',build.SIZES):
                self.buffers[AUX] = first.local.Buffer(*build.SIZES[1])
        page = self.buffers[AUX]
        key,nonce = page.request()
        reply = self.sim.callScriptFunction('holdWideCapture',self.script,sensor,stamp,key,nonce,seq)
        validate(reply,sensor,stamp,seq,self.sequence)
        rgb,z = page.receive()
        check(len(rgb)==3*1280*960 and len(z)==4*1280*960
              and self.sim.getSimulationTime()==stamp,'moved during shutter')
        self.wide_count,self.wide_stamp,self.wide_reply = seq,stamp,reply
        self.failed = False
        return rgb,z

    def capture(self,sensor,stamp,role):
        tag = old.control.ORDER[self.sequence]
        if tag in ROLES and (self.wide_count!=ROLES.index(tag)+1 or self.wide_stamp!=stamp):
            self.failed = True
            raise ValueError('unpaired WORK')
        return super().capture(sensor,stamp,role)


def capture(trial,tag,ask):
    w = trial.w
    def acquire(sim,sensor,role,rng):
        check(sim is w.sim and sensor==w.cam and role==AUX and rng is trial.aux_rng,'wrong camera')
        stamp = sim.getSimulationTime()
        rgb,z = w.receiver.wide(sensor,stamp,tag)
        return stamp,packet.sensor_arrays(role,rgb,z,rng)
    start = perf_counter_ns()
    with patch.object(packet,'acquire',acquire):
        original(trial,tag)
    row = trial.aux[tag][0]
    row['shutter'] = w.receiver.wide_reply
    # Archive bytes are written after the session. Bind the live crop to its raw pixel hash.
    frames = {t:(dict(m,sha256=m['digest']),a[:2]) for t,(m,a) in trial.aux.items() if t in ('arrival',tag)}
    row['live'] = visibility.first.observe(ask,offline.pair(frames,tag),offline.LENS)
    check(w.sim.getSimulationTime()==row['stamp'] and w.receiver.wide_stamp==row['stamp']
          and not w.receiver.failed,'stale observation')
    row['elapsed_ms'] = (perf_counter_ns()-start)*1.e-6


def worker(port,jobs):
    with (offline.channel(offline.color.base.ADAPTER.v.optical.PY,WORKER) as ask,
          patch.object(visibility.first,'packet',visibility.packet),
          patch.multiple(baseline,SPEC=SPEC,capture=lambda trial,tag:capture(trial,tag,ask)),
          patch.multiple(lens,Retained=Paired,LUA=build.COMBINED),
          patch.object(first.build,'BUILD',build.BUILD)):
        return baseline.worker(port,jobs)


def seal():
    with patch.object(baseline,'OUT',OUT):
        return baseline.seal()


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--predict')
    parser.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,
          'use the fixed F drive location and one worker')
    if args.predict or args.score:
        import phase4_hold_transport_audit as audit
        if args.predict:
            audit.predict(sys.modules[__name__],args.predict)
        else:
            audit.score(sys.modules[__name__],args.score)
        raise SystemExit(0)
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>4<<30,'non-fresh storage')
    registered = registration()
    if args.check:
        print('verified',ID,registered['module'],flush=True)
    else:
        pilot.collect(args,registered,worker)
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
