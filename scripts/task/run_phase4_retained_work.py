"""Consecutive WORK-only shutters. Keep all setup and teardown inside the first and last clocks."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

import run_phase4_window_work as baseline
from run_phase4_window_work import ROOT,DATA,host,shutter,window,local,sha,read,check
import phase4_window_audit as audit

ID = 'phase4_retained_work_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'e3e867e83c9853d699b4a26487561962f1874f25c0144a0572bd40d27ae9301e'
HOME = ROOT/'validation/task'/ID
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = Path(__file__).with_name('phase4_retained_work.lua')
CONTROL = baseline.HOME/'audit'
NORMAL = dict(width=640,height=480,angle=math.radians(70),omit=False)
WORK = dict(width=1152,height=1088,angle=window.ANGLE,omit=True)
CLOCKS = ('prepare','render','transfer','finish')
SHOTS = len(audit.KEYS)
original_channel,original_exposure = shutter.channel,host.exposure


def registration():
    cfg = read(SPEC)
    prior = read(CONTROL/'summary.json')
    start,batch = baseline.registration()
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['window_control'] == baseline.ID
          and sha(baseline.SPEC) == cfg['window_spec'] and cfg['window_summary'] == sha(CONTROL/'summary.json')
          and prior['scores'] == sha(CONTROL/'scores.json') and prior['start'] == sha(CONTROL/'start.json')
          and prior['settled'] and prior['matched_window'] == 18 and not prior['passed']
          and read(CONTROL/'start.json')['lock'] == sha(baseline.HOME/'shadow-lock.json')
          and start == read(baseline.HOME/'start.json')
          and all(cfg[k] == v for k,v in start['protocol'].items() if k not in ('id','method')),
          'changed comparison or schedule')
    inputs = (Path(__file__),LUA,SPEC,Path(audit.__file__),Path(audit.replay.__file__),
              *(baseline.HOME/(k+'.json') for k in ('start','finish','shadow-lock')),
              *(CONTROL/(k+'.json') for k in ('start','scores','summary')))
    start['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in inputs})
    start['protocol'] = cfg
    return start,batch


def validate_session(session,serial):
    check(type(serial) is int and 1 <= serial <= SHOTS and type(session) is dict
          and set(session) == {'initial','final','seconds'}
          and shutter.matches(session['initial'],NORMAL if serial == 1 else WORK)
          and shutter.matches(session['final'],NORMAL if serial == SHOTS else WORK),
          'unexpected WORK lens transition')
    times = session['seconds']
    check(set(times) == set(CLOCKS)
          and all(type(v) in (int,float) and math.isfinite(v) and v >= 0 for v in times.values()),
          'invalid camera profile')


class Retained(shutter.Shutter):
    sensor = None
    session = None

    def capture(self,sensor,stamp,role):
        check(not self.failed,'previous shutter failed')
        self.failed = True
        check(role == 'work' and type(sensor) is int and sensor >= 0 and self.sensor in (None,sensor)
              and type(stamp) in (int,float) and math.isfinite(stamp) and stamp >= 0.
              and stamp > self.stamp and self.sequence < SHOTS,'wrong WORK sequence')
        self.sensor = sensor
        width,height,_ = shutter.VIEWS[role]
        if role not in self.buffers:
            self.buffers[role] = local.Buffer(width,height)
        page = self.buffers[role]
        key,nonce = page.request()
        serial = self.sequence+1
        result = self.sim.callScriptFunction('retainedWorkCapture',self.script,sensor,stamp,key,nonce,
                                             serial,width,height)
        check(set(result) == {'shutter','session'},'missing lens receipt')
        reply = result['shutter']
        shutter.validate(reply,sensor,stamp,serial,role)
        check(shutter.matches(reply['before'],WORK),'camera left WORK')
        validate_session(result['session'],serial)
        rgb,z = page.receive()
        check(len(rgb) == width*height*3 and len(z) == width*height*4
              and self.sim.getSimulationTime() == stamp,'changed exposure')
        self.session,self.sequence,self.stamp = result['session'],serial,stamp
        self.failed = False
        return (rgb,z),reply


@contextmanager
def channel(sim,module,pin):
    with original_channel(sim,module,pin) as reader:
        try:
            yield reader
            check(reader.sequence == SHOTS and not reader.failed,'incomplete WORK session')
        finally:
            check(sim.callScriptFunction('releaseWorkLens',reader.script) is True,'lens cleanup failed')


def exposure(t,*args):
    arrays,stamp,q,jaws,record = original_exposure(t,*args)
    return arrays,stamp,q,jaws,dict(record,session=t.w.receiver.session)


def verify(registered,pin):
    with patch.object(baseline,'OUT',OUT):
        lock = baseline.verify(registered,pin)
    for slot in audit.SLOTS:
        sensor = None
        for i,key in enumerate(audit.KEYS,1):
            row = read(OUT/slot/'shadow'/(key+'.json'))
            shot = row['shutter']
            if sensor is None:
                sensor = shot['sensor']
            check(type(sensor) is int and sensor >= 0 and shot['sensor'] == sensor
                  and shutter.matches(shot['before'],WORK) and shutter.matches(shot['after'],WORK),
                  'changed WORK sensor')
            validate_session(row['session'],i)
    return lock


def run(args):
    registered = registration()
    # Reuse the exact two-trajectory driver. It calls its own verification with OUT rebound here.
    with (patch.multiple(baseline,OUT=OUT,STAGE=STAGE,HOME=HOME,SPEC=SPEC,PIN=PIN,
                         registration=lambda:registered),
          patch.object(baseline.build,'LUA',LUA),patch.multiple(shutter,channel=channel,Shutter=Retained),
          patch.object(host,'exposure',exposure)):
        baseline.run(args)
    pin = sha(OUT/'shadow-lock.json')
    check(registered == registration(),'registered source changed')
    verify(registered,pin)
    print('retained WORK session verified',pin,flush=True)


def compare(data,control,sessions):
    exact,elapsed,gain,parts = [],[],[],{k:[] for k in CLOCKS}
    for slot in audit.SLOTS:
        shots,old = (d[slot]['measurements'] for d in (data,control))
        check(len(shots) == len(old) == len(sessions[slot]) == SHOTS,'incomplete session')
        for i,(now,before,session) in enumerate(zip(shots,old,sessions[slot],strict=True),1):
            validate_session(session,i)
            check(now['key'] == before['key'] == audit.KEYS[i-1],'different order')
            exact.append(all(before[k] == now[k] for k in ('pixels','stamp','joints','candidate','reference'))
                         and before['candidate'] == before['reference']
                         and now['guard']['ordinary']['digest'] == before['guard']['ordinary']['digest']
                         and now['timing']['signature'] == before['timing']['signature'])
            elapsed.append(now['host_ns']['total'])
            gain.append(before['host_ns']['total']-elapsed[-1])
            for k,v in session['seconds'].items():
                parts[k].append(v*1000.)
    prior = [n+d for n,d in zip(elapsed,gain,strict=True)]
    return dict(exact=sum(exact),faster=sum(d>0 for d in gain),paired_median_ms=median(gain)/1.e6,
                prior_median_ms=median(prior)/1.e6,lower_median=median(elapsed)<median(prior),
                first_ms=[n/1.e6 for n in elapsed[::SHOTS]],last_ms=[n/1.e6 for n in elapsed[SHOTS-1::SHOTS]],
                profile_median_ms={k:median(v) for k,v in parts.items()})


def summarize(data,full,sessions,control):
    result = audit.summarize(data,full)
    pairs = compare(data,control,sessions)
    result['retained'] = pairs
    result['passed'] &= pairs['exact'] == 18 and pairs['lower_median']
    if not result['passed'] and result['status'] == 'PASS':
        result['status'] = 'FAIL'
    return result


def binding(pin):
    registered = registration()
    lock = verify(registered,pin)
    original = read(CONTROL/'start.json')
    check(audit.verify(original['lock']) == original,'changed original control')
    return dict(lock=pin,protocol=PIN,capture=lock['capture'],control=sha(CONTROL/'summary.json'),
                analysis=sha(Path(__file__)),full=original['control'])


def score(pin):
    from types import FunctionType
    def combine(data,full):
        sessions = {}
        for slot in audit.SLOTS:
            sessions[slot] = []
            for shot in data[slot]['measurements']:
                path = OUT/slot/'shadow'/(shot['key']+'.json')
                check(sha(path) == shot['shadow'],'wrong camera record')
                shot['session'] = read(path)['session']
                sessions[slot].append(shot['session'])
        return summarize(data,full,sessions,read(CONTROL/'scores.json'))

    driver = FunctionType(audit.score.__code__,dict(audit.score.__globals__,OUT=OUT,AUDIT=OUT/'audit',
                                                   verify=binding,summarize=combine))
    driver(pin)
    print(read(OUT/'audit/summary.json')['retained'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    group.add_argument('--score')
    opts,more = parser.parse_known_args()
    if opts.check:
        print('verified registration',registration()[0]['module'])
    elif opts.score:
        check(not more,'unexpected arguments')
        score(opts.score)
    else:
        run(more)
