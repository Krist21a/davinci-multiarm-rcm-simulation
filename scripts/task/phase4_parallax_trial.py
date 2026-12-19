"""Paired visibility diagnostic at the second park. Two bounded ECM moves only."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_field_step as step
from phase4_field_step import camera,fixture,check,script,seal,MODE,native,s,World,HOME,install
import phase4_parallax_request as optical

KEYS = ('field_reference','field_1','field_2','field_3')


def chart(arrival):
    loaded = arrival['call']['result']
    check(loaded['observed'] and loaded['bound'] and loaded['digest']==arrival['digest']
          and arrival['stamp']==arrival['shutter']['stamp'] and arrival['steps']==144,'wrong chart')
    return np.array([loaded[k] for k in ('front_m','u','v')],float)


def choose(depth,axes):
    start = perf_counter_ns()
    buf = BytesIO()
    np.savez(buf,z=depth,axes=axes)
    reply = subprocess.run([sys.executable,'-I','-B',str(Path(optical.__file__).resolve())],
                           input=buf.getvalue(),capture_output=True,check=True,timeout=60)
    elapsed = (perf_counter_ns()-start)*1.e-6
    raw = json.loads(reply.stdout)
    request = raw['result']
    check(0.<raw['ms']<=elapsed and request['count']==72 and request['margin']>=64.
          and request['selected']['worst_mm']>0. and request['route']==
          optical.model.excursion(list(optical.model.grid(1))[request['selected']['index']]),
          'invalid optical request')
    return dict(result=request,compute=camera.assess(True,raw['ms']),process=camera.assess(True,elapsed))


class Trial(step.Trial):
    def challenge(self):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = True
        self.phase('field_rehearsal')
        rec = d['field'] = dict(checkpoint=point,frames=[],moves=[],complete=False)
        sensor = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        self.observe_wide(sensor,KEYS[0])
        w.steps(1)
        self.observe_wide(sensor,KEYS[1])
        at = self.field_state()
        pixels = self.open_images[KEYS[1]]
        source = d[KEYS[1]]['digest']
        check(at==sensor.previous and at.tick==354 and at.ecm==HOME and not sensor.failed
              and source==camera.optics.fingerprint(pixels) and rec['frames']==list(KEYS[:2]),
              'stale depth')
        arrival = d['observations']['arrival']
        decision = rec['decision'] = dict(choose(pixels[1],chart(arrival)),source=source,anchor=arrival['digest'])
        route = decision['result']['route']
        for i,kind in enumerate(('optical','restore')):
            before = self.field_state()
            check(before==at==sensor.previous and before.epoch==i and before.tick==354+i
                  and list(before.ecm)==route[i] and rec['frames']==list(KEYS[:2+i])
                  and not sensor.failed and d[KEYS[i+1]]['digest']==camera.optics.fingerprint(
                      self.open_images[KEYS[i+1]]),'stale camera command')
            target = tuple(route[i+1])
            record = dict(kind=kind,start=before.tick,before=list(before.ecm),target=list(target),
                          accepted=False,source=d[KEYS[i+1]]['digest'])
            rec['moves'].append(record)
            w.change(target,before,kind)
            at = self.field_state()
            check(at.epoch==i+1 and at.tick==355+i and at.ecm==target,'unverified arrival')
            record.update(end=at.tick,after=list(at.ecm),accepted=True)
            self.observe_wide(sensor,KEYS[2+i])
        final = self.field_state()
        check(final==sensor.previous and final.ecm==HOME and not sensor.failed and len(sensor.seen)==4
              and final.epoch==2 and final.tick==356,'unconfirmed return')
        self.sample('visual_field',True)
        rec.update(complete=True,steps=final.tick)


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
