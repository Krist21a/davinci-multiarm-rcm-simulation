"""Bilateral alternating ramp with an image-only, non-actuating cut-bank observer."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_support_crossover as prior
from phase4_support_crossover import (STEP,KEYS,TICKS,HOME,MODE,HD_KEYS,HD_TICKS,s,World,native,
                                      script,install,seal,check,feedback,reader,optical)
import phase4_bank_transport as eye

ORDERS = (
    (1,2,1,2,1,2,1,2,1,2,-1,-2,-1,-2),
    (1,1,2,1,2,1,-1,-2,-1,-1,-2,-1,0,0),
    (2,2,1,2,1,2,-2,-1,-2,-2,-1,-2,0,0),
    (2,1,2,1,2,1,2,1,2,1,-2,-1,-2,-1),
)


def trajectory(order):
    check(tuple(order) in ORDERS,'undeclared paired path')
    counts = [0,0]
    for token in order:
        j = abs(token)-1 if token else 0
        counts[j] += 1 if token>0 else -1 if token<0 else 0
        check(all(0<=v<=6 for v in counts),'outside original support bounds')
        yield j,[v*STEP for v in counts]


def bank(frames,reference,hold):
    """Send exactly three images. No actuator state, slot, step, commands or truth."""
    check(len(frames)==3 and reference['bound'] and reference['observed'] and
          reference['digest']==eye.fingerprint(frames[0]),'unbound optical reference')
    def points(entry):
        return np.asarray(entry['facts']['xyz'],float)[:,[0,2]]
    payload = dict(loaded=points(hold),parked=points(hold['current']),
                   axes=np.array([reference[k] for k in ('front_m','u','v')]),
                   half=np.asarray(reference['half_mm']))
    for i,frame in enumerate(frames):
        for name,x in zip(('rgb','depth','valid'),frame,strict=True):
            payload[f'{name}_{i}'] = x
    start = perf_counter_ns()
    buf = BytesIO()
    np.savez(buf,**payload)
    job = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                         input=buf.getvalue(),capture_output=True,timeout=120)
    check(job.returncode==0,job.stderr[-900:].decode(errors='replace'))
    result = json.loads(job.stdout)
    check(result['images']==[eye.fingerprint(x) for x in frames] and len(result['steps'])==1,
          'unbound cut-bank measurement')
    return dict(result,process_ms=(perf_counter_ns()-start)*1.e-6)


class Trial(prior.Trial):
    def verify_hold(self,tag,row,arrays):
        super().verify_hold(tag,row,arrays)
        if tag=='second_park':
            check(row['digest']==eye.fingerprint(arrays),'unbound second park')
            self.park_pixels = arrays

    def capture_hd(self,i):
        super().capture_hd(i)
        before = self.snapshot()
        d = self.data
        hold = d['hold']['second_park']['reply']
        key = HD_KEYS[i]
        frames = self.loaded_work,self.park_pixels,self.open_images[key]
        ref = d['observations']['arrival']['call']['result']
        check(hold['facts']==d['hold']['arrival']['reply']['facts'] and before.tick==HD_TICKS[i],
              'changed loaded anchor or time')
        witness = bank(frames,ref,hold)
        check(witness['images']==[ref['digest'],d['second_park']['digest'],d[key]['digest']]
              and self.snapshot()==before and s.arms(self.w)==d[key]['arms'],'changed while observing')
        d[key]['bank'] = witness

    def challenge(self):
        # The original fixed-origin step gate checks both joint solutions and both readbacks.
        with patch.multiple(prior.prior,ORDERS=ORDERS,trajectory=trajectory):
            super().challenge()


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
