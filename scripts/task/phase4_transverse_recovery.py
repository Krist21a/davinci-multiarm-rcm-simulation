"""A direct optical fallback for missing width after two exact strokes in P1 development."""
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_transverse_channel as optical
import run_phase4_relax_probe_v7 as base
from run_phase4_relax_probe_v7 import check

live = base.audit.live
read_hd = live.measurement


def select(original,receipt):
    """Only a missing HD pair may be replaced, and never to confirm normal support."""
    m = original['measurement']
    obs = receipt['result']
    t = obs['guarded']
    before,now = obs['reference'],obs['current']
    result = dict(original,baseline=original,transverse=receipt,mode='baseline')
    if m['action'] in ('dispersion','overstretch_veto'):
        return result
    if m['action']=='missing' and t['action']=='would_pull':
        check(t['usable'] and t==obs['corner'] and t['rows']==obs['chord']['rows']
              and optical.reader.agrees(t,obs['chord'],obs['jaw_mm'],obs['corner_mm'])
              and obs['jaw']['valid'],'missing independent optical support')
        width = optical.reader.span(before,now,receipt['u'])
        second = optical.reader.span(before,now,receipt['chord'])
        check(width==t and obs['chord']==second,'unsupported transverse reading')
        # The transverse observer has its own measured station table. Never edit HD landmarks.
        facts = dict(xyz=now,pairs={'1-14':len(width['rows'])},source='optical_transverse')
        return dict(baseline=original,transverse=receipt,mode='transverse',facts=facts,measurement=width)
    if m['action'] in ('in_band','would_pull') and t['action']!=m['action']:
        return dict(result,mode='conflict',measurement=optical.reader.missing())
    return result


def combined(read,arrival,axes):
    check(axes['digest']==optical.bridge.optics.fingerprint(arrival)
          and axes['bound'] and axes['observed'],'unbound loaded axes')
    u,chord = axes['u'],axes['chord'][0]

    def measure(ask,reference,arrays):
        start = perf_counter_ns()
        check(reference is not None,'missing loaded reference')
        initial,event = read_hd(ask,reference,arrays)
        reply = event['reply']
        current = reply['current']
        inner = np.asarray(current['facts']['xyz'])[:,2].tolist()
        receipt = read(arrival,arrays,reply['facts']['xyz'],inner,u,chord)
        check(receipt['ids'][0]==axes['digest'] and receipt['ids'][1]==optical.bridge.optics.fingerprint(arrays)
              and event['ids'][0]==live.source.sensor.optics.fingerprint(
                  live.source.select(arrival[:2],live.source.axes(live.CHOICE))),'wrong exposure pair')
        selected = select(current,dict(receipt,u=u,chord=chord))
        timing = live.clock.assess(selected['measurement']['usable'],(perf_counter_ns()-start)*1.e-6)
        return initial,dict(event,reply=dict(reply,current=selected),timing=timing,hd_clock=event['timing'])
    return measure


class Trial(base.Trial):
    def verify_hold(self,tag,row,arrays):
        super().verify_hold(tag,row,arrays)
        if tag=='arrival':
            check(row['digest']==optical.bridge.optics.fingerprint(arrays),'different loaded image')
            self.loaded_work = arrays

    def challenge(self):
        with optical.channel() as reader:
            axes = self.data['observations']['arrival']['call']['result']
            self.combined = combined(reader,self.loaded_work,axes)
            super().challenge()

    def measure_recovery(self,i,policy):
        check(0<=i<8 and live.measurement is read_hd,'invalid recovery channel')
        with patch.object(live,'measurement',self.combined):
            decision = super().measure_recovery(i,policy)
        check(i<7 or decision['transition']!='RECOVER_TENSION','no exposure after support command')
        return decision
