"""A one-guard read transaction, separate from the motion controller and optical workers."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_hex
from time import monotonic,perf_counter_ns,sleep
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).with_suffix('.lua')
ARMS = ('psm1','psm2','psm3')


def check(ok,why):
    if not ok:
        raise ValueError(why)


def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


@contextmanager
def channel(original,sim,module,pin):
    with original(sim,module,pin) as receiver:
        check(sim.getSimulationState()==sim.simulation_stopped,'station loaded during motion')
        code = SOURCE.read_text(encoding='ascii')
        handle = sim.createScript(sim.scripttype_customization,code,0,'lua')
        try:
            until = monotonic()+10.
            while True:
                try:
                    ready = sim.callScriptFunction('stationReady',handle)
                    break
                except Exception:
                    if monotonic()>=until:
                        raise
                    sleep(.1)
            check(ready is True and handle!=receiver.script,'station not independent')
            with patch.object(receiver,'station_handle',handle,create=True):
                yield receiver
        finally:
            sim.removeObjects([handle])


def request(w,stamp):
    ids = [w.index[a] for a in ARMS]
    grip = [w.by[key] for a in ARMS for key in w.arm_cfg[a]['grip_joints']]
    tips = [w.by[a+'_tool_tip_visual'] for a in ARMS]
    check(len(set(ids))==3 and len(grip)==6 and len(set(grip+tips+[w.cam,w.ctrl]))==11
          and all(len(w.arm_cfg[a]['grip_joints'])==2 for a in ARMS),'ambiguous arm bindings')
    return dict(ctrl=w.ctrl,cam=w.cam,stamp=stamp,nonce=token_hex(16),ids=ids,grip=grip,tips=tips)


def ordinary(w,req):
    """Native, separately transported reads, used only to veto a discrepancy."""
    s = w.sim
    check(s.getSimulationTime()==req['stamp'],'ordinary clock moved')
    row = dict(req,matrix=s.getObjectMatrix(w.cam,-1),stats=w.call('getRCMStats'),
               wrist=[w.call('getWristState',i) for i in req['ids']],
               joints=[s.getJointPosition(h) for h in req['grip']],
               layer=[s.getObjectInt32Param(h,s.objintparam_visibility_layer) for h in req['tips']],
               properties=[s.getObjectSpecialProperty(h) for h in req['tips']],skins=w.call('phase4SkinCounts'))
    check(s.getSimulationTime()==req['stamp'],'ordinary station changed')
    return row


def validate(req,row):
    check(set(row)==set(req)|{'matrix','stats','wrist','joints','layer','properties','skins'}
          and all(row[k]==v for k,v in req.items()),'stale or misrouted station')
    for key,size in (('matrix',12),('joints',6),('layer',3),('properties',3),('skins',2)):
        values = row[key]
        check(len(values)==size and all(type(v) in (int,float) and np.isfinite(v) for v in values),
              'invalid '+key)
    check(all(type(v) is int for v in row['properties']+row['layer']) and row['layer']==[0,0,0]
          and len(row['wrist'])==3 and all(r['available'] is True for r in row['wrist'])
          and len(row['stats'])==4 and all(row['stats'][i-1]['arm']==a for i,a in zip(req['ids'],ARMS)),
          'station topology or visibility mismatch')
    return fingerprint(row)


class Station:
    """Expose only the reads consumed by the stationary guard. No setters, steps or shutter access."""
    def __init__(self,sim,row):
        self.original = sim
        self.row = row
        self.objintparam_visibility_layer = sim.objintparam_visibility_layer
        self.objectspecialproperty_renderable = sim.objectspecialproperty_renderable
        self.values = {('getRCMStats',):row['stats'],('phase4SkinCounts',):row['skins']}
        self.values.update({('getWristState',i):r for i,r in zip(row['ids'],row['wrist'],strict=True)})

    def call(self,name,*args):
        check((name,*args) in self.values,'unexpected command or unregistered query')
        return self.values[name,*args]

    def getSimulationTime(self):
        return self.original.getSimulationTime()

    def getObjectMatrix(self,handle,parent):
        check(handle==self.row['cam'] and parent==-1,'wrong camera')
        return self.row['matrix']

    def getJointPosition(self,handle):
        return self.row['joints'][self.row['grip'].index(handle)]

    def getObjectInt32Param(self,handle,param):
        check(param==self.objintparam_visibility_layer,'wrong parameter')
        return self.row['layer'][self.row['tips'].index(handle)]

    def getObjectSpecialProperty(self,handle):
        return self.row['properties'][self.row['tips'].index(handle)]


@contextmanager
def readback(w,stamp,compare):
    start = perf_counter_ns()
    s = w.sim
    check(w.active is None and not w.monitor_steps and w.truth.strict and w.receiver.sim is s
          and not w.receiver.failed and s.getSimulationTime()==stamp,'nonstationary read')
    req = request(w,stamp)
    row = s.callScriptFunction('stationPacket',w.receiver.station_handle,*req.values())
    digest = validate(req,row)
    state = Station(s,row)
    packed = perf_counter_ns()
    ref = None
    if compare:
        reference = ordinary(w,req)
        ref = validate(req,reference)
        check(ref==digest and reference==row,'station readback mismatch')
    checked = perf_counter_ns()
    receipt = dict(nonce=req['nonce'],digest=digest,stamp=stamp,reference=ref,
                   packet_ns=packed-start,reference_ns=checked-packed if compare else 0)
    with patch.multiple(w,sim=state,call=state.call):
        yield receipt
    check(w.sim is s and s.getSimulationTime()==stamp and w.active is None and not w.monitor_steps,
          'stamp or state changed during readback')
    receipt['total_ns'] = perf_counter_ns()-start
