"""First support request only. Camera measurements cannot authorize a continuation."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

import phase4_tooth_request as reader
from phase4_recovery_hold import observed,digest,require


def image_pair(anchor,loaded,reference,images,ids):
    """Supply exactly the loaded optical axes, landmarks and seven RGB-D packets to the worker."""
    require(len(images)==3 and len(ids)==len(set(ids))==7 and all(digest(k) for k in ids)
            and anchor['observed'] and anchor['bound'] and anchor['digest']==ids[0],'different loading image')
    fields = dict(axis=np.asarray(anchor['u'],float),stations=np.asarray(reference['facts']['xyz'],float)[:,[0,2]])
    def add(key,pixels):
        for item,array in zip(reader.FIELDS,pixels,strict=True):
            fields[key+'_'+item] = array
    add('ref',loaded)
    for i,(hd,wide) in enumerate(images):
        add('hd_'+str(i),hd)
        add('wide_'+str(i),wide)
    require(list(fields)==reader.KEYS,'unexpected channels')
    buf = BytesIO()
    start = perf_counter_ns()
    np.savez(buf,**fields)
    child = subprocess.run([sys.executable,'-I','-B',str(Path(reader.__file__).resolve())],
                           input=buf.getvalue(),capture_output=True,timeout=180)
    require(child.returncode==0,child.stderr[-1024:].decode(errors='replace'))
    r = json.loads(child.stdout)
    require(r['images']==ids and r['authority'] is False,'unbound visual estimate')
    return r,(perf_counter_ns()-start)*1.e-6


def first_request(visual,events,anchor):
    """Never infer a pull request from grasper movement alone, or spend future observations."""
    ids = visual['images']
    require(len(ids)==len(set(ids))==7 and all(digest(k) for k in ids) and visual['authority'] is False
            and len(events)==len(visual['intervals'])==len(visual['patches'])==2
            and digest(anchor) and events[0]['ids'][1]!=events[1]['ids'][1],'unpaired observations')
    for j,event in enumerate(events):
        x = event['reply']['current']
        require(x['transverse']['ids']==[ids[0],ids[3+2*j]] and event['ids'][0]==anchor
                and digest(event['ids'][1]) and event['ids'][1]!=anchor,'changed width image')
    gains,radii = reader.calibration()
    require(reader.direction.forecast(visual['samples'],gains)==visual['wide'] and
            all(s['images']==ids[:3]+ids[3+2*j:5+2*j] and
                reader.bounds.screen(reader.direction.measure(s['channels']),radii)==visual['intervals'][j]
                for j,s in enumerate(visual['samples'])),'different measurement')
    caps = []
    for event in events:
        x = event['reply']['current']
        try:
            action,error,_ = observed(event)
        except ValueError:
            return dict(reason='no_direct_span',first_mm=None,authority=False)
        if action!='would_pull' or x['transverse']['result']['guarded']['action']!='would_pull':
            return dict(reason='no_pull',first_mm=None,authority=False)
        caps.append(min(.60,1.5*error))
    if any(r['labels']['combined']!='inward' or r['labels']['wide_motion']!='inward'
           for r in visual['intervals']):
        return dict(reason='separation_uncertain',first_mm=None,authority=False)
    plan = reader.native.substitute(visual['wide'],visual['patches'])
    require(plan==visual['estimate'],'modified allocation')
    if plan is None:
        return dict(reason='no_paired_estimate',first_mm=None,authority=False)
    mm = [v*12./30. for v in plan['mm']]
    if not all(0.<v<=min(caps) and v/12.<=.05 for v in mm):
        return dict(reason='insufficient_budget',first_mm=None,authority=False)
    return dict(reason='first_only',first_mm=mm,authority=False)
