"""Two optical comparison instants, one unchanged loaded reference. No motion interface."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import phase4_stationary_support as support
import phase4_third_fixture_optics as surface


def require(ok):
    if not ok:
        raise ValueError('invalid paired observation')


def local(base,now,axes,loaded,direct):
    require(direct['current'] is None and axes['bound'] and axes['observed'])
    inputs = dict(axes=np.array([axes['u'],axes['v']],float),half=np.asarray(axes['half_mm']))
    for i,(pixels,reply) in enumerate(((base,loaded),(now,direct))):
        stations = np.array(reply['facts']['xyz'],float)[:,[0,2]]
        if i:
            stations[:,0] = 0.
        for k,x in zip(surface.jaw.FIELDS,(*pixels,stations),strict=True):
            inputs[k+'_'+str(i)] = x
    buf = BytesIO()
    np.savez(buf,**inputs)
    job = subprocess.run([sys.executable,'-I','-B',str(Path(surface.__file__).resolve())],
                         input=buf.getvalue(),capture_output=True,timeout=120)
    require(job.returncode==0)
    result = json.loads(job.stdout)
    require(result['images']==[axes['digest'],surface.jaw.fingerprint(now)] and result['negatives']==2
            and not result['authority'] and list(result['methods'])==list(surface.METHODS))
    return dict(images=result['images'],local={k:result['methods'][k] for k in support.LOCAL},
                ms=result['ms'],negatives=2)


def decide(local_view,pairs,radii):
    require(list(pairs)==['park','restart'] and local_view['negatives']==2
            and len(set(local_view['images']))==2)
    states = {}
    seen = set()
    for name,item in pairs.items():
        ids = item['images']
        require(len(ids)==len(set(ids))==5 and local_view['images']==[ids[0],ids[3]]
                and not item['authority'] and item['missing']==4
                and (not seen or seen.intersection(ids)=={ids[0],ids[3],ids[4]}))
        seen.update(ids)
        v = support.evidence(item['measurements'],local_view['local'],radii)
        require(not v['authority'] and (item['uncertainty']['labels']['combined']=='quiet')==v['consistent']['width'])
        states[name] = v
    a,b = states.values()
    require(a['consistent']['local']==b['consistent']['local'])
    tests = dict(local=a['consistent']['local'],park=a['consistent']['joint'],restart=b['consistent']['joint'])
    tests['both'] = tests['park'] and tests['restart']
    return dict(states=states,tests=tests,authority=False)


def measure(read_pair,axes,loaded,initial,origins,current,direct,radii):
    require(len(current)==2 and list(origins)==['park','restart'])
    local_view = local(initial,current[0],axes,loaded,direct)
    pairs = {name:read_pair(axes,loaded,[initial,*images,*current],radii) for name,images in origins.items()}
    return dict(decide(local_view,pairs,radii),pairs=pairs,local=local_view)
