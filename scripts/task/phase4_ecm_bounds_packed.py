"""Use binary vertex and index buffers in a stopped scene. Avoid large RPC number lists."""
from pathlib import Path
from time import monotonic,sleep

import numpy as np

import phase4_ecm_bounds as first
from phase4_ecm_bounds import previous,ROOT,HOME,DATA,read,sha,check,emit,pilot,scene,PAD,summary,verify

ID = 'phase4_ecm_bounds_v2'
OUT = DATA/ID
BASE = first.BASE
PIN = first.PIN
ATTEMPT = 'b68b1de217247dc050b60e611a3945aa3fa7d0b009fa443b2ae7221d5bfe85ff'
LUA = """
local sim=require 'sim'
function sysCall_init() end
function shapeReaderReady()
    return sim.getSimulationState()==sim.simulation_stopped
end
function readMesh(h,name)
    assert(shapeReaderReady() and sim.getObjectAlias(h)==name and sim.getObjectType(h)==sim.object_shape_type)
    local v,i=sim.getShapeMesh(h)
    local s,p=sim.getShapeBB(h)
    assert(#v%3==0 and #i%3==0)
    return {v=sim.packDoubleTable(v),i=sim.packInt32Table(i),nv=#v,ni=#i,size=s,pose=p}
end
"""


def registration():
    plan = first.registration()
    check(sha(first.OUT/'start.json')==ATTEMPT and read(first.OUT/'start.json')==plan
          and not (first.OUT/'summary.json').exists(),'different interrupted scan')
    plan['sources'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return dict(plan,id=ID,interrupted=ATTEMPT,
                transport='The first RPC mesh transfer timed out. Preserve that incomplete scan. '
                          'Use packed doubles and signed 32-bit indices from the same scene. '
                          'No normal arrays needed. The original verification and criteria are unchanged.')


def unpack(r):
    v,i = np.frombuffer(r['v'],dtype='<f8'),np.frombuffer(r['i'],dtype='<i4')
    check(len(v)==r['nv'] and len(i)==r['ni'],'missing vertex or face')
    return verify(r['size'],r['pose'],v,i)


def inspect(args):
    check(args.out.resolve()==args.stage_dir.resolve()==OUT and args.port==24780 and args.workers==1
          and args.host=='127.0.0.1' and scene.SCENE==scene.simtools.ARTICULATED_SCENE,'wrong scene')
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    with scene.optics.lane.dedicated(args.launch_simulator,args.port,OUT/'simulator.log') as proc:
        client,s = scene.simtools.connect(args)
        copy = scene.simtools.load_scene(client,s,args,scene.SCENE,'stopped.ttt')
        check(s.getSimulationState()==s.simulation_stopped and sha(copy)==plan['scene'],'unexpected state')
        by = scene.simtools.aliases(s)
        check(len({by[k] for k in plan['objects']})==79,'aliased shapes')
        handle = s.createScript(s.scripttype_customization,LUA,0,'lua')
        try:
            until = monotonic()+10.
            while True:
                try:
                    ready = s.callScriptFunction('shapeReaderReady',handle)
                    break
                except Exception:
                    if monotonic()>=until:
                        raise
                    sleep(.1)
            check(ready is True,'unexpected movement')
            for name in plan['objects']:
                print('shape',name,flush=True)
                rows[name] = unpack(s.callScriptFunction('readMesh',handle,by[name],name))
        finally:
            s.removeObjects([handle])
        check(s.getSimulationState()==s.simulation_stopped,'simulation started')
    check(plan==registration() and proc['exited'] and proc['ports_free'],'incomplete inspection')
    emit(OUT/'boxes.json',rows)
    result = dict(summary(plan,rows),start=sha(OUT/'start.json'),boxes=sha(OUT/'boxes.json'),exited=True)
    emit(OUT/'summary.json',result)
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    inspect(pilot.parser().parse_args())
