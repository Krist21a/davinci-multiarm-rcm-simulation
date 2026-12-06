"""No-data, stopped-scene preflight after the direct capture's pre-home role dependency refusal."""
from pathlib import Path
import sys
import traceback

import s2q2_direct_view_v1 as d
import instrument_guard as roles
from simtools import aliases


v=d.v
NAME='s2q2_direct_roles_preflight_v1'
OUT=d.OUT.with_name(NAME)
PROTO=d.PROTO.with_name(NAME+'.json')
REG=OUT/'registration.json'
START=OUT/'started.json'
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PARENT='5c626280fbbc7f2c006e8087db0272a916e4e3e40a39705246b31f8401aa02d3'
MODELS=('420006','420179','420172','420093','legacy_lnd')
DESCRIPTORS=[v.ROOT/f'config/instruments/{n}.json' for n in MODELS]
CONFIG=sorted(set(DESCRIPTORS)|set(d.META),key=str)
SCENE=d.folder(345)/'scratch/cut_task.ttt'
SCENE_PIN='8bff1b9e5af8c98a969d8ba6d6c2ea722c3e8070540439edeb84e27eda81c8d7'
SRC=[Path(__file__).resolve(),Path(d.__file__),Path(roles.__file__),Path(roles.inst.__file__),Path(d.slat.session.__file__)]


def setup(mode):
    outputs=[PROTO,REG] if mode=='plan' else [START,DEC,MAN]
    v.restrict(v.ROOT,v.EXT,[d.MAN,d.DEC,REG,PROTO,SCENE,*CONFIG,*outputs],outputs,[OUT] if mode=='plan' else [])
    parent=v.read(v.CHECK(d.MAN,PARENT))
    assert v.read(v.CHECK(d.DEC,parent['files'][v.KEY(d.DEC)]))['status']=='DIRECT_REPLAY_HARD_STOP'
    assert roles.MODELS==list(MODELS)
    v.CHECK(SCENE,SCENE_PIN)
    pins={v.KEY(p):v.sha(p) for p in [*CONFIG,*SRC]}
    if mode!='plan':
        spec=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert spec['pins']==pins and spec['parent']==PARENT
    return pins


def plan():
    pins=setup('plan');assert not OUT.exists() and not PROTO.exists()
    OUT.mkdir();v.put(PROTO,dict(parent=PARENT,pins=pins,scene_sha256=SCENE_PIN,
        extra_config_reads=[v.KEY(p) for p in DESCRIPTORS if p not in d.META],
        scope='Infrastructure only. Open only enumerated configuration files and hash-checked pristine disposable scene copy. Run stock five-candidate role guard on four arms in stopped CoppeliaSim. No episode packets, scorer, engine stepping, collector, home, grasp, cut, optics or reattempt. Refuse a dataset read. Require unchanged joint positions and time and all four role identifications. Not a new batch or evidence for contact observability.'))
    v.put(REG,dict(protocol=v.sha(PROTO),parent=PARENT))


def run():
    setup('run');probe=d.q.STORE/'ep345/episode.json'
    try:
        with probe.open('rb'):pass
    except PermissionError:pass
    else:raise AssertionError('preflight could open episode data')
    v.put(START,dict(protocol=v.sha(PROTO)));error=None;result={};ok=False
    try:
        with d.slat.session.stopped() as (s,pid):
            s.loadScene(str(SCENE));by=aliases(s);stamp=s.getSimulationTime()
            assert s.getSimulationState()==s.simulation_stopped and not roles._GEOMETRY
            joints=s.getObjectsInTree(s.handle_scene,s.object_joint_type,0)
            q0=[s.getJointPosition(h) for h in joints]
            accepted,details=roles.check(s,by,v.read(d.ac.lane.frozen.META[0]),roles.inst.roles())
            result=dict(pid=pid,identified={arm:r['identified'] for arm,r in details.items()},
                        comparisons={arm:sorted(r['identification']['scores_m']) for arm,r in details.items() if 'identification' in r},
                        time=stamp,joint_count=len(joints),max_joint_delta=max(abs(a-s.getJointPosition(h)) for h,a in zip(joints,q0,strict=True)))
            assert accepted and all(r['ok'] for r in details.values()) and set(result['identified'])=={'psm1','psm2','psm3','ecm'}
            assert all(xs==sorted(MODELS) for xs in result['comparisons'].values())
            assert result['max_joint_delta']<=1e-7 and s.getSimulationTime()==stamp and s.getSimulationState()==s.simulation_stopped
            ok=True
    except Exception:
        error=traceback.format_exc();ok=False
    clean=d.q.p1.process_check();ok=ok and clean['ok']
    v.put(DEC,dict(status='DIRECT_ROLE_PREFLIGHT_OK' if ok else 'DIRECT_ROLE_PREFLIGHT_HARD_STOP',
        result=result,error=error,cleanup=clean,episode_access_denied=True,attempted_episodes=0,closures=0,protocol=v.sha(PROTO)))
    v.put(MAN,dict(parent=PARENT,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,DEC]}))
    print(v.read(DEC),v.sha(MAN))


if __name__=='__main__':{'plan':plan,'run':run}[sys.argv[1]]()
