"""Registered S2-B v2: same simulation, controller and gates; separate write-once namespace."""
from pathlib import Path
import subprocess
import sys
from types import FunctionType

import s2b_protocol as v1
from s2b_protocol import A1,B1,D,EXT,HEAD,HERE,M6,MODELS,PORT,ROOT,SAFE,STAGE,WEIGHT,checked,key,put,read,sha

PARENT=v1.OUT/'delivery_manifest.json'
PINS={**v1.PINS,PARENT:'2de376fae7762260dc39616f80417906eef3c1863885fd15e584d7296bb235d9'}
OUT=D.with_name('s2b_m6a_v2')
STORE=EXT/'markerless_stage2_s2b_v2'
PROTO=ROOT/'config/learn/markerless_stage2_s2b_m6a_v2.json'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2b_v2.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
TASK=ROOT/'scripts/task/run_stage2_s2b_m6a_v2.py'
TEST=ROOT/'scripts/tests/test_stage2_s2b_m6a_v2.py'
SOURCES=[Path(__file__),TASK,HERE/'s2b_m6a_worker_v2.py',HERE/'s2b_score_v2.py',TEST,*v1.SOURCES]


class Boundary(v1.Boundary):
    # Reuse the historical audit hook bytecode; only the six write destinations change.
    _old=v1.Boundary.__call__
    __call__=FunctionType(_old.__code__,dict(_old.__globals__,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,COV=COV,LEARN=LEARN))


def matrix():
    return [dict(e,seed=s,appearance_seed=s,rgbd_seeds=[512*s+i for i in range(10)])
            for s,e in enumerate(v1.matrix(),251000)]


def start(mode):
    assert mode in ('register','regression','live','seal') and __debug__ and sys.flags.dont_write_bytecode
    g=Boundary(mode);sys.addaudithook(g)
    for p,h in PINS.items():checked(p,h)
    parent=read(PARENT)
    for p in (*v1.SOURCES,v1.PROTO):checked(p,parent['sha256'][key(p)])
    assert read(A1)['weights']['hd']==PINS[WEIGHT]
    if mode!='register':
        reg=read(OUT/'registration.json');checked(PROTO,reg['protocol']);checked(Path(__file__),reg['guard'])
    return g


def register():
    start('register')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==HEAD
    assert not any(p.exists() for p in (PROTO,STORE,OUT,REG,COV,LEARN))
    assert {j['seed'] for j in matrix()}==set(range(251000,251008))
    old=read(v1.PROTO)
    assert old['jobs']==v1.matrix() and len(old['gates'])==5 and old['attempts']==1
    timing=old['timing'];assert timing.endswith('20 synthetic prewarm exposures, no study imagery.')
    OUT.mkdir();STORE.mkdir()
    put(PROTO,dict(old,stage='S2-B v2 / M6a only',parents={key(p):h for p,h in PINS.items()},
        jobs=matrix(),previous_protocol_sha256=sha(v1.PROTO),
        infrastructure='Runner assertions use _ensure; RemoteAPIClient is free to install its own __main__.require. Separate observer service: strict checkpoint, five all-zero four-channel tensors and CUDA sync before any real frame; no real reference or age/timestamp state is set by warmup.',
        timing=timing.replace('20 synthetic prewarm exposures','5 all-zero synthetic prewarm forwards'),
        original_gates_preserved=True))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),guard=sha(Path(__file__)),v1_delivery=PINS[PARENT]))
    print('registered',sha(PROTO))


if __name__=='__main__':register()
