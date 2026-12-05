"""P1a acquisition relaunch on new IDs after a zero-image RemoteAPI namespace failure."""
from pathlib import Path
import sys

import s2o1_partial_protocol_v1 as parent
import s2o1_partial_capture_v1 as acquisition
import s2o1_partial_screen_v1 as screening
import stage2_world_b_driver_v3 as driver

base=parent.base
bind=base.bind
ROOT,HERE,BANDS,ROWS,MIN_PARTIAL=parent.ROOT,parent.HERE,parent.BANDS,parent.ROWS,parent.MIN_PARTIAL
NAME='s2o1_partial_observability_v1_1'
OUT=parent.OUT.with_name(NAME)
STORE=parent.STORE.with_name(NAME)
PROTO=ROOT/'config/learn'/f'{NAME}.json'
PARENT=parent.OUT/'delivery_manifest.json'
PIN='a37013dcc124f00c73f2cf12088229419b1f4d98c6ce05e086a76a1fc4502a33'
OWN=[Path(__file__),*parent.OWN]
SOURCES=[Path(__file__),*parent.SOURCES]
read,sha,put=parent.read,parent.sha,parent.put
jobs=bind(parent.jobs,SEED_BASE=4100100)
boundary=bind(parent.boundary,OUT=OUT,STORE=STORE,PROTO=PROTO)


def locks():
    h=parent.locks()
    m=read(base.checked(PARENT,PIN))
    assert m['status']=='HARD_STOP_INTEGRITY_OR_ACQUISITION' and m['parent']==parent.PIN
    for n,v in m['sha256'].items():base.checked(ROOT/n,v)
    receipt=read(parent.OUT/'scan_receipt.json')
    assert receipt['completed']==0 and len(receipt['attempts'])==1 and receipt['attempts'][0]['frames']==0
    assert read(parent.OUT/'decision.json')['cleanup']
    assert acquisition.collect.__globals__ is not sys.modules['__main__'].__dict__
    assert acquisition.collect.__globals__['require'] is driver.require
    return {**h,base.key(Path(__file__)):sha(Path(__file__))}


def put_plan(path,value):
    if path==PROTO:
        value=dict(value,stage='P1a v1.1: identical development acquisition, namespaced launcher',
            experiment_parent=parent.PIN,parent_zero_frame_scan=PIN,
            change='Import original acquisition module instead of running it as __main__. ZMQ writes __main__.require; never use it as the physics guard. All motions, gating, labels and sampling identical; entirely fresh development IDs.')
    put(path,value)


_paths=dict(OUT=OUT,STORE=STORE,PROTO=PROTO,OWN=OWN,PIN=PIN,locks=locks,jobs=jobs,boundary=boundary)
plan=bind(parent.plan,**_paths,put=put_plan)
verify=bind(parent.verify,**_paths)


def main():
    cfg=sys.modules[__name__]
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='capture':bind(acquisition.run,cfg=cfg)( )
    elif sys.argv[1]=='seal':bind(screening.run,cfg=cfg)()
    else:raise ValueError('expected plan/capture/seal')


if __name__=='__main__':main()
