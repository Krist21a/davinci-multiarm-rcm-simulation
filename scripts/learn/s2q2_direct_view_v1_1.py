"""Q2 direct-view v1.1: unchanged v1 replay, with the four missing static role descriptors."""
from pathlib import Path
import sys

import s2q2_direct_view_v1 as old
import s2q2_direct_roles_preflight_v1 as pre


v=old.v
bind=old.q.p1.bind
NAME='s2q2_direct_view_v1_1'
OUT=old.OUT.with_name(NAME)
STORE=v.EXT/NAME
PROTO=old.PROTO.with_name(NAME+'.json')
REG,START,CAP,PRED,DEC,MAN=[OUT/p.name for p in (old.REG,old.START,old.CAP,old.PRED,old.DEC,old.MAN)]
PREFLIGHT='ac7134be8727856d1317fb04b2d43c0cad0b2bca3aea6222b23b42976c400b19'
EXTRA=tuple(v.ROOT/f'config/instruments/{k}.json' for k in ('420006','420172','420093','legacy_lnd'))
META=(*old.META,*EXTRA)
SRC=(Path(__file__).resolve(),*old.SRC)
LINEAGE=dict(direct_v1=pre.PARENT,roles_preflight=PREFLIGHT)
paths=dict(OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,START=START,CAP=CAP,PRED=PRED,DEC=DEC,MAN=MAN,SRC=SRC,META=META)
folder=bind(old.folder,STORE=STORE)
guard=bind(old.bind_guard,folder=folder,**paths)
setup=bind(old.setup,bind_guard=guard,**paths)
run_one=bind(old.run_one,folder=folder)
captures=bind(old.captures,**paths)
capture=bind(old.capture,setup=setup,run_one=run_one,folder=folder,**paths)
predict=bind(old.predict,setup=setup,captures=captures,folder=folder,**paths)
score=bind(old.score,setup=setup,captures=captures,folder=folder,**paths)


def plan():
    _,caps,*_=setup('plan')
    assert not any(p.exists() for p in (OUT,STORE,PROTO))
    assert old.q.p1.process_check()['ok'] and old.shutil.disk_usage(v.EXT).free>4*1024**3
    # These are immutable registration witnesses, not grants to acquisition or the optical worker.
    caps.update([old.MAN,old.PROTO,old.DEC,pre.MAN,pre.PROTO,pre.DEC])
    m=v.read(v.CHECK(old.MAN,LINEAGE['direct_v1']));pf=v.read(v.CHECK(pre.MAN,LINEAGE['roles_preflight']))
    assert pf['parent']==LINEAGE['direct_v1'] and m['status']=='DIRECT_REPLAY_HARD_STOP'
    for p in old.SRC:v.CHECK(p,m['files'][v.KEY(p)])
    hist=v.read(v.CHECK(old.PROTO,m['files'][v.KEY(old.PROTO)]))
    failed=v.read(v.CHECK(old.DEC,m['files'][v.KEY(old.DEC)]))
    tested=v.read(v.CHECK(pre.PROTO,pf['files'][v.KEY(pre.PROTO)]))
    result=v.read(v.CHECK(pre.DEC,pf['files'][v.KEY(pre.DEC)]))
    assert failed['predictions'] is None and not failed['rows'] and failed['cleanup']['ok']
    assert tested['extra_config_reads']==list(map(v.KEY,EXTRA)) and tested['parent']==LINEAGE['direct_v1']
    assert result['status']=='DIRECT_ROLE_PREFLIGHT_OK' and result['episode_access_denied'] and result['cleanup']['ok']
    assert result['closures']==result['attempted_episodes']==result['result']['max_joint_delta']==0
    assert hist['meta']=={v.KEY(p):v.sha(p) for p in old.META} and hist['source']=={v.KEY(p):v.sha(p) for p in old.SRC}
    meta={v.KEY(p):v.sha(p) for p in META}
    assert all(meta[v.KEY(p)]==tested['pins'][v.KEY(p)] for p in META)
    assert set(meta)-set(hist['meta'])==set(map(v.KEY,EXTRA)) and hist['parent']==old.PIN and hist['episodes']==list(old.EP)
    spec=dict(hist,meta=meta,source={v.KEY(p):v.sha(p) for p in SRC},lineage=LINEAGE,extra_readonly_role_descriptors=list(map(v.KEY,EXTRA)))
    OUT.mkdir();STORE.mkdir()
    v.put(PROTO,spec)
    v.put(REG,dict(protocol=v.sha(PROTO),parent=old.PIN,lineage=LINEAGE))


if __name__=='__main__':{'plan':plan,'capture':capture,'predict':predict,'score':score}[sys.argv[1]]()
