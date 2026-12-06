"""Repair only the cached-up2 handoff after v1's pre-calibration startup failure."""
from pathlib import Path
import sys

import s2q3_read_preflight_v1 as old


v=old.v
bind=old.q2.bind
NAME='s2q3_read_preflight_v1_1'
OUT=old.OUT.with_name(NAME)
PROTO=old.PROTO.with_name(NAME+'.json')
REG,TH,START,PRED,DEC,MAN=[OUT/p.name for p in (old.REG,old.TH,old.START,old.PRED,old.DEC,old.MAN)]
W=old.W.with_name('s2q3_read_adapter_v1_1.py')
SRC=[Path(__file__).resolve(),W,*old.SRC]
base=dict(OUT=OUT,PROTO=PROTO,REG=REG,TH=TH,START=START,PRED=PRED,DEC=DEC,MAN=MAN,SRC=SRC,W=W)
previous='f71ac448b04c36404b400c36c21b19d5735cf6fe6cf84207ada1fbaffdd87b06'
inherited=bind(old.setup,**base)


def setup(mode):
    caps,prior,qm,spec,js=inherited(mode)
    caps.update([old.MAN,old.DEC,old.TH])
    m=v.read(v.CHECK(old.MAN,previous));d=v.read(v.CHECK(old.DEC,m['files'][v.KEY(old.DEC)]))
    assert d['status']=='PREFLIGHT_INCOMPLETE' and d['frames']==0
    v.CHECK(old.TH,m['files'][v.KEY(old.TH)])
    return caps,prior,qm,spec,js


plan=bind(old.plan,**base,setup=setup)
# Reapply the original contextmanager wrapper to the rebound generator.
run=bind(old.run,**base,setup=setup,channel=old.contextmanager(bind(old.channel.__wrapped__,W=W)))
score=bind(old.score,**base,setup=setup)


def threshold():
    setup('threshold');parent=v.read(old.TH)
    v.put(TH,dict(parent,protocol=v.sha(PROTO),threshold_parent=v.sha(old.TH),startup_failure=previous))


if __name__=='__main__':{'plan':plan,'threshold':threshold,'run':run,'score':score}[sys.argv[1]]()
