"""v3 study design and optical subprocess, with a Windows-launcher-independent handshake."""
from contextlib import contextmanager
import os
import subprocess
from threading import Thread
from types import SimpleNamespace

import s2c_preflight_v3 as v3
import s2c_protocol_v3_1 as c


class Channel(v3.Channel):
    def launch(self,mode):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_preflight_worker_v3.py'),
            self.mem.name,mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def reader():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=reader,daemon=True).start()
        ack=self.receive(180)
        assert type(ack['pid']) is int and ack['pid']>0
        assert {k:v for k,v in ack.items() if k not in ('pid','hit_pixel_audit')}==dict(ready=True,mode=mode,
            legacy_comparator=mode=='pair',synthetic_warmups=5)
        assert bool(ack['hit_pixel_audit'])==(mode=='pair')
        self.serial=0;return ack


# Decorated context managers close over their original factory. Bind the
# generator itself so that smoke and study both use the exact same launcher.
channel=contextmanager(c.bind(v3.channel.__wrapped__,Channel=Channel))
frame_pairs=c.bind(v3.frame_pairs,c=c)
timing=c.bind(v3.timing,c=c,channel=channel,frame_pairs=frame_pairs)
paired=c.bind(v3.paired,c=c,channel=channel,frame_pairs=frame_pairs)


def run():
    g=c.start('offline');c.require_smoke()
    plan=c.read(c.PLAN);assert plan['history']==c.historical() and plan['smoke_sha256']==c.sha(c.SMOKE)
    assert not any(p.exists() for p in (c.START,c.PRE,c.PROTO,c.STORE))
    regressions={k:v3.green(p) for k,p in (('main_regression',c.REG),('learning_regression',c.LEARN))}
    names=[t for t in c.read(c.LEARN)['tests'] if t.startswith('test_stage2_s2c_v3.')]
    assert names==c.read(c.frozen.START)['learning_v3_tests'] and all(regressions.values())
    c.put(c.START,dict(plan=c.sha(c.PLAN),smoke_sha256=c.sha(c.SMOKE),sources={c.key(p):c.sha(p) for p in c.SOURCES},
        native_binding=c.sha(c.NATIVE),regressions={c.key(p):c.sha(p) for p in (c.REG,c.LEARN,c.COV)},learning_v3_tests=names,
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}))
    ready_io=SimpleNamespace(**(vars(c)|{'PARENT':c.v2.PARENT}))
    with channel('ready') as (p,_):c.bind(v3.base.ready_predictions,c=ready_io)(g,p)
    timing(g);paired(g)
    ready=c.bind(v3.base.ready_score,c=ready_io)(g)
    time,pair=c.read(c.TIME),c.read(c.PAIR);gates,tm,eq,fg=v3.metrics(time,pair)
    audit=pair['mode']['hit_pixel_audit']
    hits_ok=len(audit)==3 and all(z['visible_pixels']>=10 and not z['disagreements'] and z['refused_batches']<z['calls'] and max(z[k] for k in
        ('local_max_abs_m','side_max_abs','depth_max_abs_m'))<=1e-12 for z in audit)
    gates.update(ready_staging=ready['passed'],synthetic_numerics_and_parallax=hits_ok and regressions['learning_regression'],**regressions)
    assert set(gates)==set(c.GATES)
    c.put(c.PRE,dict(passed=all(gates.values()),gates=gates,timing=tm,equivalence=eq,foreground=fg,ready=ready,
        meets_fallback_ceiling_14=eq['new_fallback']<=14,numerical_tests=names,processes=[time['mode'],pair['mode']],
        precision=plan['precision'],started_sha256=c.sha(c.START),evidence={c.key(p):c.sha(p) for p in (c.SMOKE,c.TIME,c.PAIR,c.READY)},
        native=c.native(),live_attempts=0))
    print('v3.1 preflight',gates,flush=True)


if __name__=='__main__':run()
