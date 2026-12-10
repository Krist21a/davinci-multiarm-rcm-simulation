"""Four exclusive worker/port slots. No retries, replacements, or confirmation dispatcher."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import os
import shutil
import subprocess
import time
import traceback

import stage2_d2_protocol_v3 as cfg
from stage2_world_b_driver_v3 import worker
from throughput_probe import port_open

def batch(preflight):
    cfg.lock();PIN=cfg.registered_pin();cfg.verify_parents()
    p=cfg.read(cfg.PROTO);src=cfg.sources()
    assert p['status']=='REGISTERED_BY_USER' and p['d2']['active']
    bucket='preflight' if preflight else 'development'
    directory=cfg.PFSTORE if preflight else cfg.STORE
    assert not directory.exists() and shutil.disk_usage(directory.parent).free>=150_000_000_000
    assert not any(port_open(n) for port in cfg.PORTS for n in (port,port+20))
    if preflight:
        assert set(x.name for x in cfg.OUT.iterdir())=={'registration.json'}
        cfg.put(cfg.OUT/'binding.json',dict(protocol_sha256=PIN,source_sha256=src,
            initial_dirty=subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=cfg.ROOT).decode(),
            ports=cfg.PORTS,preflight_seeds=[243000,243009],full_launch_requires='positive independently audited hash receipt plus 150GB'))
    else:
        cfg.positive_receipt(PIN)
        assert cfg.read(cfg.OUT/'binding.json')['source_sha256']==src
    directory.mkdir(exist_ok=False)
    splits=['D2_preflight'] if preflight else ['D2_train','D2_cal','D2_val']
    for k in splits:
        (cfg.OUT/k).mkdir()
        if not preflight: (directory/k).mkdir()
    table=[e for k in splits for e in p['d2']['plan'][k]]
    progress=cfg.OUT/('preflight_progress.json' if preflight else 'progress.json')
    i=0;pending={};idle=list(cfg.PORTS);rows=[];halt=None;started=time.time()
    def log():
        tmp=progress.with_suffix('.tmp')
        cfg.put(tmp,dict(stage=bucket,epoch_start=started,wall_s=time.time()-started,planned=len(table),dispatched=i,
            completed=len(rows),halt=halt,active=[f'{x[0]["split"]}/{x[0]["index"]}' for x in pending.values()],results=rows))
        os.replace(tmp,progress)
    with ProcessPoolExecutor(max_workers=4) as pool:
        while i<len(table) or pending:
            while idle and i<len(table) and not halt:
                slot=idle.pop(0);e=table[i];i+=1;pending[pool.submit(worker,e,slot,PIN)]=(e,slot)
            log()
            if not pending: break
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for fut in done:
                e,slot=pending.pop(fut);idle.append(slot)
                try: rec=fut.result()
                except Exception: rec=dict(split=e['split'],index=e['index'],outcome='worker_error',error=traceback.format_exc(),ports_free=False,simulator_exited=False)
                rows.append(rec)
                if rec['outcome'] not in ('complete','finished_off_target','physical_veto') or not rec['ports_free'] or not rec['simulator_exited']:
                    halt=halt or dict(index=e['index'],split=e['split'],reason=rec['outcome'])
                print(e['split'],e['index'],rec.get('outcome'),rec.get('frames'),f'{len(rows)}/{len(table)}',flush=True)
            if halt and not pending: break
    log()
    from audit_markerless_stage2_d2_v3 import audit_batch
    return audit_batch(preflight)['passed']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true');g.add_argument('--full',action='store_true');a=parser.parse_args()
    raise SystemExit(0 if batch(a.preflight) else 1)
