"""Mechanical simulator-session and sensor snapshot plumbing only."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import time
import traceback
from types import SimpleNamespace

import numpy as np

import stage2_world_b_driver_v3 as drv
import s2c_protocol_v3_7 as frozen
import run_stage2_s2c_closed_loop_v2 as base
from s2c_preflight_v3_4 import calibration
from diag_stage2_world_b_bounds_v1 import pid_list
from s2o1_sim_session_v1 import snap

u=drv.u1


def _cleanup_exception(rec,phase):
    rec['cleanup_errors'].append(dict(phase=phase,traceback=traceback.format_exc()))


def _cleanup_violation(rec,phase,error):
    rec['cleanup_errors'].append(dict(phase=phase,error=error))
    return error


@contextmanager
def world(band,scratch,rec,port):
    assert port in (24950,24951,24952,24953)
    ports=(port,port+20)
    scratch=Path(scratch)
    rec.update(pid=None,sim_exited=False,ports_free=False,strict=False,final_rcm=None,final_tissue=None,
        truth={},unauthorized=None,cleanup_errors=[])
    if not scratch.is_dir() or any(scratch.iterdir()):
        raise RuntimeError('scratch must be an existing empty new directory')
    if not str(scratch.resolve()).isascii():
        raise RuntimeError('scratch must be ASCII-only for simulator scene staging')
    if any(u.port_open(port) for port in ports):
        raise RuntimeError('registered simulator port already active')

    task=frozen.read(frozen.ROOT/'config/task/cut_task.json')
    task['sheet']=drv.u1.staging.sheet(band)
    task['perception'].update(markers=False,mode='off',exclude_tcp_marker=True,material_pattern=False)
    model,limits=calibration()
    args=SimpleNamespace(host='127.0.0.1',port=ports[0],timeout=120.,stage_dir=scratch,
        scene=frozen.ROOT/u.spec.SCENE,trace=False,printed=False,model=model,scenario='nominal',occlusion_probe=None)
    proc=client=sim=w=p=None
    with (scratch/'sim.log').open('xb') as log:
        try:
            proc=subprocess.Popen([str(u.SIM_EXE),'-h',f'-GzmqRemoteApi.rpcPort={ports[0]}',f'-GwsRemoteApi.port={ports[1]}'],
                stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX=f'_s2diag_{port}'))
            rec['pid']=proc.pid
            deadline=time.monotonic()+args.timeout
            while not u.port_open(ports[0]):
                if proc.poll() is not None or time.monotonic()>deadline:
                    raise TimeoutError('dedicated simulator startup')
                time.sleep(.25)
            client,sim=u.connect(args)
            w=u.Stage(client,sim,args,task,mode='full')
            p,ready=base.initialize(w)
            assert w.controller_sha256==frozen.v1.STAGE and w.truth.strict and not w.markers
            yield (w,p,ready)
        finally:
            hard=[]
            if w is not None:
                try:
                    w.hold()
                except Exception:
                    _cleanup_exception(rec,'hold')
                try:
                    rec['strict']=bool(w.truth.strict)
                    rec['stage_sha256']=w.controller_sha256
                    rec['end_tick']=w.ticks
                except Exception:
                    _cleanup_exception(rec,'final_state')
                try:
                    rec['final_rcm']=w.call('getRCMStats')
                except Exception:
                    _cleanup_exception(rec,'final_rcm')
                if p is not None:
                    try:
                        rec.update(closures=p.closures,guard_calls=p.guard_calls,
                            mechanical_veto=p.report.get('mechanical_veto'))
                    except Exception:
                        _cleanup_exception(rec,'guard_receipt')
                    try:
                        rec['closed']=bool(p.closed())
                        rec['end_q']=w._tool_q(w.cutter)[0].tolist()
                    except Exception:
                        _cleanup_exception(rec,'final_guard')
                if w.sheet_origin is not None:
                    try:
                        with w.truth.purpose('scoring'):
                            rec['final_tissue']=w.truth.tissue_stats()
                    except Exception:
                        _cleanup_exception(rec,'final_tissue')
                try:
                    tagged={k:dict(v) for k,v in w.truth.reads_by_purpose.items()}
                    rec['truth']=tagged
                    rec['unauthorized']=(sum(w.truth.reads.values())-
                        sum(sum(v.values()) for k,v in tagged.items() if k in base.ALLOWED))
                except Exception:
                    _cleanup_exception(rec,'truth_accounting')
                if rec.get('unauthorized')!=0:
                    hard.append('unauthorized truth reads')
            if client is not None:
                try:
                    u.stop_simulation(client,sim)
                except Exception:
                    _cleanup_exception(rec,'stop_simulation')
                try:
                    client.socket.close(linger=0)
                except Exception:
                    _cleanup_exception(rec,'close_socket')
                try:
                    client.context.term()
                except Exception:
                    _cleanup_exception(rec,'close_context')
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                    try:
                        proc.wait(12)
                    except subprocess.TimeoutExpired:
                        proc.kill();proc.wait()
                except Exception:
                    _cleanup_exception(rec,'terminate_simulator')
                try:
                    proc.stdin.close()
                except Exception:
                    _cleanup_exception(rec,'close_stdin')
                rec['sim_exited']=proc.poll() is not None
            try:
                rec['ports_free']=not any(u.port_open(port) for port in ports)
            except Exception:
                _cleanup_exception(rec,'port_check')
                rec['ports_free']=False
            remaining=None
            try:
                remaining=[v for v in pid_list() if v==rec['pid']]
            except Exception:
                _cleanup_exception(rec,'pid_check')
            if not rec['sim_exited']:
                hard.append(_cleanup_violation(rec,'simulator_exit','simulator process did not exit'))
            if not rec['ports_free']:
                hard.append(_cleanup_violation(rec,'ports_free','registered simulator ports remain open'))
            if remaining is None:
                hard.append('simulator process verification failed')
            elif remaining:
                hard.append(_cleanup_violation(rec,'simulator_pids','simulator process remains: '+','.join(map(str,remaining))))
            if rec['cleanup_errors']:
                hard.append('cleanup errors recorded')
            if hard:
                raise RuntimeError('simulator session hard stop: '+'; '.join(dict.fromkeys(hard)))
