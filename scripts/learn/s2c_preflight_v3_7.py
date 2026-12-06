"""Run the frozen v3.6 directed tests once; observe the host outside the timed path."""
import locale
from datetime import datetime, timezone
import subprocess
import traceback

import s2c_preflight_v3_6 as frozen
import s2c_protocol_v3_7 as c

channel=frozen.channel
COMMANDS=(
    ('powercfg',('powercfg','/getactivescheme')),
    ('nvidia_smi',('nvidia-smi','--query-gpu=name,pstate,clocks.gr,clocks.mem,power.draw,clocks_event_reasons.active','--format=csv,noheader')),
)


def _decode(raw):
    for enc in ('utf-8-sig',locale.getpreferredencoding(False),'oem'):
        try:return raw.decode(enc).strip()
        except (UnicodeDecodeError,LookupError):pass
    return raw.decode('ascii','backslashreplace').strip()


def telemetry():
    snapshot={'utc':datetime.now(timezone.utc).isoformat()}
    for key,cmd in COMMANDS:
        argv=list(cmd)
        try:
            p=subprocess.run(argv,stdin=subprocess.DEVNULL,capture_output=True,shell=False,timeout=15,check=False)
            row=dict(returncode=p.returncode,stdout=_decode(p.stdout),stderr=_decode(p.stderr))
        except (OSError,subprocess.TimeoutExpired) as exc:
            row=dict(returncode=None,stdout='',stderr=str(exc))
        snapshot[key]=dict(argv=argv,**row)
    return snapshot


def cold(g,result):
    host=result['host_telemetry']={'before':telemetry()}
    try:return frozen.cold(g,result)
    finally:host['after']=telemetry()


def run():
    g=c.start('offline');c.require_smoke();plan=c.read(c.PLAN)
    assert c.historical()==plan['history'] and not any(p.exists() for p in (c.START,c.READY,c.PRE,c.STORE,c.PROTO))
    gates=dict.fromkeys(c.GATES)
    gates.update(frozen_assets=True,smoke=True,main_regression=frozen.old.green(c.REG),learning_regression=frozen.old.green(c.LEARN))
    assert gates['main_regression'] and gates['learning_regression']
    sources={c.key(p):c.sha(p) for p in c.SOURCES};assert sources==plan['sources']
    c.put(c.START,dict(plan=c.sha(c.PLAN),sources=sources,native_binding=c.sha(c.NATIVE),
        regressions={c.key(p):c.sha(p) for p in (c.REG,c.COV,c.LEARN)}))
    # v3.6 has no online packets: replay exactly its signed v3.5/v3.4 inputs.
    hs=c.read(c.checked(c.frozen.PARENT,c.frozen.PARENT_SHA))['online_external_sha256'];result={}
    for name,check in (('b1_open_chart_and_op_stability',lambda:frozen.first_bites(g,hs,result)),
                       ('per_hold_passive_after_active',lambda:frozen.hold(g,hs,result)),
                       ('terminal_stroke_and_single_shot_cert',lambda:frozen.terminal(g,hs,result)),
                       ('alignment_prior_and_cold_wake',lambda:frozen.anchors(g,result) and cold(g,result))):
        try:
            gates[name]=bool(check())
            if 'host_telemetry' in result:
                for snap in result['host_telemetry'].values():
                    if any(snap[key]['returncode']!=0 or not snap[key]['stdout'] for key,_ in COMMANDS):
                        raise RuntimeError('required external host telemetry unavailable')
        except Exception as exc:
            result['error']=dict(gate=name,error=str(exc),traceback=traceback.format_exc());gates[name]=False
        if not gates[name]:break
    c.put(c.READY,result)
    c.put(c.PRE,dict(passed=all(x is True for x in gates.values()),gates=gates,started_sha256=c.sha(c.START),native=c.native(),
        evidence={c.key(p):c.sha(p) for p in (c.READY,c.SMOKE)},directed=result))
    print(gates,result.get('error',''),flush=True)


if __name__=='__main__':run()
