"""Write-once regressions, literal gate decisions and source/data receipts."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import s2u3a1_protocol as cfg


def seal():
    from diag_stage2_world_b_bounds_v1 import history,pid_list
    from throughput_probe import port_open
    g=cfg.start('seal');o=cfg.OUT
    eq=cfg.read(o/'solver_equivalence_d2cal_final.json');ob=cfg.read(o/'eval_outboard_v2_1.json')
    pose=cfg.read(o/'eval_detector_fast.json');lat=cfg.read(o/'latency_u3a1.json');probe=cfg.read(o/'eval_tcp_occlusion_probe.json')
    assert eq['passed'] and cfg.sha(o/'solver_equivalence_d2cal_final.json')==ob['binding']['equivalence']==probe['equivalence_sha256']
    assert ob['binding']==lat['binding']==pose['binding']==cfg.read(o/'val_started.json')
    parent=cfg.read(cfg.PARENT);d2=cfg.read(cfg.D/'delivery_manifest.json')
    # Hash only the exact authenticated repository inventory, not the raw split data.
    code="""from pathlib import Path
import sys,hashlib,json,os
root=Path.cwd()
def hook(e,args):
 if e not in ('open','os.scandir','os.listdir'):return
 if not isinstance(args[0],(str,bytes,os.PathLike)):return
 p=Path(os.path.abspath(os.fsdecode(args[0])))
 if p.drive.lower()=='f:' or {s.lower() for s in p.parts}&{'h1_holdout','h2_confirm'}:raise PermissionError('forbidden')
 if e=='open' and args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND):raise PermissionError('read only')
sys.addaudithook(hook);counts={}
for ver in ('s2u3a_v1','d2_v3'):
 folder=root/'validation/task/markerless_stage2_v1'/ver;p=folder/'delivery_manifest.json';hs=json.loads(p.read_bytes())['sha256']
 for n,h in hs.items():
  with (root/n).open('rb') as handle:assert hashlib.file_digest(handle,'sha256').hexdigest()==h,n
 bound={(root/n) for n in hs if (root/n).is_relative_to(folder)}|{p};assert bound=={x for x in folder.rglob('*') if x.is_file()}
 counts[ver]=len(hs)
print(json.dumps(counts))"""
    archives=json.loads(subprocess.check_output([sys.executable,'-B','-c',code],cwd=cfg.ROOT))
    hist=history();assert hist==d2['frozen_history_reverified']
    assert not pid_list() and not any(port_open(n) for p in cfg.PORTS for n in (p,p+20))
    checks={};original={};stats=pose['original_broad_gate']
    for v in cfg.VIEWS:
        go=ob['summary'][v]['gates'].copy();original[v]=go.pop('strict_monotone')
        checks['outboard_'+v]=go
        for s in cfg.STREAMS:
            k=v+'_'+s;gs=stats[k]['gates'].copy();original[k+'_broad_occlusion']=gs.pop('occlusion')
            checks[k]=dict(**gs,probe_zero_false_accept=probe['summary'][k]['passed'])
        checks['latency_'+v]=dict(target_120ms=lat['views'][v]['summary']['target_120ms'],original_200ms=lat['views'][v]['summary']['serial_budget_pass'])
    cfg.put(o/'decision.json',dict(status='OFFLINE_HARD_STOP',all_requested_passed=all(all(x.values()) for x in checks.values()),
             gates=checks,original_gate_comparators=original,detector_equivalence=eq['passed'],reused_d2_val=True,
             note='Non-tip CAD overlap is not evidence of wrist identity. No M6b policy tested. This probe is a finite development negative control, not H1/H2 confirmation.'))
    reports=[cfg.REG,cfg.COV,cfg.LEARN];regs={k:cfg.read(p) for k,p in (('main',cfg.REG),('learning',cfg.LEARN))}
    assert all(r['success'] and not any(r[k] for k in ('errors','failures','skipped')) for r in regs.values())
    final={k:cfg.read(o/n) for k,n in [('main','regressions_postkernel.json'),('learning','learning_tests_postkernel.json')]}
    assert all(r['success'] and not any(r[k] for k in ('errors','failures','skipped')) for r in final.values())
    src=[*cfg.HERE.glob('*u3a1*.py'),cfg.HERE/'s2u3a1_hit_kernel.cpp',cfg.HERE/'probe_stage2_tcp_occlusion_v1.py',cfg.HERE/'test_stage2_u3a_1_learning.py',cfg.ROOT/'scripts/tests/test_stage2_u3a_1_v1.py']
    hs={cfg.key(p):cfg.sha(p) for p in [*src,*reports,cfg.PROTO,*o.glob('*.json')]};assert all(b'\r' not in (cfg.ROOT/n).read_bytes() for n in hs)
    ext={}
    for p in cfg.PROBE.rglob('*'):
        if p.is_file():ext[str(p.relative_to(cfg.PROBE).as_posix())]=cfg.sha(p)
    for r in cfg.read(o/'probe_capture.json')['runs']:
        folder=cfg.PROBE/f"ep{r['index']:05d}";m=cfg.read(cfg.checked(folder/'manifest.json',r['sha256']))
        for f in m['frames']:assert ext[(folder.name+'/'+f['name'])]==f['sha256']
    w=cfg.read(o/'waist_weights.json')['weights'];assert all(cfg.checked(Path(r['path']),r['sha256']) for r in w.values())
    cfg.put(o/'delivery_manifest.json',dict(head=hist['head'],historical=hist,archives_verified=archives,original_delivery=cfg.PARENT_SHA,
        sha256=hs,probe_store=cfg.PROBE.as_posix(),probe_external_sha256=ext,weights={v:r['sha256'] for v,r in w.items()},
        frozen_detector={v:cfg.PINS[Path(parent['weights']['detector_'+v]['path'])] for v in cfg.VIEWS},
        fast_kernel_sha256=cfg.sha(cfg.checked(cfg.MODEL/'hits_v1.dll',cfg.read(o/'solver_final_registration.json')['dll_sha256'])),
        decision_sha256=cfg.sha(o/'decision.json'),ports_free=True,residual_simulators=0,
        regressions={k:{n:r[n] for n in ('success','tests_run','failures','errors','skipped')} for k,r in regs.items()},
        final_regressions={k:r['tests_run'] for k,r in final.items()},
        stop='OFFLINE_HARD_STOP',no_holdout=True,no_online_control=True,no_u3b=True))


def main(mode):
    if mode=='seal':return seal()
    if mode in ('postkernel_main','postkernel_learning'):
        # Isolated process, fresh write targets only; never replace first-pass evidence.
        cfg.SAFE=cfg.OUT;cfg.REG=cfg.OUT/'regressions_postkernel.json';cfg.COV=cfg.OUT/'fsm_unit_coverage_postkernel.json'
        cfg.LEARN=cfg.OUT/'learning_tests_postkernel.json';mode=mode.removeprefix('postkernel_')
    cfg.start('regression')
    if mode=='main':
        path=cfg.ROOT/'scripts/tests/run_regressions.py';sys.argv=[str(path),'--out',str(cfg.REG)];sys.path[0]=str(path.parent)
        runpy.run_path(str(path),run_name='__main__')
    elif mode=='learning':
        def ids(s):return [i for child in s for i in ids(child)] if isinstance(s,unittest.TestSuite) else [s.id()]
        suite=unittest.defaultTestLoader.discover(str(cfg.HERE),pattern='test_*.py');names=ids(suite)
        r=unittest.TextTestRunner(verbosity=1).run(suite)
        cfg.put(cfg.LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=names,
             errors=len(r.errors),failures=len(r.failures),skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        assert cfg.read(cfg.LEARN)['success']
    else:raise ValueError(mode)


if __name__=='__main__':main(sys.argv[1])
