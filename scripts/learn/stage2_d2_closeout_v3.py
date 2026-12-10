"""Versioned regression and write-once delivery; a negative gate is a deliverable."""
import runpy
import subprocess
import sys
import unittest

import stage2_d2_protocol_v3 as cfg

SAFE=cfg.ROOT/'validation/safety'
REG=SAFE/'regressions_markerless_stage2_u2_v3.json'
COV=SAFE/'fsm_unit_coverage_markerless_stage2_u2_v3.json'
LEARN=SAFE/'learning_tests_markerless_stage2_u2_v3.json'


def ids(t):
    return [i for child in t for i in ids(child)] if isinstance(t,unittest.TestSuite) else [t.id()]


def main(mode):
    cfg.lock()
    if mode=='regression':
        assert not REG.exists() and not COV.exists()
        path=cfg.ROOT/'scripts/tests/run_regressions.py';sys.argv=[str(path),'--out',str(REG)]
        sys.path[0]=str(path.parent);runpy.run_path(str(path),run_name='__main__')
    elif mode=='learning':
        assert not LEARN.exists()
        suite=unittest.defaultTestLoader.discover(str(cfg.ROOT/'scripts/learn'),pattern='test_*.py');names=ids(suite)
        r=unittest.TextTestRunner(verbosity=1).run(suite)
        cfg.put(LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=names,errors=len(r.errors),failures=len(r.failures),
            skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        assert cfg.read(LEARN)['success']
    elif mode=='seal':
        from diag_stage2_world_b_bounds_v1 import history
        from throughput_probe import port_open
        PIN=cfg.registered_pin();binding=cfg.read(cfg.OUT/'binding.json');cfg.verify_parents()
        assert binding['source_sha256']==cfg.sources() and binding['protocol_sha256']==PIN
        verified=history()
        assert verified==cfg.read(cfg.DIAG/'bounds_diag.json')['history_after']
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=cfg.ROOT).decode().strip()==cfg.read(cfg.PROTO)['baseline']
        assert binding['initial_dirty']==subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=cfg.ROOT).decode()
        assert not any(port_open(n) for port in cfg.PORTS for n in (port,port+20))
        assert b'"coppeliasim.exe"' not in subprocess.check_output(['tasklist','/FI','IMAGENAME eq coppeliaSim.exe','/FO','CSV','/NH']).lower()
        pre=cfg.read(cfg.OUT/'preflight_audit.json');receipt=cfg.read(cfg.OUT/'preflight_receipt.json')
        assert receipt==dict(sha256=cfg.sha(cfg.OUT/'preflight_audit.json'),passed=pre['passed'])
        if pre['passed']:
            cfg.positive_receipt(PIN)
            full=cfg.read(cfg.OUT/'audit_d2_v3.json');status='COLLECTED_AND_AUDITED' if full['passed'] else 'COLLECTION_OR_AUDIT_FAILURE'
        else:
            assert not cfg.STORE.exists() and not any((cfg.OUT/n).exists() for n in ('D2_train','D2_cal','D2_val','progress.json','audit_d2_v3.json'))
            status='NOT_DISPATCHED_PREFLIGHT_FAILED'
        files=[p for p in cfg.OUT.rglob('*') if p.is_file()]+[REG,COV,LEARN]
        hashes=cfg.sources()|{p.relative_to(cfg.ROOT).as_posix():cfg.sha(p) for p in [cfg.PROTO,*files]}
        assert all(b'\r' not in (cfg.ROOT/n).read_bytes() for n in hashes)
        assert all(cfg.read(p)['success'] for p in (REG,LEARN))
        manifest=dict(status='OFFLINE_HARD_STOP',development_batch=status,protocol_sha256=PIN,sha256=hashes,
            preflight_audit_sha256=receipt['sha256'],full_audit_sha256=cfg.sha(cfg.OUT/'audit_d2_v3.json') if pre['passed'] else None,
            gates=pre['gates'],frozen_history_reverified=verified,signed_parent_sha256=cfg.SIGNED_PINS,
            head=cfg.read(cfg.PROTO)['baseline'],initial_and_final_dirty=binding['initial_dirty'],zero_residual_processes=True,ports_free=True,
            regressions={name:{k:cfg.read(file)[k] for k in ('success','tests_run','errors','failures','skipped')} for name,file in [('main',REG),('learning',LEARN)]})
        cfg.put(cfg.OUT/'delivery_manifest.json',manifest)
    else: raise ValueError(mode)


if __name__=='__main__':
    main(sys.argv[1])
