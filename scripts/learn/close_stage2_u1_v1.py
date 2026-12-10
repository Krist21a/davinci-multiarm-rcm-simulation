"""Run the two independent CPU suites, then verify invariants and seal U1 (never U2)."""
from collections import Counter
import json
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import stage2_world_b_protocol_v1 as cfg

SAFE=cfg.ROOT/'validation/safety'
REG=SAFE/'regressions_markerless_stage2_u1.json'
LEARN=SAFE/'learning_tests_markerless_stage2_u1.json'
COV=SAFE/'fsm_unit_coverage_markerless_stage2_u1.json'


def test_ids(t):
    return [i for child in t for i in test_ids(child)] if isinstance(t,unittest.TestSuite) else [t.id()]


def main(mode):
    cfg.locks()
    if mode=='main_tests':
        assert not REG.exists() and not COV.exists()
        src=cfg.ROOT/'scripts/tests/run_regressions.py'
        sys.argv=[str(src),'--out',str(REG)];sys.path[0]=str(src.parent)
        runpy.run_path(str(src),run_name='__main__')
    elif mode=='learning_tests':
        assert not LEARN.exists()
        suite=unittest.defaultTestLoader.discover(str(cfg.ROOT/'scripts/learn'),pattern='test_*.py')
        names=test_ids(suite);r=unittest.TextTestRunner(verbosity=1).run(suite)
        cfg.put(LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,
                failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped),tests=names,
                modules=Counter(i.split('.')[0] for i in names),details=[str(t)+': '+exc for t,exc in [*r.errors,*r.failures]]))
        assert cfg.read(LEARN)['success']
    elif mode=='seal':
        from throughput_probe import port_open
        pre=cfg.read(cfg.OUT/'preflight.json');g=cfg.read(cfg.OUT/'g0_world_b.json')
        assert cfg.read(cfg.PROTO)==pre['protocol'] and cfg.sha(cfg.PROTO)==pre['protocol_sha256']
        assert cfg.read(cfg.PROTO)['status']=='DRAFT_PENDING_USER_SIGNATURE'
        for n,h in {**pre['frozen'],**pre['protocol']['parent_sha256'],**pre['study_sources']}.items():
            assert cfg.sha(cfg.ROOT/n)==h,n
        dirty=subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=cfg.ROOT).decode()
        assert dirty==pre['initial_dirty']
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=cfg.ROOT).decode().strip()
        assert head==pre['protocol']['baseline']
        assert not any(port_open(n) for n in (23050,*range(24830,24836),*range(24840,24844)))
        ps=subprocess.check_output(['tasklist','/FI','IMAGENAME eq coppeliaSim.exe','/FO','CSV','/NH'])
        assert b'"coppeliasim.exe"' not in ps.lower(),'unexpected simulator process (do not terminate someone else\'s instance)'
        t=(cfg.OUT/'smoke_audit.json')
        if not t.exists():
            assert not g['passed'] and not cfg.STORE.exists()
            cfg.put(t,dict(passed=False,status='NOT_RUN_G0_INTERLOCK',episodes=[],g0_sha256=cfg.sha(cfg.OUT/'g0_world_b.json'),
                crops=None,relax_response=None,performance=None))
        s=cfg.read(t);ex={}
        for e in s['episodes']:
            folder=Path(e['archive']);p=folder/'episode.json';assert cfg.sha(p)==e['manifest_sha256']
            rr=cfg.read(p)
            for f in rr['frames']:
                assert cfg.sha(folder/f['name'])==f['sha256']
            ex[str(folder)]=dict(episode_sha256=cfg.sha(p),frames=len(rr['frames']))
        rs=cfg.read(REG);ls=cfg.read(LEARN);assert rs['success'] and ls['success']
        paths=[cfg.ROOT/n for n in cfg.NAMES]+[cfg.PROTO,REG,LEARN,COV,cfg.ROOT/'scripts/learn/stage2_smoke_parallax_v1.py']+[p for p in cfg.OUT.rglob('*') if p.is_file()]
        hashes={p.relative_to(cfg.ROOT).as_posix():cfg.sha(p) for p in paths}
        assert all(b'\r' not in (cfg.ROOT/n).read_bytes() for n in hashes if (cfg.ROOT/n).suffix in ('.json','.lua','.py'))
        cfg.put(cfg.OUT/'delivery_manifest.json',dict(scope='S2-U1 ONLY; draft not signed; no authorization for full D2 collection.',
            status='DRAFT_PENDING_USER_SIGNATURE',head=head,initial_and_final_dirty=dirty,historical_hashes_verified=len(pre['frozen']),
            parent_pins_verified=len(pre['protocol']['parent_sha256']),sha256=hashes,external_smoke=ex,
            g0_passed=g['passed'],smoke_passed=s['passed'],main_tests=rs['tests_run'],learning_tests=ls['tests_run'],ports_free=True,simulator_processes=0))
    else:
        raise ValueError(mode)


if __name__=='__main__':
    main(sys.argv[1])
