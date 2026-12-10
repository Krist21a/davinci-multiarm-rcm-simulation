"""Versioned offline regressions and immutable evidence inventory, independent of gate outcome."""
from pathlib import Path
import json
import runpy
import subprocess
import sys
import unittest

import s2u3a_io_v1 as io


def seal():
    io.start('seal')
    d2=io.read(io.checked(io.D/'delivery_manifest.json',io.PINS[io.D/'delivery_manifest.json']))
    for p,h in io.PINS.items(): io.checked(p,h)
    decision=io.read(io.OUT/'decision.json');stamp=decision['binding']
    assert stamp==io.read(io.OUT/'val_started.json') and stamp['weights']==io.sha(io.OUT/'frozen_weights.json') and stamp['sigma']==io.sha(io.OUT/'sigma_uv_world_b.json')
    assert decision['once'] and decision['episodes']==60 and decision['paired_frames']==1057
    head=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD']).decode().strip()
    dirty=subprocess.check_output(['git','--no-optional-locks','status','--short','--untracked-files=no']).decode()
    assert head==d2['head'] and dirty==d2['initial_and_final_dirty']
    src=[*io.HERE.glob('*u3a*.py'),io.ROOT/'scripts/tests/test_stage2_u3a_v1.py']
    hs={io.key(p):io.sha(p) for p in [io.PROTO,*src,io.REG,io.COV,io.LEARN,*sorted(io.OUT.glob('*.json'))]}
    assert all(b'\r' not in (io.ROOT/n).read_bytes() for n in hs)
    reg={k:io.read(p) for k,p in (('main',io.REG),('learning',io.LEARN))}
    for rep in reg.values(): assert rep['success'] and not any(rep[k] for k in ('errors','failures','skipped'))
    w=io.read(io.OUT/'frozen_weights.json')['weights']
    assert len(w)==4 and all(io.sha(Path(r['path']))==r['sha256'] for r in w.values())
    arc=io.read(io.OUT/'historical_integrity.json')
    assert arc['changed']==[] and arc['d2_manifest_sha256']==io.PINS[io.D/'delivery_manifest.json']
    io.put(io.OUT/'delivery_manifest.json',dict(status='OFFLINE_HARD_STOP',all_gates_passed=decision['passed'],
        head=head,tracked_dirty_unchanged=dirty,sha256=hs,weights=w,protocol_sha256=io.sha(io.PROTO),
        decision_sha256=io.sha(io.OUT/'decision.json'),archive_verification=arc,
        regressions={k:{n:r[n] for n in ('success','tests_run','failures','errors','skipped')} for k,r in reg.items()},
        val_evaluations=1,no_online_control=True,no_u3b=True,no_commit_or_push=True))


def archive():
    """Only after validation: verify bytes of frozen evidence without parsing episode content."""
    from diag_stage2_world_b_bounds_v1 import history
    io.start('seal');d=io.read(io.D/'delivery_manifest.json')
    # Use a separate read-only hook for post-evaluation evidence hashing instead of granting a data split.
    # Normal split resolution remains closed: standalone archive subprocess below only hashes pinned files.
    code="""import hashlib,json,sys,os
from pathlib import Path
root=Path.cwd();src=root/'validation/task/markerless_stage2_v1/d2_v3'; pins=json.loads((src/'delivery_manifest.json').read_bytes())['sha256']
def guard(ev,args):
 if ev not in ('open','os.listdir','os.scandir'): return
 if not isinstance(args[0],(str,bytes,os.PathLike)):return
 p=Path(os.path.abspath(os.fsdecode(args[0])))
 if {'h1_holdout','h2_confirm'}&{s.casefold() for s in p.parts} or p.drive.casefold()=='f:':raise PermissionError('no external dataset')
 if ev=='open' and args[2]&(os.O_TRUNC|os.O_APPEND|os.O_CREAT|os.O_RDWR|os.O_WRONLY):raise PermissionError('read only')
sys.addaudithook(guard)
bad=[n for n,h in pins.items() if not (root/n).is_file() or hashlib.sha256((root/n).read_bytes()).hexdigest()!=h]
bound={n for n in pins if (root/n).is_relative_to(src)}|{(src/'delivery_manifest.json').relative_to(root).as_posix()}
actual={p.relative_to(root).as_posix() for p in src.rglob('*') if p.is_file()}
print(json.dumps(dict(changed=bad+sorted(actual^bound),d2_inventory=len(pins))))"""
    result=json.loads(subprocess.check_output([sys.executable,'-B','-c',code],cwd=io.ROOT))
    hist=history();assert hist==d['frozen_history_reverified'] and not result['changed']
    io.put(io.OUT/'historical_integrity.json',dict(**result,historical=hist,d2_manifest_sha256=io.sha(io.D/'delivery_manifest.json')))


def main(mode):
    if mode=='seal': return seal()
    if mode=='archive': return archive()
    io.start('regression')
    if mode=='main':
        p=io.ROOT/'scripts/tests/run_regressions.py';sys.argv=[str(p),'--out',str(io.REG)]
        sys.path[0]=str(p.parent);runpy.run_path(str(p),run_name='__main__')
    elif mode=='learning':
        assert not io.LEARN.exists()
        suite=unittest.defaultTestLoader.discover(str(io.HERE),pattern='test_*.py')
        def ids(s): return [i for child in s for i in ids(child)] if isinstance(s,unittest.TestSuite) else [s.id()]
        names=ids(suite);r=unittest.TextTestRunner(verbosity=1).run(suite)
        io.put(io.LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=names,
            failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        assert io.read(io.LEARN)['success']
    else: raise ValueError(mode)


if __name__=='__main__': main(sys.argv[1])
