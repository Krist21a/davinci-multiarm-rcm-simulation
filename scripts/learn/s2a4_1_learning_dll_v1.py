"""Test-environment erratum: allow one pinned native raster library, never a dataset."""
from collections import Counter
import sys
from types import FunctionType, SimpleNamespace
import unittest

import s2a4_1_io as io
from run_s2a4_1_closeout import seal

DLL_HASH='49d56f20c3f45b129bc2551dba714b21ec4f967aac60903e199e25f2dd4c67e0'
FIRST='dcdb84d2ae01339b6274b442d5957a66346e050896704c43cd99a901b807052b'
OLD=io.OUT/'learning_tests.json'
NEW=io.OUT/'learning_tests_dll_v1.json'
BIND=io.OUT/'learning_dll_binding.json'
SOURCE=io.HERE/'s2a4_1_learning_dll_v1.py'


def bind(reg):
    r=io.read(io.checked(OLD,FIRST))
    assert r['tests_run']==116 and r['errors']==3 and r['failures']==r['skipped']==0 and not r['success']
    assert len(r['details'])==3 and all('PermissionError: unbound raw read:' in d and 'raster_v3_1.dll' in d for d in r['details'])
    assert reg['input_sha256'][io.key(io.DLL)]==DLL_HASH
    io.put(BIND,dict(original_learning_sha256=FIRST,parent_registration=io.sha(io.OUT/'registration.json'),
        source_sha256=io.sha(SOURCE),only_additional_read={io.key(io.DLL):DLL_HASH},corrected_output=NEW.name,
        scope='Re-run the identical full CPU suite. Keep original errors. Exact native code dependency only; neither split nor study permissions change. No change to optics, weights, evaluation, timing, criteria or main regression.'))


def rerun(g,reg):
    assert not g.raw.allow and not NEW.exists()
    g.raw.allow.add(io.DLL)
    io.checked(io.DLL,DLL_HASH)
    s=unittest.defaultTestLoader.discover(str(io.HERE),pattern='test_*.py')
    def ids(t):
        return [name for child in t for name in ids(child)] if isinstance(t,unittest.TestSuite) else [t.id()]
    names=ids(s);assert names==io.read(OLD)['tests']
    r=unittest.TextTestRunner(verbosity=1).run(s)
    ok=r.wasSuccessful() and r.testsRun==len(names) and not r.skipped
    io.put(NEW,dict(success=ok,tests_run=r.testsRun,tests=names,counts=Counter(n.split('.')[0] for n in names),
        skipped=len(r.skipped),errors=len(r.errors),failures=len(r.failures),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]],
        binding_sha256=io.sha(BIND),original_failed_report=OLD.name,original_sha256=FIRST))
    assert ok


def close(reg):
    # Keep the registered seal checks; route only the learning test read to its
    # superseding report, and bind the retained failure and erratum explicitly.
    initial=io.read(io.checked(OLD,FIRST));fixed=io.read(NEW)
    assert fixed['binding_sha256']==io.sha(BIND) and fixed['tests']==initial['tests'] and fixed['success']
    amendment=dict(binding_sha256=io.sha(BIND),initial_sha256=FIRST,initial_errors=3,final_report=NEW.name,final_sha256=io.sha(NEW))
    def put(p,d):
        if p.name in ('summary.json','delivery_sha256.json'):
            d=dict(d,learning_test_environment_erratum=amendment)
        io.put(p,d)
    adapter=SimpleNamespace(**{k:getattr(io,k) for k in ('OUT','ROOT','REG','COV','PROTO','history','checked','key','sha')},
        read=lambda p: io.read(NEW if p==OLD else p),sources=lambda: io.sources()|{io.key(SOURCE):io.sha(SOURCE)},put=put)
    FunctionType(seal.__code__,dict(seal.__globals__,io=adapter))(reg)


if __name__=='__main__':
    mode=sys.argv[1];g,reg=io.start('seal' if mode=='seal' else 'learn')
    if mode=='bind':
        bind(reg)
    else:
        b=io.read(BIND)
        assert b['source_sha256']==io.sha(SOURCE) and b['original_learning_sha256']==io.sha(OLD)==FIRST
        assert b['only_additional_read']=={io.key(io.DLL):DLL_HASH} and b['parent_registration']==io.sha(io.OUT/'registration.json')
        if mode=='learn':
            rerun(g,reg)
        elif mode=='seal':
            close(reg)
        else:
            raise ValueError(mode)
