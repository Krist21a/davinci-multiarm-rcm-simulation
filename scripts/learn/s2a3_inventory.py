"""Exact sensor allowlist. No sidecar or raw-split directory discovery."""
from pathlib import Path
import subprocess
import sys
from types import FunctionType

import s2a2_io as prior
from s2a_inventory import BASE, CAD, CNET, DEV, DLL, HERE, M6, ROOT, STORE, checked, key, put, read, sha

OLD=prior.OUT
OUT=OLD.parent/'s2a3_offline_v1'
PROTO=ROOT/'config/learn/markerless_stage2_s2a3_v1.json'
REG=prior.SAFETY/'regressions_markerless_stage2_s2a3_v1.json'
COV=prior.SAFETY/'fsm_unit_coverage_markerless_stage2_s2a3_v1.json'
PARENT='4aeb18ff88261b5b33f5cc8e787b991fb52d93b75517a7b727b1dfc2c38cde86'


class Boundary(prior.Lock):
    __call__=FunctionType(prior.Lock.__call__.__code__,dict(vars(prior),OUT=OUT,REG=REG,COV=COV))


def parents():
    prior.parent()
    seal=read(checked(OLD/'delivery_sha256.json',PARENT))
    for n,h in seal['sha256'].items():
        checked(ROOT/n,h)


def start(stage):
    lock=Boundary(stage);sys.addaudithook(lock)
    if stage=='register':
        parents()
        return lock
    reg=read(OUT/'registration.json')
    checked(PROTO,reg['protocol_sha256'])
    for n,h in reg['source_sha256'].items():
        checked(ROOT/n,h)
    for n,h in reg['input_sha256'].items():
        p=ROOT/n
        if stage not in ('regression','learn') or p in (CAD,DLL):
            lock.reads.add(p)
        if p in lock.reads and p.suffix not in ('.npz',):
            checked(p,h)
    return reg


def register():
    lock=start('register')
    if any(p.exists() for p in (OUT,REG,COV)):
        raise FileExistsError('version already reserved')
    proto=read(PROTO)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()!=proto['baseline']:
        raise ValueError('wrong baseline')
    p2=read(OLD/'registration.json')
    pins={}
    def add(p,h):
        if 'scoring' in p.parts:
            raise PermissionError('no truth sidecars for any purpose')
        pins[key(p)]=h;lock.reads.add(p)
    supplements=[]
    for m in p2['cohort']:
        p=ROOT/m['manifest'];add(p,p2['input_sha256'][key(p)])
        ep=read(checked(p,pins[key(p)]))
        i=m['id'];folder=STORE/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'
        assert folder==Path(ep['out']) and ep['episode']['split']=='D_train' and ep['episode']['index']==i
        load=False
        for f in ep['frames']:
            name=f['name']
            assert '/' not in name and '\\' not in name and name.endswith('.npz')
            load|=name==m['reference']
            if load or not f['has_sheet']:
                add(folder/name,f['sha256'])
            if load and name!=m['reference'] and f['has_sheet']:
                supplements.append(dict(ep=i,frame=name,band=m['band']))
    for p in (CAD,DLL,CNET/'cache_registration.json',CNET/'sigma_uv.json',BASE/'s1c_detector_v3_1/alignment_registration.json',
              *[p for v in ('main','hd') for p in (CNET/f'detector_v4_{v}.pt',BASE/'s1b_dev_v4'/f's1b_tracker_v4_{v}.pt')]):
        add(p,p2['input_sha256'][key(p)])
    for c in ('nominal','relax_large'):
        p=M6/c/'run.json';add(p,p2['input_sha256'][key(p)]);r=read(checked(p,pins[key(p)]))
        ticks={1,*[x['tick'] for x in r['load']]}
        for f in r['captures'].values():
            if f['tick'] in ticks:
                p=M6/c/f['file'];assert p.parent==M6/c and p.name.endswith('_work.npz')
                add(p,f['sha256'])
    for n,h in pins.items():
        checked(ROOT/n,h)
    sources={key(p):sha(p) for p in HERE.glob('*s2a3*.py')}
    assert key(HERE/'test_s2a3_outer_3d.py') in sources
    ids={(x['ep'],x['frame']) for x in p2['screen_pairs']}
    OUT.mkdir(exist_ok=False)
    put(OUT/'registration.json',dict(protocol=proto,protocol_sha256=sha(PROTO),source_sha256=sources,input_sha256=pins,
        cohort=p2['cohort'],nominal=p2['screen_pairs'],no_sheet=p2['no_sheet'],
        supplemental=[x for x in supplements if (x['ep'],x['frame']) not in ids]))


def train_packet(reg,i,name,v):
    import numpy as np
    p=STORE/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'/name
    with np.load(checked(p,reg['input_sha256'][key(p)]),allow_pickle=False) as a:
        prefix={'main':'','hd':'hd_'}[v]
        return {k:a[prefix+k] for k in ('rgb','depth','intrinsics')}


if __name__=='__main__':
    register()
