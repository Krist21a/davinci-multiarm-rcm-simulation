"""Split lock, exact source inventory and exclusive outputs for S2-A2."""
import os
from pathlib import Path
import subprocess
import sys

import s2a_inventory as old
from s2a_inventory import checked, key, put, read, sha

OUT=old.OUT.parent/'s2a2_offline_v1'
PROTO=old.ROOT/'config/learn/markerless_stage2_s2a2_v1.json'
SAFETY=old.ROOT/'validation/safety'
REG=SAFETY/'regressions_markerless_stage2_s2a2_v1.json'
COV=SAFETY/'fsm_unit_coverage_markerless_stage2_s2a2_v1.json'
PARENT_HASH='1b2aca7fc527edcb94834ccce489e7b1582e5d91086b5d7b3a4bdfe48400a5aa'


class Lock:
    def __init__(self,stage):
        self.reads=set()
        self.stage=stage

    def __call__(self,event,args):
        if event not in ('open','os.scandir','os.listdir','os.mkdir','os.rmdir','os.remove','os.rename',
                         'os.symlink','os.link','os.chmod','os.truncate'):
            return
        for obj in args[:2 if event in ('os.rename','os.symlink','os.link') else 1]:
            if not isinstance(obj,(os.PathLike,str,bytes)):
                continue
            p=Path(os.path.abspath(os.fsdecode(obj)));parts=[s.lower() for s in p.parts]
            if any('h1_holdout' in s or s in ('d_cal','d_val') or s.startswith(('stage1_eval_dval','s1c_eval_dcal','s1b_calibration')) for s in parts):
                raise PermissionError('forbidden split')
            flags=args[2] if event=='open' else 0
            write=event not in ('open','os.listdir','os.scandir') or flags&(os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_TRUNC)
            raw=('d_train' in parts or p.is_relative_to(old.STORE) or p.is_relative_to(old.M6) or p.is_relative_to(old.ARCH))
            if raw and (event!='open' or write or p not in self.reads):
                raise PermissionError('unlisted raw input: '+str(p))
            if write and p.is_relative_to(old.ROOT):
                if self.stage=='regression' and (p in (REG,COV) and event=='open' or p==SAFETY and event=='os.mkdir'):
                    continue
                if not (p==OUT and event=='os.mkdir' and self.stage=='register' or
                        p.parent==OUT and event=='open' and flags&os.O_EXCL and p.suffix=='.json'):
                    raise PermissionError('immutable or not write-once: '+str(p))


def parent():
    d=read(checked(old.OUT/'delivery_sha256.json',PARENT_HASH))
    for rel,h in (d['output_sha256']|d['source_and_regression_sha256']).items():
        checked(old.ROOT/rel,h)
    return d


def start(stage):
    lock=Lock(stage);sys.addaudithook(lock)
    parent()
    if stage=='register':
        return lock
    reg=read(OUT/'registration.json')
    for n,h in reg['source_sha256'].items():
        checked(old.ROOT/n,h)
    checked(PROTO,reg['protocol_sha256'])
    for n,h in reg['input_sha256'].items():
        p=old.ROOT/n
        if stage not in ('unit','regression') or p in (old.CAD,old.DLL):
            lock.reads.add(p)
    return reg


def register():
    lock=start('register')
    if OUT.exists() or REG.exists() or COV.exists():
        raise FileExistsError('version already exists')
    proto=read(PROTO)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=old.ROOT).decode().strip()==proto['baseline']
    hist=read(old.OUT/'registration.json')
    allowable=hist['input_sha256']
    pins={}
    def add(p,h=None):
        n=key(p)
        pins[n]=allowable[n] if h is None else h
        lock.reads.add(p)
    for p in (old.CAD,old.DLL,old.CNET/'cache_registration.json',old.CNET/'sigma_uv.json',
              old.BASE/'s1c_detector_v3_1/alignment_registration.json',old.CNET/'preflight_271_v4_2.json',
              old.BNET/'preflight_16ep_v4_1.json'):
        add(p)
    for v in ('main','hd'):
        add(old.CNET/f'detector_v4_{v}.pt');add(old.BNET/f's1b_tracker_v4_{v}.pt')
    ledger=read(old.OUT/'train_frames.json')['records']
    paired=[dict(ep=f['ep'],frame=f['frame'],band=f['band']) for f in ledger if f['scenario']=='nominal' and not f['is_reference'] and f['closed']]
    assert len(paired)==len({(f['ep'],f['frame']) for f in paired})==83
    wanted={(f['ep'],f['frame']) for f in paired}
    for v in ('main','hd'):
        for s in ('rgbd','rgb_fk'):
            for g in ('observable','abstain'):
                rows=read(old.OUT/f'{v}_{s}_{g}_serial.json')['rows']
                wanted.update((r['id'][0],f"frame_{r['id'][2]:04d}.npz") for r in rows)
    negatives=[]
    for m in hist['cohort']:
        i=m['id'];pp=old.ROOT/m['manifest'];add(pp);ep=read(checked(pp,pins[key(pp)]))
        folder=old.STORE/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'
        assert Path(ep['out'])==folder and ep['episode']['split']=='D_train' and ep['episode']['index']==i
        for f in ep['frames']:
            name=f['name'];assert Path(name).name==name
            if not f['has_sheet']:
                negatives.append(dict(ep=i,frame=name))
            if (i,name) in wanted or name==m['reference'] or not f['has_sheet']:
                add(folder/name,f['sha256'])
    for c in ('nominal','relax_large'):
        folder=old.M6/c;p=folder/'run.json';add(p);r=read(checked(p,pins[key(p)]))
        ids={1,*[a['tick'] for a in r['load']]}
        for n,m in r['captures'].items():
            for entry in ([m,r['scoring_sidecars'][n]] if n.endswith('_work') and m['tick'] in ids else
                          [r['review_sidecars'][n]] if n.endswith('_review') else []):
                add(folder/entry['file'])
    for n,h in pins.items():
        checked(old.ROOT/n,h)
    files=sorted(old.HERE.glob('*s2a2*.py'))
    assert len(hist['cohort'])==31 and negatives and any(p.name=='test_s2a2_outer.py' for p in files)
    OUT.mkdir(exist_ok=False)
    put(OUT/'registration.json',dict(protocol=proto,protocol_sha256=sha(PROTO),input_sha256=pins,
        source_sha256={key(p):sha(p) for p in files},cohort=hist['cohort'],screen_pairs=paired,no_sheet=negatives))


def capture(reg,ep,name):
    import numpy as np
    p=old.STORE/'D_train'/f'ep{ep:05d}'/'markerless_v2_continued'/name
    return np.load(checked(p,reg['input_sha256'][key(p)]),allow_pickle=False)


if __name__=='__main__':
    register()
