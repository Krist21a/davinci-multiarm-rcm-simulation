"""Write-once split-specific allowlists; raw data and weights stay outside Git."""
import os
from pathlib import Path
import re
import subprocess
import sys

from s2a_inventory import BASE, BNET, CAD, CNET, DEV, DLL, HERE, M6, ROOT, STORE, checked, key, put, read, sha

OUT=ROOT/'validation/task/markerless_stage2_v1/s2a4_offline_v1'
HIST=OUT.parent/'s2a_offline_v1'
A2=OUT.parent/'s2a2_offline_v1'
A3=OUT.parent/'s2a3_offline_v1'
PROTO=ROOT/'config/learn/markerless_stage2_s2a4_v1.json'
SAFETY=ROOT/'validation/safety'
REG=SAFETY/'regressions_markerless_stage2_s2a4_v1.json'
COV=SAFETY/'fsm_unit_coverage_markerless_stage2_s2a4_v1.json'
CACHE=STORE/'_s2a4_outboard_v1'
V4=STORE/'_cache_s1b_v4'
HOLD=frozenset((0,1,2,3,4,5,6,7,8,10,12,13,14,15,16,18))
FIT=frozenset(range(320))-HOLD
CACHE_JSON='225c5be164dc0bcccb14d85ff6ae78d791bad1041f3d09ae6235a17ab021e44d'
CAPTURE='fb949d7784f6ad429f22e2ebab910c73a39d974cb3650227fe9dda8d07a3cbee'
TRAIN_FILES=('s2a4_io.py','s2a4_outboard_net.py','s2a4_outboard_reader.py','train_s2a4_outboard.py')


class Lock:
    def __init__(self,stage):
        self.stage=stage;self.allow=set();self.writes=set()

    def __call__(self,event,args):
        if event not in ('open','os.mkdir','os.listdir','os.scandir','os.remove','os.rename','os.link','os.symlink','os.rmdir','os.truncate','os.chmod'):
            return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):
                continue
            p=Path(os.path.abspath(os.fsdecode(obj)));parts=tuple(s.lower() for s in p.parts)
            if any(s in ('d_cal','d_val') or 'h1_holdout' in s or s.startswith(('s1b_calibration','stage1_eval_dval','s1c_eval_dcal')) for s in parts):
                raise PermissionError('sealed split')
            fit=self.stage in ('cache','train')
            if fit and (any(int(m[1]) not in FIT for s in parts if (m:=re.match(r'ep(\d{5})(?:[._]|$)',s)))
                        or p.is_relative_to(M6) or any(p.is_relative_to(q) for q in (HIST,A2,A3))
                        or 'preflight' in p.name.lower()):
                raise PermissionError('blocked in fit phase')
            flags=args[2] if event=='open' else 0
            write=event not in ('open','os.listdir','os.scandir') or flags&(os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_TRUNC)
            if write and (p.is_relative_to(ROOT) or p.is_relative_to(STORE)):
                ok=(p in self.writes and (event=='os.mkdir' or event=='open' and (self.stage=='regression' or flags&os.O_EXCL)))
                ok|=p.parent==OUT and event=='open' and bool(flags&os.O_EXCL) and p.suffix=='.json'
                if not ok:
                    raise PermissionError('write outside exclusive stage targets: '+str(p))
            elif 'd_train' in parts or p.is_relative_to(STORE) or p.is_relative_to(M6):
                if event!='open' or p not in self.allow:
                    raise PermissionError('unbound raw read: '+str(p))


def old_delivery():
    proto=read(PROTO)
    for folder,digest in zip((HIST,A2,A3),proto['parents'],strict=True):
        d=read(checked(folder/'delivery_sha256.json',digest))
        for n,h in (d.get('sha256') or d['output_sha256']|d['source_and_regression_sha256']).items():
            checked(ROOT/n,h)


def roots(stage):
    g=Lock(stage);sys.addaudithook(g)
    if stage=='register':
        return g,None
    r=read(OUT/'registration.json');checked(PROTO,r['protocol_sha256'])
    for n,h in r['train_source_sha256'].items():
        checked(HERE/n,h)
    for p in (DLL,CAD):
        g.allow.add(p)
    return g,r


def manifest(g,reg,i):
    p=DEV/f'D_train/ep{i:05d}.json';g.allow.add(p)
    ep=read(checked(p,reg['manifests'][str(i)]))
    assert ep['episode']['index']==i and ep['episode']['split']=='D_train' and Path(ep['out'])==STORE/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'
    return ep


def packet(g,ep,row):
    import numpy as np
    p=Path(ep['out'])/row['name']
    assert p.parent==Path(ep['out']) and p.suffix=='.npz'
    g.allow.add(p)
    return np.load(checked(p,row['sha256']),allow_pickle=False)


def register():
    g,_=roots('register')
    if any(p.exists() for p in (OUT,CACHE,REG,COV)):
        raise FileExistsError('version already exists')
    old_delivery()
    proto=read(PROTO)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()==proto['baseline'] and set(proto['hold'])==HOLD
    c=read(checked(DEV/'capture.json',CAPTURE))['outcomes']
    manifests={str(i):c[f'D_train/ep{i:05d}.json']['manifest_sha256'] for i in range(320)}
    receipt=read(checked(BNET/'cache.json',CACHE_JSON))['receipts']
    old=read(HIST/'registration.json')['input_sha256']
    frozen={n:h for n,h in old.items() if n.endswith(('.pt','.py','sigma_uv.json','alignment_registration.json','cache_registration.json')) or n in (key(CAD),key(DLL))}
    for n,h in frozen.items():
        p=ROOT/n;g.allow.add(p);checked(p,h)
    g.writes.update((OUT,CACHE));OUT.mkdir();CACHE.mkdir()
    put(OUT/'registration.json',dict(protocol=proto,protocol_sha256=sha(PROTO),manifests=manifests,archive_capture_sha256=CAPTURE,
        cache_receipts_sha256=CACHE_JSON,fit_ids=sorted(FIT),hold_ids=sorted(HOLD),frozen_sha256=frozen,
        cache={v:{str(e['index']):e for e in receipt if e['view']==v and e['index'] in FIT} for v in ('main','hd')},
        train_source_sha256={f:sha(HERE/f) for f in TRAIN_FILES},weight_root=CACHE.as_posix()))


if __name__=='__main__':
    register()
