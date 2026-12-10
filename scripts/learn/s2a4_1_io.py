"""Write-once S2-A4.1 registration and restricted offline entry points."""
import os
from pathlib import Path
import subprocess
import sys

import s2a4_io as old
from s2a_inventory import CAD, DEV, DLL, HERE, M6, ROOT, STORE, checked, key, put, read, sha

OUT=old.OUT.parent/'s2a4_1_offline_v1'
PROTO=ROOT/'config/learn/markerless_stage2_s2a4_1_v1.json'
REG=old.SAFETY/'regressions_markerless_stage2_s2a4_1_v1.json'
COV=old.SAFETY/'fsm_unit_coverage_markerless_stage2_s2a4_1_v1.json'
SOURCES=('s2a4_outboard_reader_v1_1.py','test_s2a4_outboard_v1_1.py','s2a4_1_io.py','s2a4_1_study.py','s2a4_1_latency.py','run_s2a4_1_closeout.py')


class Guard:
    def __init__(self,mode):
        self.mode=mode
        self.allow=set()
        self.outputs=set()
        self.raw=old.Lock('v1_1')
        sys.addaudithook(self.check)

    def check(self,event,args):
        if event not in ('open','os.mkdir','os.listdir','os.scandir','os.remove','os.rename','os.link','os.symlink','os.rmdir','os.truncate','os.chmod'):
            return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):
                continue
            p=Path(os.path.abspath(os.fsdecode(obj)))
            flags=args[2] if event=='open' else 0
            write=event not in ('open','os.listdir','os.scandir') or flags&(os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_TRUNC)
            if write and (p.is_relative_to(ROOT) or p.is_relative_to(STORE)):
                if event=='os.mkdir' and ((self.mode=='register' and p==OUT) or (self.mode=='regression' and p==old.SAFETY)):
                    continue
                if event=='open' and ((p.parent==OUT and p.suffix=='.json' and flags&os.O_EXCL) or
                        (self.mode=='regression' and p in (REG,COV) and p not in self.outputs and not p.exists())):
                    self.outputs.add(p)
                    continue
                raise PermissionError('outside fresh versioned output: '+str(p))
            self.raw(event,args)


def sources():
    return {key(HERE/n):sha(HERE/n) for n in SOURCES}


def history(proto):
    parent=read(checked(old.OUT/'delivery_sha256.json',proto['parent_delivery']))
    diagnostic=read(checked(old.OUT/'diag_ref_attrition.json',proto['parent_diagnostic']))
    for n,h in parent['sha256'].items():
        checked(ROOT/n,h)
    files={p.name:sha(p) for p in old.OUT.iterdir() if p.is_file()}
    assert files==diagnostic['original_files_before']|{'diag_ref_attrition.json':proto['parent_diagnostic']}
    return files


def reader_delta():
    a=(HERE/'s2a4_outboard_reader.py').read_bytes()
    for before,after in ((b'if not sheet[y,x] or not np.isfinite(z[y,x]) or z[y,x]<=0:',b'if not sheet[y,x]:'),
                         (b'if val is not None and abs(val-z[y,x])<=.003:',b'if val is not None:')):
        assert a.count(before)==1
        a=a.replace(before,after)
    assert a==(HERE/'s2a4_outboard_reader_v1_1.py').read_bytes()


def start(mode):
    if not sys.flags.dont_write_bytecode or not __debug__:
        raise RuntimeError('run with -B and enabled assertions')
    g=Guard(mode)
    if mode=='register':
        return g
    reg=read(OUT/'registration.json')
    checked(PROTO,reg['protocol_sha256']);assert reg['source_sha256']==sources()
    reader_delta()
    if mode not in ('regression','learn'):
        g.raw.allow.update(ROOT/n for n in reg['input_sha256'])
        for v,e in reg['weights'].items():
            checked(Path(e['file']),e['sha256'])
    return g,reg


def register():
    g=start('register');proto=read(PROTO)
    assert not any(p.exists() for p in (OUT,REG,COV))
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()
    assert head==proto['head']
    files=history(proto);reader_delta()
    reg=read(old.OUT/'registration.json');ev=read(old.OUT/'evaluation_registration.json');fit=read(old.OUT/'fit.json')
    weights=fit['weights']
    raw={**reg['frozen_sha256'],**{n:h for n,h in ev['inputs'].items() if (ROOT/n).is_relative_to(M6)}}
    for v,e in weights.items():
        assert e['sha256']==proto['frozen_weights'][v]
        raw[e['file']]=e['sha256']
    held=read(old.OUT/'hold_optical.json')
    assert set(r['ep'] for r in held)==old.HOLD
    names={}
    for f in held:
        if f['closed'] or f['is_ref']:
            names.setdefault(f['ep'],set()).add(f['frame'])
    for f in ev['no_sheet']:
        names.setdefault(f['ep'],set()).add(f['frame'])
    for i,nn in names.items():
        p=DEV/f'D_train/ep{i:05d}.json';g.raw.allow.add(p)
        ep=old.manifest(g,reg,i);raw[key(p)]=reg['manifests'][str(i)]
        fs={f['name']:f for f in ep['frames']}
        if i not in old.HOLD:
            assert nn=={ep['frames'][0]['name']} and not ep['frames'][0]['has_sheet']
        for n in nn:
            raw[key(Path(ep['out'])/n)]=fs[n]['sha256']
    for n,h in raw.items():
        p=ROOT/n;g.raw.allow.add(p);checked(p,h)
    old.old_delivery()
    parent=read(old.HIST/'delivery_sha256.json')
    inputs=(parent.get('sha256') or parent['output_sha256']|parent['source_and_regression_sha256'])
    for name in ('relax_and_views.json','train_frames.json'):
        p=old.HIST/name;raw[key(p)]=inputs[key(p)]
    OUT.mkdir()
    put(OUT/'registration.json',dict(protocol=proto,protocol_sha256=sha(PROTO),source_sha256=sources(),historical_files=files,
        weights=weights,hold=sorted(old.HOLD),input_sha256=raw,parent_outputs=len(files),diagnostic_sha256=proto['parent_diagnostic']))


def models(reg):
    import torch
    from s2a4_outboard_net import OutboardTrackerV1
    torch.set_num_threads(2);net={}
    for v,e in reg['weights'].items():
        w=torch.load(checked(Path(e['file']),e['sha256']),map_location='cpu',weights_only=True)
        assert w['epoch']==16 and w['view']==v and w['registration_sha256']==sha(old.OUT/'registration.json')
        net[v]=OutboardTrackerV1(v).eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        net[v].load_state_dict(w['model'])
    return net


if __name__=='__main__':
    register()
