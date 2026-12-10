"""Immutable offline replay inventory. No directory discovery on raw stores."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'validation/task/markerless_stage1_v1'
DEV = BASE/'development_v2_continued'
STORE = Path('F:/davinci_m5_learn/markerless_stage1_v1')
CAD = STORE/'s1_stage1_cad_v1.npz'
DLL = STORE/'_s1c_detector_v3_1/raster_v3_1.dll'
M6 = ROOT/'validation/task/m6_hinge_support_v3'
ARCH = ROOT/'validation/perception/frames/m5b_v1_9_1_marked_truth'
P = ROOT/'config/learn/markerless_stage2_s2a_v1.json'
OUT = ROOT/'validation/task/markerless_stage2_v1/s2a_offline_v1'
CNET = BASE/'s1c_detector_v4_1'
BNET = BASE/'s1b_dev_v4'
G6 = {ROOT/'validation/task/m5b_v19_frozen_label_ambiguity.json':'5859098ee96b22c00fa3d3600c4467d5981e4df3ec6f1cdcdacb16ac40f3c798',
      ROOT/'validation/task/m5b_v1_9_1_marked_truth.json':'5c61f19cab5160d4c2fa02c17ac7dcdf32c14a8eaa2ed01ba642c13b80ba13f8',
      ARCH/'capture.json':'f982942fb68bd0cafa5585ba2eaf7dcbf783871351e411af429ae1c5673c8eaa',
      ARCH/'meta.json':'f5087158bfb5ad02ae4bbb348ee7fc8a52015122c20ed6c4d0fa04da87c432ec',
      ARCH/'tick_007.npz':'5d799987968b7317566d46b0abfc52fc72bcb5c21b5df5e1851ba6afa91f831b',
      ARCH/'tick_016.npz':'7f4b5c27f92dfac906e1dff7b0362865b6b73a6c54a7d9d056a2edd59bd96e15'}


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def key(p):
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def checked(p,h):
    if sha(p)!=h:
        raise ValueError(f'hash mismatch: {p}')
    return p


def put(p,d):
    with p.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(d,f,indent=1,ensure_ascii=True,allow_nan=False)
        f.write('\n')


class Boundary:
    def __init__(self):
        self.allow=set()

    def __call__(self,event,args):
        if event not in ('open','os.scandir','os.listdir','os.mkdir','os.rename','os.remove','os.rmdir',
                         'os.truncate','os.symlink','os.link','os.chmod'):
            return
        for value in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(value,(str,bytes,os.PathLike)):
                continue
            p=Path(os.path.abspath(os.fsdecode(value)))
            parts={s.lower() for s in p.parts}
            if parts&{'d_cal','d_val'} or any('h1_holdout' in s or s.startswith(('stage1_eval_dval','s1c_eval_dcal','s1b_calibration')) for s in parts):
                raise PermissionError('split locked')
            flags=args[2] if event=='open' else 0
            writes=event not in ('open','os.scandir','os.listdir') or flags&(os.O_APPEND|os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC)
            if ('d_train' in parts or p.is_relative_to(STORE) or p.is_relative_to(M6) or p.is_relative_to(ARCH)):
                if event!='open' or writes or p not in self.allow:
                    raise PermissionError('outside authenticated raw inventory: '+str(p))
            if writes and p.is_relative_to(ROOT):
                if not (event=='os.mkdir' and p in (OUT.parent,OUT) or
                        event=='open' and flags&os.O_EXCL and p.parent==OUT and p.suffix=='.json'):
                    raise PermissionError('cannot change frozen workspace: '+str(p))


def register(lock):
    if OUT.exists():
        raise FileExistsError(OUT)
    proto=read(P)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()
    if head!=proto['baseline_commit']:
        raise ValueError('wrong baseline')
    c=BASE/'stage1_closeout_v1.json'
    seal=read(checked(c,proto['closeout_sha256']))
    ip=proto['inputs']
    pins={P:sha(P),c:proto['closeout_sha256'],ROOT/'docs/MARKERLESS_STAGE2_DESIGN_DRAFT_zh.md':proto['draft_sha256'],
          CNET/'cache_registration.json':'ef16b2164317900a9bda82187fd8d43bc982cdaa9b110ba58e5388e1c150882f',
          BASE/'s1c_detector_v3_1/alignment_registration.json':'ef373bfd0b47d5267a52092e54573c04a22a356db7c77c1c0ab85767ec65bf4f',
          CAD:'6b6a86a3f55d1d2761ed19c25b5b7f90d7887bb441c6a7788a2aa5dd21c8f031',
          DLL:'49d56f20c3f45b129bc2551dba714b21ec4f967aac60903e199e25f2dd4c67e0',
          CNET/'preflight_271_v4_2.json':ip['frozen_S1C_Dtrain_score_sha256'],
          BNET/'preflight_16ep_v4_1.json':ip['frozen_S1B_Dtrain_score_sha256'],
          DEV/'capture.json':ip['D_train_capture_sha256'],M6/'registration.json':ip['M6']['registration_sha256'],**G6}
    for n,h in seal['sha256'].items():
        if n.endswith(('.pt','sigma_uv.json','.py')) or n.startswith('config/learn/'):
            pins[ROOT/n]=h
    for name in ('nominal','relax_large'):
        pins[M6/name/'run.json']=ip['M6'][name+'_run_sha256']
    lock.allow.update(pins)
    for p,h in pins.items():
        checked(p,h)
    capture=read(DEV/'capture.json')['outcomes']
    episodes={};groups={}
    for i in range(320):
        tag=f'D_train/ep{i:05d}.json'
        p=DEV/tag;lock.allow.add(p)
        h=capture[tag]['manifest_sha256'];ep=read(checked(p,h));meta=ep['episode']
        assert meta['split']=='D_train' and meta['index']==i
        groups.setdefault((meta['scenario'],meta['guide_band_m']),[]).append(i)
        episodes[i]=(p,h,ep)
    ids=set(ip['heldout_ids'])
    for (scenario,_),members in groups.items():
        ids.update(members[:{'nominal':4,'relax':2}.get(scenario,0)])
    cohort=[]
    for i in sorted(ids):
        p,h,ep=episodes[i]; pins[p]=h
        folder=STORE/'D_train'/f'ep{i:05d}'/'markerless_v2_continued'
        assert Path(ep['out'])==folder
        refs=[v['name'] for v in ep['frames']]
        start=refs.index(ep['reference_frame'])
        for f in ep['frames'][start:]:
            assert Path(f['name']).name==f['name'] and f['name'].endswith('.npz')
            pins[folder/f['name']]=f['sha256']
        cohort.append(dict(id=i,manifest=key(p),reference=ep['reference_frame'],scenario=ep['episode']['scenario'],
                           band=ep['episode']['guide_band_m'],heldout=i in ip['heldout_ids']))
    for scenario in ('nominal','relax_large'):
        folder=M6/scenario;e=read(folder/'run.json')
        assert e['registration_sha256']==pins[M6/'registration.json']
        pins[folder/'uncut.json']=e['uncut_sha256']
        ticks={v['tick'] for v in e['load']}|{1}
        for name,f in e['captures'].items():
            if f['tick'] in ticks or name.endswith('_review'):
                for a in (f,(e['review_sidecars']|e['scoring_sidecars'])[name]):
                    p=folder/a['file']; assert p.resolve().is_relative_to(folder)
                    pins[p]=a['sha256']
    lock.allow.update(pins)
    # Verify the content, not just the catalog, before any model measurement.
    for p,h in pins.items():
        checked(p,h)
    OUT.parent.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=False)
    put(OUT/'registration.json',dict(commit=head,protocol=proto,cohort=cohort,
        manifest_counts=[dict(scenario=s,guide_band_m=g,episodes=len(v)) for (s,g),v in groups.items()],
        input_sha256={key(p):h for p,h in pins.items()},
        source_sha256={key(p):sha(p) for p in sorted(HERE.glob('*s2a*.py'))}))


def bind():
    lock=Boundary()
    sys.addaudithook(lock)
    reg=read(OUT/'registration.json')
    for n,h in reg['input_sha256'].items():
        p=ROOT/n;lock.allow.add(p)
    for n,h in reg['source_sha256'].items():
        checked(ROOT/n,h)
    for n,h in reg['input_sha256'].items():
        # Large frame files are rechecked at actual read; verify small frozen parameters now.
        if not n.endswith('.npz') or n==key(CAD):
            checked(ROOT/n,h)
    return reg


if __name__=='__main__':
    guard=Boundary()
    sys.addaudithook(guard)
    register(guard)
