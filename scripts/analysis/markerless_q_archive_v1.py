"""Checkpoint the sealed Q1-Q3 repo artifacts; never traverse the external episode store."""
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'validation/task/markerless_stage2_v1'
OUT=BASE/'markerless_q1_q3_archive_v1.json'
STAGES="""
s2q1_mechanical_pilot_v1 s2q1_reclose_mechanics_v1 s2q1_train_inventory_v1 s2q1b_intermediate_gradient_v1
s2q2_direct_roles_preflight_v1 s2q2_direct_view_v1 s2q2_direct_view_v1_1 s2q2_dual_view_v1
s2q2_foreground_train_v1 s2q2_live_slat_witness_v1 s2q2_partial_heads_v1 s2q2_partial_heads_v1_1
s2q2_passive_slat_v1 s2q2_plane_depth_v1 s2q2_reference_check_v1 s2q2_slat_witness_preflight_v1
s2q2_veto_witness_v1 s2q2_view_screen_v1 s2q2_work_ray_owner_v1 s2q3_development_read_v1
s2q3_entry_quality_v1 s2q3_entry_support_v1 s2q3_entry_trace_v1 s2q3_mimic_train_v1
s2q3_read_preflight_v1 s2q3_read_preflight_v1_1 s2q3_refdiag_v1 s2q3_reference_equivalence_v1
s2q3_release_check_v1
""".split()
TRUST={
    's2q1_mechanical_pilot_v1':'3db3ab4d2216c513d30cf3009e4b4991c44cc30f94238c1a382b78d616204140',
    's2q1b_intermediate_gradient_v1':'8e3d8717a62bd4bf3570d6650e202e691ab516b93638eaaf0e41a31dff477abb',
    's2q3_entry_support_v1':'570c4fd9da92a3df43e783a88dd124dc6016d41d7cb72afd866446cc022cb539',
    's2q3_mimic_train_v1':'6488d1641a7def9bcfbd997aa43926e95450579ff57b2c3a23771cfc6b8fd17e'}


def build():
    repo={};omit={};external={};seals={}
    def pin(path,expected=None):
        full=path.resolve()
        assert full.is_relative_to(ROOT)
        k=full.relative_to(ROOT).as_posix()
        assert not any(s in k.lower() for s in ('holdout','confirm_h2','h2_confirm'))
        target=omit if path.suffix=='.npz' and path.name!='heads.npz' else repo
        if k not in target:
            with full.open('rb') as f:target[k]=hashlib.file_digest(f,'sha256').hexdigest()
        if expected is not None and target[k]!=expected:raise ValueError('pin drift: '+k)
        return target[k]
    def ext(k,h):
        assert len(h)==64 and int(h,16)>=0 and external.get(k,h)==h
        external[k]=h
    for name in STAGES:
        d=BASE/name;f=d/'delivery_manifest.json';seals[name]=pin(f,TRUST.get(name))
        m=json.loads(f.read_bytes())
        for k,h in m['files'].items():pin(ROOT/k,h)
        # Byte-hash the released development summaries as opaque deliverables.
        # Nothing here decodes a development prediction, scene, image or label.
        for path in d.iterdir():
            if path.is_file() and path.suffix in ('.json','.npz'):pin(path)
        cfg=ROOT/'config/learn'/(name+'.json')
        if cfg.is_file():
            pin(cfg);settings=json.loads(cfg.read_bytes())
            for field in ('source','sources','meta','pins','files'):
                for k,h in settings.get(field,{}).items():
                    if '/' in k and isinstance(h,str) and len(h)==64:pin(ROOT/k,h)
        for idx,h in (m.get('episode_receipts') or m.get('receipts') or {}).items():
            ext(f'{name}/ep{int(idx):03d}/receipt.json',h)
        for k,h in m.get('external',{}).items():ext(f'{name}/{k}',h)
        if name in ('s2q1_reclose_mechanics_v1','s2q2_live_slat_witness_v1','s2q3_mimic_train_v1'):
            cap=json.loads((d/('scan_receipt.json' if name=='s2q3_mimic_train_v1' else 'capture.json')).read_bytes())
            for row in cap['rows'] if 'rows' in cap else [cap['row']]:
                ext(f"{name}/ep{row['ep']:03d}/receipt.json",row.get('sha') or row['receipt'])
    for path in (ROOT/'scripts/learn').glob('s2q[123]*.py'):pin(path)
    pin(Path(__file__))
    return dict(stages=seals,repo_files=dict(sorted(repo.items())),large_local_repo_files=dict(sorted(omit.items())),
        external_root='F:/davinci_m5_learn',inherited_external_pins=dict(sorted(external.items())),
        scope='Checkpoint of 29 already sealed studies through mimic_train and entry_support v1. Repo source and artifact bytes verified; external episode receipt and layer hashes inherited, NOT rehashed or opened. Episode receipts bind packet/sensor/scorer tables. Other dependency, asset and runtime hashes remain in their original manifests. A Git checkout alone is not a raw-data or environment backup. No new evaluation.')


if __name__=='__main__':
    assert __debug__ and not OUT.exists()
    obj=build()
    with OUT.open('x',encoding='ascii',newline='\n') as f:json.dump(obj,f,sort_keys=True,indent=1);f.write('\n')
    print('checkpoint:',*(len(obj[k]) for k in ('stages','repo_files','large_local_repo_files','inherited_external_pins')))
