"""Q1b: registered training-only intermediate-row boundary scan and pair accounting."""
from collections import Counter, defaultdict
from pathlib import Path
import os
import shutil
import subprocess
import sys

import numpy as np

import s2q1_pilot_v1 as q
import s2q1_train_inventory_v1 as inventory
import s2q1b_dispatch_v1 as dispatch
from s2o1_temporal_io_v1_4 import restrict
from seam_damage_v2 import DamageBaseline, within_envelope


SELF=Path(__file__).resolve()
NAME='s2q1b_intermediate_gradient_v1'
OUT=q.OUT.with_name(NAME)
STORE=q.STORE.with_name(NAME)
PROTO=q.PROTO.with_name(NAME+'.json')
Q1='3db3ab4d2216c513d30cf3009e4b4991c44cc30f94238c1a382b78d616204140'
PARENT='b1c9341cc462448d9b644df6516bd717731f2cf7128c0b26f191362fb6faba3c'
CHECK,KEY,read,sha,put=q.CHECK,q.KEY,q.read,q.sha,q.put
BANDS,ROWS,PORTS=q.BANDS,q.ROWS,q.PORTS
BASE=4115000
LEVELS=(0,25,50,75)
audit_episode=q.audit_episode
process_check=q.p1.process_check
DISPATCH=Path(dispatch.__file__)
REG=OUT/'registration.json'
DECISION=OUT/'decision.json'
MANIFEST=OUT/'delivery_manifest.json'
TABLE=OUT/'training_pairs.json'


def jobs():
    out=[]
    for batch in range(8):
        rr,t=batch%2,batch//2
        row=(5,7)[rr]
        for wave in range(4):
            for b,band in enumerate(BANDS):
                g=4*batch+b
                phase=LEVELS[(wave+t+b+rr)%4]
                phases=[75]*4;phases[ROWS.index(row)]=phase
                out.append(dict(index=len(out),family=96+g,split='train',contrast_row=row,
                    guide_band_m=band,preload_um=[[167,176,188,197][t],167+4*((b+4*rr+t)%8)],
                    phases_um=phases,targets=list(ROWS),seed=BASE+len(out),appearance_seed=BASE+200+g,
                    rgbd_seed_base=512*(BASE+300+g),sigma_m=.0005))
    return out


def assert_matrix(js,old):
    assert len(js)==128 and {j['index'] for j in js}==set(range(128))
    used={tuple(j['preload_um']) for j in old};groups=defaultdict(list)
    for j in js:groups[j['family']].append(j)
    loads={tuple(v[0]['preload_um']) for v in groups.values()}
    assert len(loads)==len(groups)==32 and loads.isdisjoint(used) and all(x in range(165,201) for l in loads for x in l)
    assert set(groups).isdisjoint(j['family'] for j in old)
    cells=Counter()
    for vs in groups.values():
        v=vs[0];n=ROWS.index(v['contrast_row']);cells[v['contrast_row'],v['guide_band_m']]+=1
        assert len(vs)==4 and sorted(j['phases_um'][n] for j in vs)==list(LEVELS)
        for j in vs:
            assert j['split']=='train' and all(j[k]==v[k] for k in ('guide_band_m','contrast_row','preload_um','appearance_seed','rgbd_seed_base'))
            assert all(x==75 for a,x in enumerate(j['phases_um']) if a!=n)
            assert j['guide_band_m']==BANDS[j['index']%4]
    assert cells=={(row,b):4 for row in (5,7) for b in BANDS}
    assert len({j['seed'] for j in js})==128 and len({j['appearance_seed'] for j in js})==len({j['rgbd_seed_base'] for j in js})==32


def seed_audit(js):
    new={j[k] for j in js for k in ('seed','appearance_seed')}
    frames={j['rgbd_seed_base']+n for j in js for n in range(10)}
    assert len(new)==160 and len(frames)==320 and new.isdisjoint(frames)
    assert all(q.BASE<=v<q.BASE+10000 for v in new|{j['rgbd_seed_base']//512 for j in js})
    # The Q1 signed inventory covers the whole base-ID reservation. Recheck all
    # its public protocol files, then check exact new IDs and shutter seeds against
    # the current public registries (including Q1) and the historical seed blocks.
    old=read(q.PROTO)['seed_audit']['public_configs']
    for k,v in old.items():CHECK(q.ROOT/k,v)
    seen={};values=new|frames
    def check(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if 'seed' in k.lower():
                    for x in v if isinstance(v,list) else [v]:
                        if type(x) is int or isinstance(x,str) and x.isdecimal():assert int(x) not in values
                    if k in ('rgbd_seed_base','fk_seed_base') and type(v) is int:
                        assert not any(v<=x<v+512 for x in values)
                check(v)
            if type(obj.get('seed_base')) is int and type(obj.get('n')) is int:
                assert not any(obj['seed_base']<=x<obj['seed_base']+obj['n'] for x in values)
        elif isinstance(obj,list):
            for v in obj:check(v)
    for folder,ds,ns in os.walk(q.ROOT/'config'):
        ok=lambda s:not any(t in s.lower() for t in ('holdout','confirm'))
        ds[:]=[d for d in ds if ok(d)]
        for n in sorted(ns):
            path=Path(folder)/n
            if ok(n) and path.suffix=='.json' and path!=PROTO:
                seen[KEY(path)]=sha(path);check(read(path))
    assert set(old)<=set(seen) and KEY(q.PROTO) in seen
    for prefix,split,count in [('learned_perception_v1','dev',3000),*[
            ('markerless_stage1_v1',s,n) for s,n in (('D_train',320),('D_cal',40),('D_val',40))]]:
        for i in range(count):
            assert int.from_bytes(q.hashlib.sha256(f'{prefix}/{split}/{i}'.encode()).digest()[:8],'big') not in values
    return dict(public_configs=seen,unique_episode_ids=128,appearance_ids=32,used_frame_noise_ids=320,overlaps=0)


def boundary(mode,index=None):
    def historical(event,args):
        if event not in ('open','os.listdir','os.scandir'):return
        v=args[0]
        if not isinstance(v,(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(v)))
        if p.is_relative_to(q.STORE):
            rel=p.relative_to(q.STORE).parts
            if not (mode=='capture' and event=='open' and len(rel)==2 and rel[1]==q.MECHANICS
                    and rel[0].startswith('ep') and rel[0][2:].isdigit() and int(rel[0][2:])%8<4):
                raise PermissionError('Q1 sensor/label stores sealed; loaded-only reference allowed to manager')
    sys.addaudithook(historical)
    q.p1.bind(q.boundary,OUT=OUT,STORE=STORE,PROTO=PROTO,jobs=jobs)(mode,index)


def parents():
    m=read(CHECK(q.OUT/'delivery_manifest.json',Q1));t=read(CHECK(inventory.MAN,PARENT))
    assert t['acquisition_manifest']==Q1 and t['status']=='Q1_INCONCLUSIVE_TRAIN_PAIRS'
    for p in (q.PROTO,q.SELF,Path(q.acquisition.__file__)):CHECK(p,m['files'][KEY(p)])
    for p in (inventory.SELF,inventory.RESULT):CHECK(p,t['files'][KEY(p)])
    return m,t


def plan():
    boundary('plan');m,_=parents();js=jobs();old=q.verified()
    assert_matrix(js,old['jobs']);seeds=seed_audit(js)
    assert not any(p.exists() for p in (OUT,STORE,PROTO))
    assert process_check()['ok'] and shutil.disk_usage(q.EXT).free>32*1024**3
    h=dict(old['sources'])
    for p in (SELF,DISPATCH,inventory.SELF,Path(sys.modules[restrict.__module__].__file__)):h[KEY(p)]=sha(p)
    assert all(b'\r' not in p.read_bytes() for p in (SELF,DISPATCH))
    scan=read(CHECK(q.OUT/'scan_receipt.json',m['files'][KEY(q.OUT/'scan_receipt.json')]))
    refs=[dict(index=i,band=i%4,sha256=r['mechanics']) for i,r in enumerate(scan['attempts']) if i%8<4]
    assert len(refs)==384 and scan['complete']==768
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=q.ROOT,text=True).strip()
    OUT.mkdir();STORE.mkdir()
    put(PROTO,dict(stage='Q1b train-only four-level intermediate-row sweep',head=head,parent=PARENT,q1=Q1,
        sources=h,seed_audit=seeds,jobs=js,old_loaded_references=refs,ports=PORTS,ws_ports=[x+20 for x in PORTS],
        matrix='Two rows (5/7) x four original guide bands x four distinct, new mechanical families per cell x four phases (0/25/50/75 um). Exactly one contrast bite per episode. All three other phases are +75 um. Same appearance and depth-noise draw per quartet. Four guarded closures, ten registered exposures; no view or extra closure arm. Fixed-order four-lane acquisition; one attempt. Non-anatomical PBD sheet, simulation only.',
        mechanics='Each quartet must match precontrast command/tick/history and FK receipts, exact loaded node state and both contrast cameras (K exact, R/t atol 1e-7). Per band, require >=0.001 mm maximum loaded-node displacement against all prior same-band Q1 families as well as earlier Q1b families. Compare physical state, not changes in noise or appearance. P1b phases are a search range, not comparison evidence.',
        scoring='Score only after complete, clean scan and packet integrity check. Independent edge table: partial=(r-1,r), clean=(r,r); retain next_partial and all other states. Sort by commanded contrast phase; inspect only adjacent 25 um steps, either orientation. Select the LOWEST actual partial/clean transition first, then enforce measured FK difference <=0.15 mm; no fallback to a higher transition if lowest fails. Record every family including multiple transitions, reversal, off-target and exclusions. At most one pair/family.',
        gate='All eight Q1b cells individually require >=2 of four new families with a qualifying pair. Do not pool with Q1 for this gate. Keep previous training evidence (including row 9) immutable; combined counts descriptive only. A pass releases training-pair data for Q2 development, not a classification, calibration, acceptance or online use.',
        isolation='No Q1 calibration/evaluation labels or raw sensors. Q1 class-free historical mechanics files are hash-verified and only loaded geometry is decoded for diversity. Q1b manager cannot read labels during capture. Sensor features never get FK, preload, phase, family, file names or structural truth. Train-only Q1b scorer uses a write-once path allowlist. No reruns/backfills; stop later waves on any guard, integrity, distinctness, cleanup or resource fault. All in-flight and unattempted slots reported.',
        online_attempts=0,holdout_access=False,no_M7=True))
    put(REG,dict(protocol=sha(PROTO),parent=PARENT,head=head))


def verified():
    r=read(REG);p=read(CHECK(PROTO,r['protocol']))
    assert p['parent']==r['parent']==PARENT and p['q1']==Q1 and r['head']==p['head'] and p['jobs']==jobs()
    for k,v in p['sources'].items():CHECK(q.ROOT/k,v)
    return p


def new_book(audit):
    historical=[[] for _ in BANDS]
    for r in read(PROTO)['old_loaded_references']:
        p=q.STORE/f"ep{r['index']:03d}"/q.MECHANICS
        with np.load(CHECK(p,r['sha256']),allow_pickle=False) as z:nodes=z['loaded']
        assert nodes.shape==(14,24,3) and np.isfinite(nodes).all()
        historical[r['band']].append(nodes)
    assert [len(v) for v in historical]==[96]*4
    audit.update(quartets=0,matched_histories=0,min_vs_Q1_mm=None,min_within_Q1b_mm=None)
    return dict(old=list(map(np.stack,historical)),prior=[[] for _ in BANDS],first={})


def inspect_wave(records,book,audit):
    for r in records:
        n=r['index'];b=n%4;w=(n//4)%4
        with np.load(CHECK(STORE/f'ep{n:03d}'/q.MECHANICS,r['mechanics']),allow_pickle=False) as z:d={k:z[k] for k in z.files}
        if w==0:
            v=d['loaded']
            for ref,k in [(book['old'][b],'min_vs_Q1_mm'),(book['prior'][b],'min_within_Q1b_mm')]:
                if not len(ref):continue
                dist=float(np.min(np.max(np.linalg.norm(np.asarray(ref)-v,axis=-1),axis=(1,2))))*1000
                audit[k]=dist if audit[k] is None else min(audit[k],dist)
                if dist<.001:raise ValueError(f'loaded-node diversity failed: {k}, episode {n}')
            book['prior'][b].append(v);book['first'][b]=d
        else:
            a=book['first'][b]
            assert all(np.array_equal(a[k],d[k]) for k in ('loaded','history','K'))
            assert all(np.allclose(a[k],d[k],rtol=0,atol=1e-7) for k in ('R','t'))
            audit['matched_histories']+=1
            audit['quartets']+=int(w==3)


def choose(members):
    members=sorted(members,key=lambda r:r['phase_um'])
    assert [v['phase_um'] for v in members]==list(LEVELS)
    transitions=[]
    for a,b in zip(members,members[1:]):
        if {a['cls'],b['cls']}=={'partial','clean'}:
            partial,clean=(a,b) if a['cls']=='partial' else (b,a)
            transitions.append(dict(low_um=a['phase_um'],high_um=b['phase_um'],partial=partial['episode'],
                clean=clean['episode'],reverse=a['cls']=='clean',fk_difference_mm=abs(a['fk_mm']-b['fk_mm'])))
    lowest=transitions[0] if transitions else None
    ok=lowest is not None and lowest['fk_difference_mm']<=.15
    return dict(members=members,transitions=transitions,selected=lowest if ok else None,
        multiple=len(transitions)>1,has_reverse=any(t['reverse'] for t in transitions),
        reason=None if ok else 'lowest_transition_fk_outside' if lowest else 'no_adjacent_opposite_classes')


def score():
    inputs=[REG,PROTO,q.PROTO,OUT/'scan_started.json',OUT/'scan_receipt.json',inventory.MAN,inventory.RESULT,q.OUT/'delivery_manifest.json']
    caps=restrict(q.ROOT,q.EXT,[*inputs,TABLE,DECISION,MANIFEST],[TABLE,DECISION,MANIFEST],[])
    r=read(REG);spec=read(CHECK(PROTO,r['protocol']))
    assert r['parent']==spec['parent']==PARENT and spec['q1']==Q1
    for k,v in spec['sources'].items():
        p=q.ROOT/k;caps.add(p);CHECK(p,v)
    tm=read(CHECK(inventory.MAN,PARENT));old=read(CHECK(inventory.RESULT,tm['files'][KEY(inventory.RESULT)]))
    assert tm['acquisition_manifest']==Q1 and read(CHECK(q.OUT/'delivery_manifest.json',Q1))['status']=='Q1_ACQUIRED_LABELS_UNOPENED'
    s=read(OUT/'scan_receipt.json');assert s['protocol']==read(OUT/'scan_started.json')['protocol']==sha(PROTO)
    js=spec['jobs'];assert js==jobs();assert len(s['attempts'])+s['unattempted']==len(js)==128
    clean=process_check();complete=(s['complete']==128 and not s['failure'] and s['process_check']['ok'] and clean['ok'])
    if complete:assert s['audit']['quartets']==32 and s['audit']['matched_histories']==96
    receipts={};errors=[];frames=0;rows=defaultdict(list)
    for i,attempt in enumerate(s['attempts']):
        try:
            j=js[i];assert attempt['index']==i and j['split']=='train'
            folder=STORE/f'ep{i:03d}';caps.update(folder/n for n in ('receipt.json','sensors.json','packet_hashes.json',q.MECHANICS))
            rec=read(CHECK(folder/'receipt.json',attempt['receipt_sha']));receipts[i]=attempt['receipt_sha']
            assert all(attempt[k]==v for k,v in rec.items()) and rec['attempt']==1
            fs=read(CHECK(folder/'sensors.json',rec['sensors']));hs=read(CHECK(folder/'packet_hashes.json',rec['packets']))
            assert rec['frames']==len(fs)==len(hs)
            for z,(f,h) in enumerate(zip(fs,hs,strict=True)):
                assert f['serial']==h['serial']==z and f['file']==h['file']==f'sensor_{z:03d}.npz' and f['sha256']==h['sha256']
                path=folder/f['file'];caps.add(path);CHECK(path,f['sha256']);frames+=1
            if not complete:continue
            assert rec['outcome']=='complete' and attempt['returncode']==0 and len(fs)==10
            row=j['contrast_row'];t=2*(1+ROWS.index(row));states=[]
            for serial in (0,t,t+1):
                h=hs[serial];assert h['scorer']==f'scorer/edges_{serial:03d}.npz'
                path=folder/h['scorer'];caps.add(path)
                with np.load(CHECK(path,h['scorer_sha256']),allow_pickle=False) as z:states.append(z['edges'])
            assert np.array_equal(states[1],states[2])
            d=DamageBaseline(states[0]).score(states[2]);assert within_envelope(d,9)
            pre,far=d['prefix_rows'],d['farthest_partial_row_end'];cls=inventory.classification(row,pre,far)
            with np.load(CHECK(folder/q.MECHANICS,rec['mechanics']),allow_pickle=False) as z:fk=float(z['fk'])
            assert np.isfinite(fk)
            rows[row,i%4,j['family']].append(dict(episode=i,phase_um=j['phases_um'][ROWS.index(row)],fk_mm=fk,
                cls=cls,prefix=pre,farthest_touched=far,uncut_review=fs[1]['sha256'],previous_review=fs[t-1]['sha256'],
                work=fs[t]['sha256'],review=fs[t+1]['sha256']))
        except Exception:errors.append(dict(index=i,error=q.traceback.format_exc()))
    reports=[];strata=[];passed=False
    if complete and not errors:
        for (row,b,g),vs in sorted(rows.items()):reports.append(dict(row=row,band=BANDS[b],family=g,**choose(vs)))
        assert len(reports)==32
        for row in (5,7):
            for band in BANDS:
                rs=[r for r in reports if (r['row'],r['band'])==(row,band)];assert len(rs)==4
                ct=sum(r['selected'] is not None for r in rs)
                strata.append(dict(row=row,band=band,groups=4,pairs=ct,passed=ct>=2))
        passed=all(s['passed'] for s in strata)
    status=('Q1B_HARD_STOP' if not complete or errors else 'Q1B_TRAIN_PAIRS_AVAILABLE' if passed else 'Q1B_INCONCLUSIVE_TRAIN_PAIRS')
    put(TABLE,dict(scope='Q1b training only; phase/FK/IDs/labels are not optical inputs',status=status,
        families=reports,prior_training_manifest=PARENT))
    put(DECISION,dict(status=status,protocol=sha(PROTO),training_table=sha(TABLE),complete=s['complete'],
        scheduled=len(js),attempted=len(s['attempts']),unattempted=s['unattempted'],verified_exposures=frames,
        mechanical_audit=s['audit'],failure=s['failure'],integrity_errors=errors,cleanup=clean,
        q1b_strata=strata,q1b_pairs=sum(v['pairs'] for v in strata),coverage_passed=passed,prior_training_strata=old['strata'],
        q2_training_data_ready=passed,classification_gate_evaluated=False,online_attempts=0,
        calibration_labels_opened=False,evaluation_labels_opened=False,holdout_access=False,no_M7=True))
    files=[SELF,DISPATCH,PROTO,REG,OUT/'scan_started.json',OUT/'scan_receipt.json',TABLE,DECISION]
    put(MANIFEST,dict(status=status,parent=PARENT,q1=Q1,episode_receipts=receipts,
        files={KEY(p):sha(p) for p in files},holdout_access=False,no_M7=True))
    print(status,sha(MANIFEST),flush=True)


if __name__=='__main__':
    act=sys.argv[1]
    if act=='plan':plan()
    elif act=='worker':raise SystemExit(0 if q.acquisition.worker(int(sys.argv[2]),sys.modules[__name__]) else 1)
    elif act=='capture':raise SystemExit(0 if dispatch.run(sys.modules[__name__]) else 1)
    elif act=='score':score()
    else:raise ValueError(act)
