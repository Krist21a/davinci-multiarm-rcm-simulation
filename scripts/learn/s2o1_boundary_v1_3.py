"""P1c: paired fourth bites, with the mechanical family as the split unit."""
from pathlib import Path
import shutil
import subprocess
import sys

import s2o1_boundary_v1_2 as prior
import s2o1_collect_v1_3 as acquisition


old=prior.old
bind=old.bind
read,sha,put=prior.read,prior.sha,prior.put
NAME='s2o1_partial_observability_v1_3'
OUT=prior.OUT.with_name(NAME)
STORE=prior.STORE.with_name(NAME)
PROTO=prior.PROTO.with_name(NAME+'.json')
PARENT='436ee14a70d7327c804747b11d668d77f51f838073b4e5bde61a09ae3d703b0d'
LAND=prior.LAND
PORTS=prior.PORTS
HERE=prior.HERE
OWN=[Path(__file__),Path(acquisition.__file__),HERE/'s2o1_probe_v1_3.py']
PRELOADS=(165,170,175,180,185,190,195,200)
FIT=(0,3,4,7)
START=4103000
process_check=prior.process_check


def jobs():
    out=[]
    for g,load in enumerate(PRELOADS):
        for half in (0,1):
            for b,band in enumerate(old.BANDS):
                i=len(out)
                # Counterbalance launch order; both terminal conditions stay in the same split.
                phase=(50,75)[(half+g+b)%2]
                out.append(dict(index=i,seed=START+i,family=g,preload_um=load,
                    split='fit' if g in FIT else 'check',phase_um=phase,phases_um=[75,75,75,phase],
                    guide_band_m=band,targets=list(old.ROWS),appearance_seed=START+128+g,
                    rgbd_seed_base=512*(START+256+4*g+b),sigma_m=.0005))
    return out


boundary=bind(prior.boundary,OUT=OUT,STORE=STORE,PROTO=PROTO,jobs=jobs)
sources=bind(prior.sources,OWN=OWN)


def inherited():
    return {old.base.key(p):sha(p) for p in (*prior.OWN,old.ROOT/'scripts/task/run_stage2_s2c_closed_loop_v2.py',
        old.ROOT/'scripts/task/sim_world.py',old.ROOT/'scripts/task/run_m6_hinge_dev.py')}


def plan():
    boundary('plan')
    assert not any(p.exists() for p in (OUT,STORE,PROTO))
    assert all(b'\r' not in p.read_bytes() for p in OWN)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=old.ROOT,text=True).strip()==old.base.HEAD
    m=read(old.base.checked(prior.OUT/'delivery_manifest.json',PARENT))
    assert m['status']=='P1B_INCONCLUSIVE_PAIR_COVERAGE' and m['parent']==prior.PARENT
    for n,h in m['files'].items():old.base.checked(old.ROOT/n,h)
    old.verify()
    previous=prior.verified()
    assert previous['head']==old.base.HEAD and shutil.disk_usage(old.base.EXT).free>20*1024**3
    js=jobs()
    assert len(js)==len({x['seed'] for x in js})==64
    assert set(x['seed'] for x in js).isdisjoint(x['seed'] for x in previous['jobs'])
    for g in range(8):
        for band in old.BANDS:
            pair=[x for x in js if x['family']==g and x['guide_band_m']==band]
            assert len(pair)==2 and sorted(x['phase_um'] for x in pair)==[50,75]
            assert all(pair[0][k]==pair[1][k] for k in ('family','preload_um','split','appearance_seed','rgbd_seed_base'))
    OUT.mkdir();STORE.mkdir()
    spec=dict(previous,stage='P1c fourth-bite controlled pairs on the existing non-anatomical sheet; development only',
        parent=PARENT,sources=sources(),inherited=inherited(),historical_sources=sha(prior.PROTO),jobs=js,
        scan='8 symmetric preload displacements (165 to 200 micrometres per arm) x 4 original guide bands x 2 terminal phases. One new simulator per member. Only vary the existing guarded initial preload within its original 0.20 mm per-arm bound; verify accepted bilateral actuator records. First three commanded phases fixed at +75 um for every episode. Fourth +50 or +75 um, never adapted. Same 3/5/7/9 geometry, WORK/REVIEW shutters, envelope and hard stops as P1b. Four lanes, no reruns.',
        split='Fit families 0,3,4,7; blind check 1,2,5,6. Both terminal sides and all bands kept together per family. Balanced launch order. Appearance varies by family, never by side; common depth noise stream within each band-family pair, different across groups. No rerender augmentation. Two members count as one paired mechanical condition, not two independent qualification trials.',
        pairs='Row 9 only. Match exclusively within a band and mechanical family. Require identical first-three registered phases, accepted preloads, pre-fourth command digest/tick/count, identical canonical node/edge traces at all 8 preceding shutters and first-three executed FK receipts. Same appearance/noise, same K and WORK/REVIEW extrinsics (atol 1e-7), opposite actual edge classes (8,9)/(9,9), measured FK difference <=0.15 mm. Report all unmatched groups with reasons; never filter on reader success.',
        diversity='Confirm different preload groups are mechanically different in each band: maximum node displacement between their loaded or third-bite REVIEW geometries must be >=0.001 mm for every pair of groups. Check across split as well. A changed seed, last-command phase, or noise-only difference does not qualify.',
        probe='Unchanged P1b feature extraction, two-scale nearest-centroid fit and threshold. Only new row-9 matched fit pairs train it; no check or old pilot features train it. Freeze predictions for all 64 before opening any check labels. All-eligible and paired confusion counts per band. Pairwise score ordering and same-history sensor collisions are descriptive only, not substitute gates.',
        development_gate='Complete all 64 safely. At least 2 qualifying matched mechanical groups per band in EACH split, plus between-group physical diversity; otherwise P1C_INCONCLUSIVE_PAIR_COVERAGE. With coverage, >=80% partial recall AND >=80% clean-full recognition in EVERY band on both all eligible and matched check episodes; otherwise P1C_PILOT_PROBE_NOT_QUALIFIED. Passing P1C_PILOT_FEASIBLE_ONLY is permission to design/run separately registered powered blind experiment, not P1 qualification. A pair of identical rendered packets or a poor probe is not global impossibility; no fixture switch or D3 from this pilot.',
        history_audit='Per pair: verify actual three-bite history at eight shutters, not just identical intended commands. Count actual raw/noisy RGB-D equality at closed WORK and REVIEW on both terminal members. Never pass scorer nodes/edges/FK or class to an optical model.')
    put(PROTO,spec)
    put(OUT/'registration.json',dict(protocol=sha(PROTO),parent=PARENT,head=old.base.HEAD))


def verified():
    reg=read(OUT/'registration.json')
    p=read(old.base.checked(PROTO,reg['protocol']))
    assert reg['parent']==p['parent']==PARENT and p['sources']==sources() and p['inherited']==inherited()
    assert p['jobs']==jobs()
    return p


capture=bind(prior.capture,boundary=boundary,verified=verified,STORE=STORE,OUT=OUT,PROTO=PROTO,
             jobs=jobs,__file__=__file__)


if __name__=='__main__':
    act=sys.argv[1]
    if act=='plan':plan()
    elif act=='worker':raise SystemExit(0 if acquisition.worker(int(sys.argv[2]),sys.modules[__name__]) else 1)
    elif act=='capture':raise SystemExit(0 if capture() else 1)
    else:raise ValueError(act)
