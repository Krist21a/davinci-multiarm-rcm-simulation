"""Test depth availability at fixed optical rays, without choosing new points or authorizing actions."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_post_support as support
from phase4_post_support import DATA,HOME,ROOT,sha,read,check,dual,emit,SLOTS,POST
import phase4_open_sync_audit as sync
import run_phase4_signed_reserve_v1 as transfer

ID = 'phase4_return_visibility_v2'
DEST = DATA/ID
PARENTS = {support.run.ID:support.PIN,transfer.ID:'b855323eb681802910a6ea624d3cdfa554cae50cfb7bb1c1b491c57d5d6d093f'}
TAGS = sync.TAGS[:3]


def protocol():
    check(tuple(SLOTS)==('probe_2_0','probe_3_0') and tuple(SLOTS)==tuple(transfer.SLOTS[2:]),
          'expected both matched targets, already filtered')
    paths = [Path(__file__),*(Path(m.__file__) for m in
             (support,support.tracking,support.tracking.local,support.patch_view,sync,dual))]
    return dict(id=ID,parents=PARENTS,slots=list(SLOTS),primary=list(TAGS),post=POST,
                amendment='V1 double-sliced an already filtered pair and processed zero images. No evidence.',
                invalid_prior='c51ee771a1c9de843cd2c471596327e9eb2c8a2e259cb7dc838d58706f11ea28',
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                design='Retrospective optical availability only. Both paired targets for each control. '
                'Use the loaded 1 and 14 rays on near, confirmation and stage plus the first post-cut '
                'return where reached. At stage compare the previous confirmed view as a separate reference. '
                'Retain both repeated shutters when available. Count a pair only when both rays land on '
                'front surface with native depth. Absent reference points are missing. Report how many '
                'images provide three of four such rows, without claiming correspondence, accuracy or '
                'safety. Do not move, combine samples, backfill depth or select a reference.',
                authority=False,qualification=False,independent_trials=0)


def sample(frame,reference):
    coords = np.array(reference['facts']['xyz'],float)[:,[0,2]]
    check(coords.shape==(4,2,3) and np.isfinite(coords).all(),'invalid optical rays')
    rows = []
    for pair in coords:
        rays = []
        for point in pair:
            if point[2]<=0.:
                rays.append(dict(label='missing',valid=False,depth=False))
                continue
            item = support.coverage(frame,[[point]])[0][0]
            rays.append({k:item[k] for k in ('label','valid','depth')})
        rows.append(rays)
    return rows


def count(rows):
    check(len(rows)==4 and all(len(p)==2 and all(v['label'] in
          ('face','wall','metal','other','missing') for v in p) for p in rows),'incomplete rays')
    return sum(all(v['valid'] and v['depth'] and v['label']=='face' for v in p) for p in rows)


def observe(parent,name):
    root = DATA/parent
    folder = root/name
    files = read(root/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    held = d['cycles']['2']['hold']
    check(all(d[k]['consumed'] for k in TAGS[:2]) and d[TAGS[2]]['steps']==515
          and (POST in d)==(parent==support.run.ID),'missing paired observations')
    targets = [*TAGS,POST] if POST in d else TAGS
    readings = {}
    for tag in targets:
        refs = dict(loading=d['hold']['arrival']['reply'])
        if tag==TAGS[-1]:
            refs['confirmed'] = held[TAGS[1]]['reply']['current']
        frames = [tag] if tag==POST else [tag,*(sync.validate(d,tag,i)[0] for i in range(2))]
        readings[tag] = []
        for k in frames:
            digest = d[k]['digest']
            frame = dual.image(folder,files,k,digest)
            readings[tag].append(dict(digest=digest,samples={key:sample(frame,v) for key,v in refs.items()}))
    return readings


def summarize(rows):
    check(list(rows)==list(PARENTS) and len(SLOTS)==2,'missing control or paired targets')
    result,seen = {},set()
    for parent,group in rows.items():
        tags = [*TAGS,POST] if parent==support.run.ID else list(TAGS)
        check(list(group)==list(SLOTS),'changed slots')
        report = result[parent] = {}
        for name,records in group.items():
            check(list(records)==tags,'wrong exposures')
            for k,frames in records.items():
                refs = ['loading','confirmed'] if k==TAGS[-1] else ['loading']
                check(len(frames)==(1 if k==POST else 3),'wrong shutter count')
                for item in frames:
                    check(list(item['samples'])==refs,'different reference')
                    # The same input may occur across protocols. Never count it as independent.
                    seen.add(item['digest'])
                    for ref,samples in item['samples'].items():
                        a = report.setdefault(k,{}).setdefault(ref,dict(counts=[],enough=0))
                        n = count(samples)
                        a['counts'].append(n)
                        a['enough'] += n>=3
    check(len(seen)>=6 and sum(len(frames) for g in rows.values() for r in g.values()
          for frames in r.values())==38,'incomplete exposure coverage')
    return dict(coverage=result,exposures=38,distinct_images=len(seen),authority=False,qualification=False,independent_trials=0)


def main():
    cfg = protocol()
    for key,digest in PARENTS.items():
        root = DATA/key
        check(sha(root/'dual/summary.json')==digest==sha(HOME/key/'dual/summary.json')
              and sha(root/'lock.json')==sha(HOME/key/'lock.json'),'unverified parent')
    DEST.mkdir(exist_ok=False)
    emit(DEST/'start.json',cfg)
    rows = {p:{n:observe(p,n) for n in SLOTS} for p in PARENTS}
    check(cfg==protocol(),'changed inputs')
    emit(DEST/'observations.json',rows)
    emit(DEST/'summary.json',dict(summarize(rows),start=sha(DEST/'start.json'),scores=sha(DEST/'observations.json')))
    print('seal',sha(DEST/'summary.json'),flush=True)


if __name__=='__main__':
    main()
