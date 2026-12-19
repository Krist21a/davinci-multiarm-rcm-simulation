"""Transport frozen bank hypotheses to eight earlier recovery batches. No new trials."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_bank_transport_audit as previous
from phase4_bank_transport_audit import (ROOT,HOME,DATA,SLOTS,read,emit,check,sha,lock,metrics,
                                         validate,eye,agreement)
from phase4_material_transport_audit import recorded,policy,width

ID = 'phase4_bank_transfer_v1'
OUT = DATA/ID
BASE = HOME/previous.ID
PIN = '1f72fbc00b2817068e04c9ced2c65055672a6fa455067117266541a4b5cd9b7d'
PINS = {
    'phase4_relax_probe_v7': '891b4ea9bb043b59f9d894cb6d528441c13d0b1f2f8970dd873acee5d275bf4e',
    'phase4_relax_probe_v8': '5e7f1b82533bd6b6ccd0723f3c844e004974d3e2cccee3a0d550eb8cec50788b',
    'phase4_relax_probe_v9': '621a0b6e4a31250cb8f682de6a8c65b39c0c7a71a9383f0df08bd847fe6e18c8',
    'phase4_relax_probe_v10': 'e76ce2d9311e24848729f25baea66332d9c9afdb20279d675e4946129b20b12e',
    'phase4_relax_probe_v11': '0666a4d80a1b0c0c6ce46b692c50b12bdd46a6d0957c5fa1e7bd69317e35e056',
    'phase4_support_resume_v1': 'd5ca3d1c9d865d677321c8e8fe922f11283da8b7e27836a7a85af7f0fe30d397',
    'phase4_support_resume_v2': '456bdc10682496bb4c2c39139abea3950640ecad311ac9d8ab41473aa8a62293',
    'phase4_repeat_paired_v1': '87bafb025a05f937be91ac8c9e80cf612cce89c684eec6c31166fcb6394c059a'
}
COUNTS = dict(zip(PINS,((0,1,2,1),(0,0,2,1),(0,4,2,5),(2,4,2,5),(2,4,2,5),
                       (0,0,2,2),(0,0,0,0),(2,4,2,5)),strict=True))
PRIMARY = 'chord_corner_midpoint'
METHODS = ('recorded',*eye.METHODS)


def tags(batch,k):
    files = read(HOME/batch/'lock.json')
    names = [Path(v).stem for v in files if v.startswith(k+'/recovery_') and v.endswith('.npz')]
    check(len(names)==COUNTS[batch][SLOTS.index(k)] and all(t[9:].isdigit() for t in names),
          'unexpected recovery file')
    return ['arrival','second_park',*names]


def plan():
    result = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'scores.json')==result['scores'] and
          sha(BASE/'lock.json')==result['lock'] and read(BASE/'start.json')==previous.plan()
          and sha(BASE/'start.json')==read(BASE/'lock.json')['start'],'changed bank observer')
    for batch,pin in PINS.items():
        p = HOME/batch
        stage = p/'recovery'
        s = read(stage/'summary.json')
        check(sha(stage/'summary.json')==pin and s['physical']==sha(p/'lock.json')
              and s['scores']==sha(stage/'scores.json') and s['lock']==sha(stage/'lock.json'),
              'changed recovery batch')
        files = read(p/'lock.json')
        for k in SLOTS:
            names = [v for v in files if v.startswith(k+'/recovery_') and v.endswith('.npz')]
            check(set(names)=={k+'/'+v+'.npz' for v in tags(batch,k)[2:]},'unreported image')
    return dict(id=ID,parent=PIN,inputs=PINS,script=sha(Path(__file__)),counts={b:list(v) for b,v in COUNTS.items()},
        primary=PRIMARY,methods=list(METHODS),design='Apply the identical frozen bank worker to all 32 '
        'attempts and all 61 recovery exposures of eight historical cohorts. No further cuts in '
        'the observation window. Include empty histories. The primary tissue-only comparison keeps '
        'the original chord and uses the optical corner and symmetric bank midpoint. Report all '
        'alternatives, the frozen consensus, missing-depth controls, exact mechanical duplicates and '
        'overlap with the earlier support-resume sample, and evaluate non-overlapping states separately. '
        'Keep fixed and same-row scores. Require all correct, no refusal, no false clear or pull, and '
        'both true pull and true overstretch for future motion consideration. No new closure, motion '
        'permission or slip assessment. Compare historical readings only. All 200 ms results descriptive.')


def predict():
    spec = plan()
    check(spec==read(OUT/'start.json') and not (OUT/'predictions.json').exists(),'rerun')
    rows = {}
    # Only the frame manifest differs. Use the original optical subprocess verbatim.
    with patch.multiple(previous,tags=tags),patch.object(previous.previous,'tags',tags):
        for batch,counts in COUNTS.items():
            rows[batch] = {k:previous.observe(batch,k) if n else None for k,n in zip(SLOTS,counts,strict=True)}
            print(batch,sum(counts),flush=True)
    check(spec==plan(),'changed protocol')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)

def grade(batch,k,pred):
    n = COUNTS[batch][SLOTS.index(k)]
    if not n:
        check(pred is None,'invented exposure')
        return []
    with patch.object(previous.previous,'tags',tags):
        folder,d,files = previous.history(batch,k)
    check(sha(folder/'support.npz')==files[k+'/support.npz'] and len(pred['steps'])==n
          and pred['images']==[previous.record(d,v)['digest'] for v in tags(batch,k)],'changed support')
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        nodes = raw['nodes']
    observed = recorded(d,'second_park')
    check(observed['rows']==pred['initial']['chord']['rows'] and
          abs(observed['mm']-pred['initial']['chord']['mm'])<1.e-8,'different anchor')
    rows = []
    for key,item in zip(tags(batch,k)[2:],pred['steps'],strict=True):
        r = d[key]
        t = r['before']['tick']
        check(r.get('steps',t)==t and 353<t<=len(nodes) and (not rows or rows[-1]['tick']<t),
              'incorrect time')
        state = nodes[[143,t-1]]
        def reference(cols,which):
            p = state[:,4:8][:,:,cols]
            return policy(np.where(np.isin(np.arange(4,8),which),width(p[0])-width(p[1]),np.nan))
        methods = dict(recorded=recorded(d,key),**item['widths'])
        subs = {m:reference(v.get('pair') or [1,14],v['rows']) for m,v in methods.items()}
        rows.append(dict(key=key,tick=t,history=sha256(state.tobytes()).hexdigest(),
            reference=reference([1,14],[4,5,6,7]),same=subs,methods=methods,agreement=item['agreement'],
            witness=item['witness'],ms=item['ms'],negatives=item['negatives']))
    return rows


def group(frames):
    return dict(n=len(frames),distinct=len(set(f['history'] for f in frames)),
                over=sum(f['reference']['action']=='overstretch_veto' for f in frames),
                scores={m:metrics(frames,m) for m in METHODS},agreement=agreement(frames))


def summarize(rows):
    prior = read(BASE/'scores.json')[previous.LARGE]
    shared = set(r['history'] for p in prior.values() for r in p['frames'])
    seen = set()
    check(list(rows)==list(PINS),'missing batch')
    all_frames,first,novel = [],[],[]
    by_batch = {}
    for batch,paths in rows.items():
        check(list(paths)==list(SLOTS),'missing slot')
        items = []
        for k,frames in paths.items():
            check([r['key'] for r in frames]==tags(batch,k)[2:],'changed schedule')
            for v in frames:
                check(list(v['methods'])==list(v['same'])==list(METHODS) and
                      v['agreement']==eye.agreement(v['methods'],v['witness']) and v['negatives']==2
                      and v['reference']['rows']==[4,5,6,7] and len(v['history'])==64 and
                      0.<v['ms']<1.e5,'bad comparison')
                items.append(v)
                if v['history'] not in seen:
                    first.append(v)
                    if v['history'] not in shared:
                        novel.append(v)
                    seen.add(v['history'])
        by_batch[batch] = group(items)
        all_frames.extend(items)
    overall = group(all_frames)
    considered = {m:bool(overall['over'] and v['pulls'] and v['correct']==v['same']==overall['n'])
                  for m,v in overall['scores'].items() if m!='recorded'}
    durations = [v['ms'] for v in all_frames]
    return dict(overall=overall,distinct=group(first),unseen=group(novel),batches=by_batch,
        overlap=len(seen&shared),empty=sum(n==0 for counts in COUNTS.values() for n in counts),
        negative_checks=sum(f['negatives'] for f in all_frames),consider=considered,
        median_ms=float(np.median(durations)),within_200_ms=sum(t<=200. for t in durations),
        new_trials=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed predictions')
    preds = read(OUT/'predictions.json')
    rows = {b:{k:grade(b,k,preds[b][k]) for k in SLOTS} for b in PINS}
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,parent=PIN,scores=sha(OUT/'scores.json'),lock=pin))
    print('empty',s['empty'],'overlap',s['overlap'],'overstretch',s['overall']['over'])
    for name in ('overall','distinct','unseen'):
        g = s[name]
        print(name,g['n'],{k:[v['correct'],v['refused'],v['missed'],v['false_pull']]
                           for k,v in g['scores'].items()},g['agreement'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --register, --predict or --score LOCK')
        score(sys.argv[2])
