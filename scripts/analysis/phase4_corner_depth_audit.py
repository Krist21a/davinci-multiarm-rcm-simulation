"""Compare contour and depth sensitivity on actual parked, unmarked recovery images."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_corner_depth as eye
from phase4_span_partition import HOME,DATA,ROOT,read,sha,check,emit,lock,trial,SLOTS
from phase4_narrow_observer import fingerprint
from phase4_post_hold import action

ID = 'phase4_corner_depth_v1'
OUT = DATA/ID
TARGET = trial.ID
PINS = {'phase4_bank_challenge_v1': ['field', 'b4f424e0fb9252e8530c61c2a96fe8000a3258f4b24d081415fbf142ebe63bdf'],
        'phase4_bank_stress_v1': ['field', 'f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921'],
        'phase4_peak_return_v1': ['field', '1a589d5f42426a706236a786499f9d3e1e9b36e617708a1a01307246d01a959d'],
        'phase4_split_view_v1': ['field', 'b77b1acdfc2e33e2e6208b1f00b2b8ff46050c500950ad5f1a60b2a20b86bc6b'],
        'phase4_support_crossover_v1': ['field', 'dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539'],
        'phase4_split_recovery_v1': ['recovery', '68c0a8acfdf1b66763aacb0cc12046125705d93bbe7d6b8d58367b6daa4912d8'],
        'phase4_relax_exchange_v1': ['recovery', '9739d67e4c428486544e7a755965760a065cba7f706bf6364532c0476f3c23ea'],
        'phase4_rim_return_v1': ['recovery', '5a1d96911d6075d0dad216b81623fc2e89e5cadca7d74967caf4d397f3f01f34']}
LABELS = ('would_pull','in_band','overstretch_veto')
METHODS = ('hd','transverse','recorded',*eye.METHODS,'calibrated')


def plan():
    sources = [Path(__file__),Path(eye.__file__),Path(eye.original.__file__),Path(eye.local.__file__),
               ROOT/'scripts/vision/phase4_transverse_channel.py',ROOT/'scripts/learn/s1b_planes_v4.py',
               ROOT/'scripts/analysis/phase4_post_hold.py',ROOT/'scripts/vision/phase4_narrow_observer.py']
    for name,(tag,pin) in PINS.items():
        p,q = HOME/name/tag,DATA/name/tag
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(q/'summary.json') and
              sha(p/'lock.json')==s['lock']==sha(q/'lock.json') and lock(q)==read(p/'lock.json') and
              sha(p.parent/'lock.json')==s['physical']==sha(q.parent/'lock.json'),'changed cohort')
    return dict(id=ID,pins=PINS,slots=list(SLOTS),methods=list(METHODS),target=TARGET,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                heights=list(eye.HEIGHTS),radii=list(eye.RADII),authority=False,qualification=False,
                independent_trials=0,design='Retrospective shadow test after seeing the failures. '
                'Read all 138 archived recovery pairs in eight cohorts, including incomplete and '
                'repeated histories. Require reproduction of the original transverse points. Cross '
                'a four-line median and eight- or twelve-line tip fits with three native depth radii. '
                'Keep the same inner rays and both axes. Compare each factor, the joint grid and '
                'adding 3D length. Require three shared valid rows, original MAD, jaw and transverse '
                'guard, 0.15 mm spread and identical 0.12 mm labels throughout. Preserve all '
                'old vetoes online. Freeze optical results before material scoring. Grade against '
                'all four left rows and matched rows separately. Report false quiet, wrong pulls, '
                'missed widening, missing and unique evidence. For a sensitivity control, expand '
                'joint ranges by the largest residual outside the envelope in other historical '
                'batches, excluding the target batch, held group, shared image pairs and identical '
                'material states. This is a retrospective coverage check only. Require both target '
                'conflicts resolved, all correct prior decisions retained, no incorrect labels and '
                'at least one correct response in each physical class to justify a fresh shadow '
                'trial. Never issue a command, change a threshold or claim validation.')


def frame(folder,manifest,key):
    path = folder/(key+'.npz')
    check(sha(path)==manifest[folder.name+'/'+path.name],'changed pixels')
    with np.load(path,allow_pickle=False) as z:
        check(z.files==['rgb','depth','valid'],'non-optical input')
        a,b,c = (z[k] for k in z.files)
    check(b.shape==(1088,1152) and np.array_equal(b>0.,c) and np.isfinite(b).all(),'bad depth')
    return (a,b),fingerprint((a,b,c))


def optical(folder,manifest,series):
    check(list(series)==['recovery_'+str(i) for i in range(len(series))],'missing image pair')
    ref,first = frame(folder,manifest,'arrival')
    seq = []
    for k,event in series.items():
        now,last = frame(folder,manifest,k)
        reply = event['reply']
        current = reply['current']
        old,t = current['baseline'],current['transverse']
        check(t['ids']==[first,last] and first!=last,'changed pair')
        pred = eye.evaluate(ref,now,reply['facts']['xyz'],old['facts']['xyz'],t['u'],t['chord'],t['result'])
        def label(m):
            return m['action'] if m['usable'] else 'unknown'
        m = t['result']['guarded']
        seq.append(dict(images=t['ids'],hd=label(old['measurement']),transverse=label(m),
                        recorded=label(current['measurement']),prediction=pred))
    return seq


def predict(cfg):
    rows = {}
    for name,(tag,_) in PINS.items():
        folder = DATA/name
        manifest = read(HOME/name/'lock.json')
        source = read(folder/tag/'predictions.json')
        check(list(source)==list(SLOTS),'different slots')
        rows[name] = {k:optical(folder/k,manifest,v['hd' if tag=='field' else 'support'])
                      for k,v in source.items()}
        print(name,sum(map(len,rows[name].values())),flush=True)
    check(plan()==cfg and sum(len(r) for b in rows.values() for r in b.values())==138,'different series')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def reference(mm,rows):
    if len(rows)<3:
        return None
    vals = np.array(mm,float)[np.array(rows)-4]
    value = float(np.median(vals))
    return dict(mm=value,label=action(value,float(np.median(abs(vals-value)))))


def join(raw):
    records = []
    for group,(tag,pin) in PINS.items():
        root = HOME/group
        check(sha(root/tag/'summary.json')==pin and
              sha(root/tag/'scores.json')==read(root/tag/'summary.json')['scores'],'changed witness')
        parent = read(root/tag/'scores.json')
        manifest = read(root/'lock.json')
        for slot,series in raw[group].items():
            key = slot+'/support.npz'
            p = DATA/group/key
            check(sha(p)==manifest[key],'changed history')
            with np.load(p,allow_pickle=False) as z:
                nodes = z['nodes']
            check(sha(p)==manifest[key] and nodes.shape[1:]==(14,24,3),'incomplete support')
            def width(x):
                return 1000.*np.linalg.norm(x[4:8,1]-x[4:8,14],axis=1)
            audit = parent[slot][tag]
            shots = audit['hd' if tag=='field' else 'shots']
            for item,s in zip(series,shots,strict=True):
                tick = s['tick']
                base = s['measures'] if tag=='field' else s
                check(144<tick<=len(nodes) and (tag!='field' or s['digest']==item['images'][1]) and
                      all(item[k]==(base[k]['action'] if base[k]['usable'] else 'unknown')
                          for k in ('hd','transverse')),'different readback')
                x,y = nodes[143],nodes[tick-1]
                diff = (width(x)-width(y)).tolist()
                geometry = sha256(np.stack((x,y)).tobytes()).hexdigest()
                pred = item['prediction']
                check(not pred['authority'] and pred['methods']=={k:eye.envelope(pred['cases'],k)
                      for k in eye.METHODS},'changed visual evidence')
                records.append(dict(group=group,slot=slot,tick=tick,geometry=geometry,delta_mm=diff,
                                    **{k:v for k,v in item.items() if k!='prediction'},methods=pred['methods']))
    return records


def fit(records,group):
    held = [x for x in records if x['group']==group]
    images = {tuple(x['images']) for x in held}
    states = {x['geometry'] for x in held}
    errors = {}
    for x in records:
        a = x['methods']['joint']
        if (x['group'] in (group,TARGET) or tuple(x['images']) in images or
                x['geometry'] in states or a['bounds'] is None):
            continue
        lo,hi = a['bounds']
        value = reference(x['delta_mm'],[4,5,6,7])['mm']
        e = errors.setdefault(x['geometry'],0.)
        errors[x['geometry']] = max(e,0.,lo-value,value-hi)
    return dict(n=len(errors),radius=max(errors.values(),default=None))


def decide(x,method,radius):
    if method in METHODS[:3]:
        return x[method],None
    d = x['methods']['joint' if method=='calibrated' else method]
    common = reference(x['delta_mm'],d['rows'])
    if d['label']=='unknown' or d['label']!=x['transverse']:
        return 'unknown',common
    if method=='calibrated':
        a,b = d['bounds']
        if radius is None or eye.original.action(a-radius)!=eye.original.action(b+radius):
            return 'unknown',common
    return d['label'],common


def summarize(records):
    check(len(records)==138 and list(dict.fromkeys(x['group'] for x in records))==list(PINS)
          and all(list(dict.fromkeys(x['slot'] for x in records if x['group']==n))==list(SLOTS)
                  for n in PINS),'incomplete archive')
    calibration = {group:fit(records,group) for group in PINS}
    results = {}
    for method in METHODS:
        counts = {k:dict(total=0,correct=0,unknown=0) for k in LABELS}
        accepted,wrong = set(),set()
        losses = errors = quiet = pull = missed = disagreements = 0
        targets = []
        for x in records:
            value = reference(x['delta_mm'],[4,5,6,7])
            truth = value['label']
            vote,common = decide(x,method,calibration[x['group']]['radius'])
            check(truth in LABELS and vote in (*LABELS,'unknown'),'unexpected class')
            c = counts[truth]
            c['total'] += 1
            c['correct'] += vote==truth
            c['unknown'] += vote=='unknown'
            losses += x['recorded']==truth and vote!=truth
            if vote!='unknown':
                accepted.add(x['geometry'])
                if common and vote!=common['label']:
                    disagreements += 1
                if vote!=truth:
                    errors += 1
                    wrong.add(x['geometry'])
                    quiet += vote=='in_band'
                    pull += vote=='would_pull'
                    missed += truth=='overstretch_veto'
            if x['group']==TARGET and x['hd']!='unknown' and x['hd']!=x['transverse']:
                targets.append(dict(slot=x['slot'],tick=x['tick'],vote=vote,truth=truth,mm=value['mm']))
        ok = bool(method in (*eye.METHODS,'calibrated') and not (losses or errors or disagreements)
                  and len(targets)==2 and all(t['vote']==t['truth'] for t in targets)
                  and all(v['correct'] for v in counts.values()))
        results[method] = dict(classes=counts,correct=sum(q['correct'] for q in counts.values()),
                               unknown=sum(q['unknown'] for q in counts.values()),errors=errors,
                               unique_read=len(accepted),unique_wrong=len(wrong),lost_correct=losses,
                               false_quiet=quiet,wrong_pull=pull,missed_overstretch=missed,
                               matched_row_errors=disagreements,targets=targets,eligible=ok)
    return dict(total=len(records),groups=len(PINS),unique_images=len({tuple(x['images']) for x in records}),
                unique_material=len({x['geometry'] for x in records}),calibration=calibration,results=results,
                candidates=[k for k,v in results.items() if v['eligible']],authority=False,
                qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    records = join(read(OUT/'predictions.json'))
    summary = summarize(records)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'inputs changed')
    emit(OUT/'scores.json',dict(records=records))
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
