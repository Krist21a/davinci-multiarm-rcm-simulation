"""Offline native-pixel comparison using only the previously opened training images."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import phase4_medial_precision as old
from phase4_medial_precision import ROOT, HOME, PLAN, BANDS, SHOTS, read, sha, check, put, pilot
import phase4_native_pixels as native
from phase4_plain_read import Unreadable

SPEC = ROOT/'config/learn/phase4_native_pixels_v1.json'
PREVIOUS = ROOT/'validation/task/phase4_medial_precision_v1/report.json'
METHODS = ('frozen', *native.VARIANTS)


def diagnostic(current,base,first):
    """Keep numerical differences on rejected frames separate from valid readings."""
    lengths = [b['length_mm'] for b in current['banks']]
    row = dict(length_mm=lengths,bound=False)
    if not first:
        if base is None:
            return dict(row,reason='no usable reference')
        prior = [b['length_mm'] for b in base['banks']]
        raw = [13*(1-x/y) for x,y in zip(lengths,prior,strict=True)]
        row.update(left_right_mm=raw,difference_mm=raw[0]-raw[1])
    try:
        native.progress(current,base)
        row.update(bound=True)
    except Unreadable:
        if abs(lengths[0]-lengths[1])>.45:
            row.update(reason='length disagreement')
        elif abs(row.get('difference_mm',0))>.45:
            row.update(reason='progress disagreement')
        else:
            row.update(reason='reference, registration or progress')
    return row


def compare(arrays,refs,first,pixels):
    try:
        axis,regions = native.regions(*arrays)
    except (Unreadable,np.linalg.LinAlgError):
        return {m:dict(bound=False,reason='surface support') for m in native.VARIANTS}
    left,right = [r['ids'] for r in regions]
    n = len(left)+len(right)
    repeated = n-len(np.unique(left))-len(np.unique(right))
    shared = len(np.intersect1d(left,right))
    pixels['regions'] += 1
    pixels['samples'] += n
    pixels['within_duplicate'] += repeated
    pixels['shared'] += shared
    check(repeated==shared==0,'native depth reuse')
    result = {}
    for m in native.VARIANTS:
        try:
            current = native.measure(axis,regions,m)
        except (Unreadable,np.linalg.LinAlgError):
            result[m] = dict(bound=False,reason='surface fit')
            continue
        result[m] = diagnostic(current,refs.get(m),first)
        if first and result[m]['bound']:
            refs[m] = current
    return result


def group(folder,jobs,lock,audit,bg,pixels):
    name = folder.name
    pred = folder.parent/'pred'/(name+'.json')
    score = folder.parent/'audit'/(name+'.json')
    check(sha(pred)==lock and sha(score)==audit,'unbound grade')
    grades,entries = read(score),read(pred)
    camera = folder/'camera.zip'
    check(sha(folder/'acquired.json')==grades['acquired']
          and sha(camera)==read(folder/'acquired.json')['camera']
          and len(grades['pairs'])==4 and all(t['matched'] for t in grades['pairs'])
          and list(entries)==list(jobs) and len(jobs)==8,'wrong contrast')
    with ZipFile(camera) as archive:
        for (slot,job),e in zip(jobs.items(),grades['episodes'],strict=True):
            check(e['name']==slot and e['actual'] in ('FULL','PARTIAL')
                  and e['band_m']==job['band'],'wrong physical grade')
            dec = pilot.delta.Sequence(bg,job['seed'])
            records,refs = {},{}
            for frame in pilot.delta.SHOTS:
                key = frame[:-4]
                call = entries[slot][key]
                data = dec.decode(archive.read(slot+'/'+frame),frame,call['sha256'])
                if key not in SHOTS:
                    continue
                prior = call['optical']
                check(pilot.delta.digest(data)==prior['digest'],'changed exposure')
                now = compare(data,refs,key==SHOTS[0],pixels)
                stats = old.image_stats(data,.5)
                stats['bound'] = prior['bound']
                if key!=SHOTS[0]:
                    stats.update(old.propagate(records[SHOTS[0]]['frozen'],stats))
                    if stats['bound']:
                        check(np.allclose(stats['left_right_mm'],prior['banks_mm'],atol=1e-9,rtol=0),
                              'changed frozen readout')
                records[key] = dict(now,frozen=stats)
            check(list(records)==SHOTS,'incomplete exposure history')
            yield dict(key=name+'/'+slot,actual=e['actual'],guide=BANDS.index(e['band_m']),records=records)


def series(x):
    return old.describe(x) if x else dict(n=0)


def coverage(items):
    return dict(n=len(items),available=sum(int(r['bound']) for r in items))


def terminal(items):
    delta = [r['difference_mm'] for r in items if 'difference_mm' in r]
    return dict(**coverage(items),raw_signed_mm=series(delta),raw_abs_mm=series(list(map(abs,delta))),
                raw_mean_length_mm=series([np.mean(r['length_mm']) for r in items if 'length_mm' in r]),
                raw_progress_mm=series([np.mean(r['left_right_mm']) for r in items if 'left_right_mm' in r]))


def summary(rows,method):
    shots = {k:coverage([r['records'][k][method] for r in rows]) for k in SHOTS}
    bands = [dict(guide_m=guide,**{label:terminal([r['records'][SHOTS[-1]][method] for r in rows
             if r['actual']==label and r['guide']==j]) for label in ('PARTIAL','FULL')})
             for j,guide in enumerate(BANDS)]
    matched = {}
    for shot in SHOTS[1:-1]:
        differences = []
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            check(a['guide']==b['guide'] and {a['actual'],b['actual']}=={'PARTIAL','FULL'}
                  and a['key'].split('/')[0]==b['key'].split('/')[0],'wrong pair')
            x,y = (r['records'][shot] for r in (a,b))
            check(x['frozen']['color']==y['frozen']['color'],'changed paired image')
            if x[method]['bound'] and y[method]['bound']:
                differences.append((x[method]['difference_mm']-y[method]['difference_mm'])/np.sqrt(2.))
        matched[shot] = dict(pairs=len(rows)//2,per_exposure_mm=series(differences))
    return dict(shots=shots,matched=matched,bands=bands)


def refusal_log(rows):
    keep = ('bound','length_mm','difference_mm','left_right_mm','reason')
    return [dict(key=r['key'],shot=k,actual=r['actual'],guide_m=BANDS[r['guide']],
                 methods={m:{n:s[n] for n in keep if n in s} for m,s in record.items()})
            for r in rows for k,record in r['records'].items() if any(not s['bound'] for s in record.values())]


def run(root,out):
    check(not out.exists(),'report exists')
    conf = read(SPEC)
    before = read(PREVIOUS)
    folder = root/'train'
    proof = read(folder/'summary.json')
    check(sha(PREVIOUS)==conf['previous_diagnosis'] and sha(Path(old.__file__))==before['source']
          and sha(old.SPEC)==before['spec'] and sha(folder/'summary.json')==sha(HOME/'train-summary.json')
          ==conf['training']==before['training'] and sha(PLAN)==proof['schedule']==conf['plan']
          and sha(folder/'audit/audit.json')==proof['scoring']
          and sha(folder/'pred/lock.json')==proof['predictions']
          and all(sha(ROOT/p)==h for p,h in read(PLAN)['sources'].items()),'wrong source')
    lock = read(folder/'pred/lock.json')['files']
    audit = read(folder/'audit/audit.json')['files']
    entries = pilot.inventory(read(PLAN),'train')
    check(list(entries)==list(lock)==list(audit) and len(entries)==48,'not training')
    bg = pilot.delta.dictionary(root/'dictionary')
    rows = []
    pixels = dict(regions=0,samples=0,within_duplicate=0,shared=0)
    for name,entry in entries.items():
        rows.extend(group(folder/name,entry['jobs'],lock[name],audit[name],bg,pixels))
        print('checked',name,pixels['regions'],flush=True)
    check(len(rows)==384,'incomplete training images')
    replica = old.summarize([dict(r,records={k:v['frozen'] for k,v in r['records'].items()}) for r in rows])
    check(all(v==before[k] for k,v in replica.items()),'frozen diagnostic drift')
    doc = dict(spec=sha(SPEC),source=sha(Path(__file__)),sensor=sha(Path(native.__file__)),
               previous=sha(PREVIOUS),training=sha(folder/'summary.json'),posthoc=True,
               qualification=False,online=False,episodes=len(rows),reviews=len(rows)*len(SHOTS),
               native_pixels=pixels,methods={m:summary(rows,m) for m in METHODS},refusals=refusal_log(rows))
    put(out,doc)
    print('native comparison',sha(out),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.root,args.out)
