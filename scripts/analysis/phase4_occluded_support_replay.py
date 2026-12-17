"""Remeasure the closed-return occlusions. Never infer a new exposure or issue a command."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_visual_chain as exp
import phase4_chain_audit as parent
import phase4_occluded_support as fallback
from phase4_chain_replay import chain,live,tracked,old,lock
from run_phase4_visual_chain import ROOT,HOME,DATA,read,sha,emit,check,SLOTS

ID = 'phase4_occluded_support_v1'
PIN = '2370fb1a9e26308f44d627d79d6f1566d1823eb008177615985071d0e83fc96b'
SOURCE,OUT = HOME/exp.ID/'chain',DATA/ID


def registration():
    summary = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and sha(SOURCE/'scores.json')==summary['scores']
          and sha(SOURCE/'lock.json')==summary['lock'] and sha(SOURCE.parent/'lock.json')==summary['physical']
          and summary['scorer']==sha(Path(parent.__file__)),'wrong input chain')
    modules = (fallback,fallback.primary,live,live.hold,live.source,live.source.review,parent,parent.replay,chain)
    files = [Path(__file__),live.hold.WORKER,*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,slots=SLOTS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Replay every WORK hold observation in order on the original four histories. Only where both '
               'optical flow estimates and the anchored comparison are missing, read current face, contour '
               'and depth on the original pixels. Require at least three widths with both independent '
               'outer tracks, the initial and adjacent references, and direct depth. Retain the 0.12 mm band, '
               '0.15 mm dispersion limit and one-pixel contour agreement. Reject missing depth, shortened '
               'or lengthened spans and altered points. Require all original decisions unchanged except both '
               'missing observations recovered with independent physical support. Inspect the current optical '
               'chart separately. No additional movement, timing credit, authority or qualification.')


def negatives(event,shot):
    count = 0
    for variant in ('missing','short','long','shift'):
        bad = deepcopy(shot)
        a = np.asarray(bad['facts']['xyz'])
        if variant=='missing':
            a[:,2] = 0.
        elif variant=='shift':
            for point in bad['points']:
                if point:
                    point[0] += 3.
        else:
            good = (a[:,0,2]>0)&(a[:,2,2]>0)
            offset = a[good,2]-a[good,0]
            a[good,2] += (.0007 if variant=='long' else -.0007)*offset/np.linalg.norm(offset,axis=1)[:,None]
        bad['facts']['xyz'] = a.tolist()
        try:
            failed = not fallback.verify(event,bad)['accepted']
        except ValueError:
            failed = True
        count += int(failed)
    return count


def run_slot(folder,files,ask,eye):
    d = read(folder/'run.json')
    ordered = list(d['hold'])+[k for cycle in d['cycles'].values() for k in cycle['hold']]
    output,frames = {},{}
    reference = None
    for tag in ordered:
        arrays = old.frame(folder,tag,files[folder.name+'/'+tag+'.npz'])
        for a in arrays:
            a.flags.writeable = False
        if tag in d['hold']:
            previous = fallback.primary.REFERENCES.get(tag)
            original = d['hold'][tag]
        else:
            n,i = next((n,chain.tags(n).index(tag)) for n in (2,3) if tag in chain.tags(n))
            previous = chain.adjacent(n,i)
            original = d['cycles'][str(n)]['hold'][tag]
        reference,current,event = fallback.read(ask,reference,frames.get(previous),arrays,previous is not None)
        frames[tag] = current
        check(event['ids']==original['ids'] and event.get('adjacent')==original.get('adjacent')
              and event.get('initial_reply')==original.get('initial_reply'),'changed base observations')
        result = output[tag] = dict(timing=event['timing'],ids=event['ids'],candidate='supplement' in event)
        if not result['candidate']:
            check(event['reply']==original['reply'] and event['timing']['functional']==original['timing']['functional'],
                  'changed existing verdict')
            continue
        check(fallback.missing(original),'attempt to override measured veto')
        eye.reset()
        chart = live.eyes.capture(eye,arrays)
        check(chart['result']['digest']==d[tag]['digest'],'different chart image')
        shot = event['supplement']['direct']
        result.update(extra=event['supplement'],chart=chart,negative=negatives(original,shot))
    return output


def predict():
    plan = registration()
    parent.replay.verify(exp,read(SOURCE/'summary.json')['lock'])
    files = read(exp.OUT/'lock.json')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    with patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),live.instruments() as (ask,eye):
        rows = {k:run_slot(exp.OUT/k,files,ask,eye) for k in SLOTS}
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    baseline = read(SOURCE/'scores.json')
    check(list(rows)==SLOTS,'missing trial')
    seen,changed = 0,[]
    for key,item in rows.items():
        check(list(item)==list(baseline[key]['hold']),'changed schedule')
        for tag,row in item.items():
            prior = baseline[key]['hold'][tag]
            check(row['ids']==prior['ids'] and row['timing']==live.clock.assess(
                row['timing']['functional'],row['timing']['ms']),'wrong image or clock')
            if row['candidate']:
                check(not prior['functional'] and prior['action']=='missing'
                      and row['accepted']==row['timing']['functional'] and row['negative']==4,
                      'overridden evidence or missing negatives')
                changed.append(row)
            else:
                check(prior['verified'] and row['timing']['functional'],'unexpected unchanged failure')
            seen += 1
    verified = sum(x['verified'] for x in changed)
    return dict(slots=len(rows),images=seen,unchanged=seen-len(changed),attempts=len(changed),
                recovered=verified,negatives=sum(x['negative'] for x in changed),
                eligible=sum(x['chart_ready'] for x in changed),passed=seen==68 and len(changed)==verified==2,
                new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed prediction')
    parent.replay.verify(exp,read(SOURCE/'summary.json')['lock'])
    rows = read(OUT/'predictions.json')
    for name,events in rows.items():
        folder = exp.OUT/name
        d = read(folder/'run.json')
        for tag,item in events.items():
            if not item['candidate']:
                continue
            shot = item.pop('extra')
            current = d['cycles']['2']['hold'][tag]
            check(shot==fallback.verify(current,shot['direct']),'different supplement')
            info = item.pop('chart')['result']
            row = d[tag]
            with np.load(folder/'support.npz',allow_pickle=False) as archive:
                nodes = archive['nodes']
            metrics = {k:x['measurement'] for k,x in shot['spans'].items()}
            metrics.update(cross=shot['cross'],independent=shot['independent'])
            grades = {}
            for k,width in metrics.items():
                idx = d['staged_confirm']['steps']-1 if k=='previous' else 143
                grades[k] = live.source.review.grade(width,nodes[idx],nodes[row['steps']-1])
            ready = bool(info['jaw']=='closed' and info['bound'] and info['landmark']
                         and info['landmark']['prefix']==5 and info['chart']['state']=='near')
            verified = bool(shot['accepted'] and all(g and g['agrees'] for g in grades.values()))
            item.update(accepted=shot['accepted'],metrics=metrics,grades=grades,verified=verified,chart_ready=ready)
            print(name,tag,verified,ready,[(k,v['action'],v['e_out_mm']) for k,v in metrics.items()])
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
