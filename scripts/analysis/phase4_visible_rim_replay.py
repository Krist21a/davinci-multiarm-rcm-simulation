"""Verify independent visible-rim reads on every available late WORK frame."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_chain_centring_replay as previous
from phase4_chain_centring_replay import HOME,DATA,ROOT,read,sha,check,emit,lock,exp,parent,SLOTS,SOURCES,chain,old
import phase4_visible_rim as rim
from phase4_continuation_view import capture

ID = 'phase4_visible_rim_v1'
OUT = DATA/ID
BASE = HOME/previous.ID
PIN = '2bd6c6ccdbb8c4a69d8d00054a27747ed09e19d9f5be61f729ee99f73c922b95'


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report==dict(previous.summarize(read(BASE/'scores.json')),
          scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')) and report['chosen']=='registered'
          and read(BASE/'start.json')==previous.registration(),'wrong previous study')
    files = [Path(__file__),*(Path(m.__file__) for m in (previous,rim,rim.sensor,rim.sensor.first,
            rim.work,rim.window,rim.work.chart,chain,parent.replay))]
    return dict(id=ID,parent=PIN,inputs=list(previous.PINS),slots=SLOTS,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Use all captured WORK frames after the second closed return of the last two batches. '
                       'Require unchanged bound outputs. For missing fronts only, require at least 16 of '
                       '18 absent columns on one side and all 18 coherent on the other, measured outer depth '
                       'and a distinct central wall return with unchanged validity, scatter and sample limits. '
                       'Require a closed jaw, an interior point for prefix five, tip and material target within '
                       '0.40 mm of measured pose and frozen target. Deny missing and blank depth. No commands.')


def verify_sources():
    for m in SOURCES:
        parent.replay.verify(m,read(HOME/m.ID/'chain/summary.json')['lock'])


def predict():
    plan = registration()
    verify_sources()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    with patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),rim.channel(*exp.first.archive.constants()) as reader:
        for m in SOURCES:
            files = read(m.OUT/'lock.json')
            for name in SLOTS:
                folder = m.OUT/name
                d = read(folder/'run.json')
                sample = rows[m.ID+'/'+name] = {}
                for cycle in d['cycles'].values():
                    for tag,frame in cycle['images'].items():
                        pixels = old.frame(folder,tag,files[name+'/'+tag+'.npz'])
                        for a in pixels:
                            a.flags.writeable = False
                        reader.reset()
                        fresh = capture(reader,pixels)
                        check(fresh['result']['digest']==d[tag]['digest']==frame['result']['digest'],
                              'changed frame')
                        result = sample[tag] = dict(call=fresh)
                        if frame['result']['bound']:
                            check(frame['result']==fresh['result'],'changed prior optical measurement')
                            continue
                        result['negatives'] = []
                        for idx in (1,2):
                            invalid = list(pixels)
                            invalid[idx] = np.zeros_like(invalid[idx])
                            invalid[idx].flags.writeable = False
                            reader.reset()
                            result['negatives'].append(not capture(reader,tuple(invalid))['result']['bound'])
                        result['wall'] = rim.front(*(rim.window.Window(a) for a in pixels))
    check(plan==registration(),'changed protocol')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==[m.ID+'/'+n for m in SOURCES for n in SLOTS],'missing case')
    observations = [v for case in rows.values() for v in case.values()]
    attempted = [v for v in observations if 'negative' in v]
    good = 0
    for v in attempted:
        check(v['negative']==2 and v['wall_samples']>=24 and v['outer_samples']>=72
              and v['side'] in ('left','right') and 8<=v['rim_px']<=18,'invalid rim evidence')
        good += int(v['prefix']==5 and v['target_mm']<=.40 and v['tip_mm']<=.40)
    return dict(slots=len(rows),frames=len(observations),unchanged=len(observations)-len(attempted),
                attempts=len(attempted),verified=good,negative=2*len(attempted),passed=good==len(attempted)==2,
                new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'unverified inputs')
    verify_sources()
    model = exp.first.reach.constants()[0]
    rows = read(OUT/'predictions.json')
    for key,case in rows.items():
        folder = DATA/key
        d = read(folder/'run.json')
        station = read(folder.parent/'registration.json')['station']
        for tag,item in case.items():
            call = item.pop('call')
            result = call['result']
            item.update(digest=result['digest'],ms=call['ms'])
            if 'negatives' not in item:
                continue
            negatives = item.pop('negatives')
            wall = item.pop('wall')
            row = d[tag]
            check(not row['consumed'] and row['jaws']==[0.,0.] and tag=='third_near'
                  and result['bound'] and result['jaw']=='closed' and result['front_m']==wall['front_m']
                  and result['chart']['state']=='near' and result['landmark']==rim.work.chart.landmark(result['chart']),
                  'unconfirmed recovery')
            R,t = np.asarray(station['cam_R']),np.asarray(station['cam_t'])
            chart = result['chart']
            point = np.asarray(result['landmark']['point_m'])+.0001*np.asarray(chart['v'])
            with np.load(folder/'support.npz',allow_pickle=False) as z:
                xyz = z['nodes'][row['steps']-1]
            actual = .5*(xyz[6,11]+xyz[7,12])
            item.update(negative=sum(negatives),prefix=result['landmark']['prefix'],side=wall['side'],
                wall_samples=wall['wall_samples'],outer_samples=wall['outer_samples'],rim_px=wall['rim_px'],
                target_mm=chain.distance(actual,R@point+t),
                tip_mm=chain.distance(model.pose(np.asarray(row['q']))[:,3],R@np.asarray(chart['tip_m'])+t))
            print(key,item)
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
