"""Independent post-bite replay of a material offset learned on the training edge."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_stock_axis as fit
import phase4_continuation_edge as eye
from phase4_stock_axis import ROOT,HOME,DATA,check,sha,read,emit,vision,previous
from phase4_second_landmark import NAMES,MISSING,TAGS,image,archive,history,recent

ID = 'phase4_second_edge_v1'
OUT = DATA/ID
BASE = HOME/fit.ID
PIN = '60fcb61c3956f4b3fee0c634244c9d00debe20f6a3064a8fe11008e30426585d'
ORIGINAL = previous.target


def registration():
    summary = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==fit.registration()
          and summary==dict(fit.summarize(read(BASE/'scores.json')),scores=sha(BASE/'scores.json'),
                            start=sha(BASE/'start.json')) and summary['rows']==[5,7,9],
          'changed training')
    files = [Path(__file__),Path(fit.__file__),Path(vision.__file__),Path(eye.__file__),Path(previous.__file__)]
    for k in ('summary','scores','start'):
        file = BASE/(k+'.json')
        check(sha(file)==sha(fit.OUT/file.name),'changed archive')
        files.append(file)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Repeat exactly the same 92 single images and retain the 6 interruptions. '
                       'Preserve each previous chart, landmark and closed blade observation exactly. '
                       'Only on detected prefix three, form the next diagonal by transforming the '
                       'station-five training vector with the measured stock edge and surface axes. '
                       'Veto when the optical chart is missing or differs by more than 0.40 mm. '
                       'Keep the original two-frame 0.05 mm repeatability and strict sub-0.05 mm '
                       'material midpoint requirement, plus both optical reviews and HOLD. Measure '
                       'the time for deriving the extra estimate in the same call. No motion, '
                       'qualification, training on review data or replacements.')


def estimate(item,offset):
    original = ORIGINAL(item)
    stock = item.get('stock')
    if original is None or stock is None:
        return None
    point = vision.diagonal(np.asarray(stock['origin']),np.asarray(stock['axes']),offset)
    if np.linalg.norm(point-original)>.0004:
        return None
    return point.tolist()


def offsets():
    check(sha(BASE/'summary.json')==PIN,'changed model')
    return np.asarray(read(BASE/'summary.json')['offset_mm'][0])


def measure(reader,arrays,offset):
    from time import perf_counter_ns
    start = perf_counter_ns()
    item = eye.capture(reader,arrays)['result']
    item['estimate'] = estimate(item,offset)
    ms = (perf_counter_ns()-start)*1.e-6
    return dict(result=item,ms=ms,timely_200_ms=ms<=200.)


def smoke():
    registration()
    dims = eye.window.SHAPE
    inputs = np.zeros((*dims,3),np.uint8),np.zeros(dims,np.float32),np.zeros(dims,bool)
    for a in inputs:
        a.flags.writeable = False
    with eye.channel(*archive.constants()) as reader:
        reader.reset()
        out = measure(reader,inputs,offsets())
        check(out['result']['landmark'] is None and not out['result']['bound'],'blank target')
    print('verified',ID,flush=True)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    offset = offsets()
    records = {}
    with eye.channel(*archive.constants()) as reader:
        for name in NAMES:
            row = records[name] = {}
            if name in MISSING:
                continue
            for tag in TAGS:
                # Reset before every frame, even after a refusal. Never re-read an exposure.
                reader.reset()
                row[tag] = measure(reader,image(name,tag),offset)
    check(plan==registration(),'changed setup')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def target(item):
    return None if item['estimate'] is None else np.asarray(item['estimate'])


def summarize(rows):
    report = previous.summarize(rows)
    baseline = read(HOME/previous.ID/'scores.json')
    for name,row in rows.items():
        if row:
            original = baseline[name]
            check(all(row[t]['digest']==original[t]['digest'] for t in TAGS)
                  and all(row[k]==original[k] for k in ('first','reviewed','support')),'different case')
    return report


def compare(item,old,offset):
    clean = {k:v for k,v in item.items() if k not in ('stock','estimate')}
    check(clean==old and estimate(item,offset)==item['estimate'],'changed chart or transform')


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    observed = read(HOME/history.ID/'scores.json')
    earlier = read(previous.OUT/'predictions.json')
    offset = offsets()
    for name in NAMES:
        check(list(predictions[name])==list(earlier[name]),'different frames')
        for key,event in predictions[name].items():
            compare(event['result'],earlier[name][key]['result'],offset)
    inputs = {}
    for study in (recent.trial,recent):
        folder = HOME/study.ID
        check(sha(folder/'scores.json')==read(folder/'summary.json')['scores'],'different HOLD history')
        inputs.update(read(folder/'scores.json'))
    check(list(predictions)==list(observed)==list(inputs)==NAMES,'unbound results')
    with patch.object(previous,'target',target):
        rows = {n:previous.one(n,predictions[n],observed[n],inputs[n]) for n in NAMES}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        smoke()
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
