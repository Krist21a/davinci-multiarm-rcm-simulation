"""Passive comparison on previously acquired post-bite images. No control or success authority."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_first_review_v2 as trial
from run_phase4_first_review_v2 import check,read,sha,emit,SLOTS,HOME
import phase4_wide_mouth as mouth
import phase4_wide_scale as scale

ID = 'phase4_first_review_pixels_v1'
OUT = trial.DATA/ID
CAL = HOME/'phase4_wide_scale_v1/calibration.json'
PIN = 'd0060275e021fc86b469ffa6d856a5b786d3a3e2136ca916cf4e099a39c0c94d'
METHODS = dict(fixed=mouth.prior,visible=mouth)
VIEWS = ('arrival','park')


def registration(pin):
    root = trial.OUT
    check(sha(root/'lock.json')==pin and read(root/'lock.json')==trial.seal(),'different raw images')
    sources = read(root/'registration.json')['acquisition_sources'].copy()
    files = [CAL,Path(__file__),Path(trial.__file__)]
    for module in (mouth,mouth.prior,mouth.prior.first,mouth.bridge,scale,scale.origin):
        files.append(Path(module.__file__))
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(sha(CAL)==PIN and sha(trial.SPEC)==trial.PIN and
          all(sha(ROOT/k)==v for k,v in sources.items()),'different sensors')
    return dict(id=ID,source=trial.ID,physical=pin,protocol=trial.PIN,calibration=PIN,sources=sources,
                methods=list(METHODS),slots=SLOTS,views=list(VIEWS),
                scope='Known development data. Original live rejection is never superseded. '
                      'Compare fixed and visible strip centres separately, using unchanged raw wide RGB, '
                      'noisy depth and validity. No image-specific selection or fallback. '
                      'All optical outputs sealed before reading mechanical scores for this diagnostic.',
                gates='For each method require all four original references continuous and four post-bite '
                      'gaps, every background-suppressed control unknown, each isolated reading <=200 ms, '
                      'all exact three-row outcomes matching both calibrated bank estimates within 0.80 mm '
                      'and all contemporaneous WORK and narrow readings within 0.80 mm of each bank. '
                      'Missing or rejected input counts against the total. No new families or permissions.')


def observe(reader,inputs):
    call = reader.read(inputs)
    token = trial.bind.host.optics.fingerprint(inputs)
    check(call['result']['digest']==token,'changed camera packet')
    return call


def measure(reader,inputs):
    observation = observe(reader,inputs)
    rgb,z,mask = inputs
    keep = mask&(z<=.17)
    adverse = observe(reader,(rgb,np.where(keep,z,np.float32(0.)),keep))
    return dict(image=observation,adverse=adverse)


def distance(clean,axis):
    if list(clean)!=list(VIEWS):
        return None
    try:
        return scale.progress(*(clean[k]['image']['result'] for k in VIEWS),axis)
    except (scale.Unreadable,KeyError,TypeError,ValueError):
        return None


def predict(pin):
    plan = registration(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    raw = read(trial.OUT/'lock.json')
    axis = read(CAL)['axis']
    results = {}
    sensor = trial.sensor
    with patch.object(sensor,'OUT',trial.OUT),patch.dict(sensor.packet.VIEWS,trial.camera.VIEWS):
        for title,module in METHODS.items():
            results[title] = {}
            with module.channel() as reader:
                for name in SLOTS:
                    folder = trial.OUT/name
                    check(sha(folder/'run.json')==raw[name+'/run.json'],'unbound optical manifest')
                    log = read(folder/'run.json')
                    clean = {}
                    for key,role in zip(VIEWS,('pair','second'),strict=True):
                        if role not in log:
                            break
                        pair = log[role]
                        check(pair['pose']==[0,4.5,.088],'different review station')
                        data = sensor.load(folder,key,1,'wide',pair['frames'],raw)
                        reader.reset()
                        clean[key] = measure(reader,data)
                    results[title][name] = dict(frames=clean,mm=distance(clean,axis))
    check(plan==registration(pin),'different sources')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(row,reference):
    images = row['frames']
    verdicts = {}
    negative = []
    for key,packets in images.items():
        for k,call in packets.items():
            result = call['result']
            valid = result['bound'] is True and call['late'] is False and 0.<call['ms']<=200.
            if k=='image':
                verdicts[key] = result['surface'] if valid else 'INVALID'
            else:
                negative.append(valid and result['surface']=='UNKNOWN')
    pair = reference['second']
    mm = row['mm']
    verified = bool(reference['bite'] and reference['bite']['passed'] and reference['retraced']==3)
    current = [reference['parked'].get(k,{}).get('mm') for k in ('post','park')]
    current.append(pair['narrow_mm'] if pair else None)
    exact = bool(verified and mm and len(mm)==2 and all(abs(x-3.)<=.8 for x in mm))
    agree = bool(exact and pair and pair['matched'] and pair['narrow']=='BELOW' and pair['prefix']==3
                 and all(reference['parked'][k]['passed'] for k in ('post','park'))
                 and all(v is not None and abs(x-v)<=.8 for v in current for x in mm))
    near = verdicts.get('arrival')=='CONTINUOUS'
    gap = verdicts.get('park')=='GAP'
    return dict(verdicts=verdicts,controls=sum(negative),intact=near,gap=gap,mm=mm,exact=exact,agree=agree,
                others_mm=current,live_accepted=bool(pair and pair['accepted']),
                passed=near and gap and sum(negative)==2 and agree)


def score(pin):
    plan = read(OUT/'start.json')
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and registration(plan['physical'])==plan,'changed predictions')
    summary = read(trial.REPORT/'summary.json')
    check(summary['physical']==plan['physical'] and summary['scores']==sha(trial.REPORT/'scores.json')
          and summary['lock']==sha(trial.REPORT/'lock.json'),'different post-bite trial')
    reference = read(trial.REPORT/'scores.json')
    original = read(trial.OUT/'lock.json')
    reasons = {}
    for n in SLOTS:
        path = trial.OUT/n/'run.json'
        check(sha(path)==original[n+'/run.json'],'changed live readings')
        pair = read(path).get('second',{})
        wide = pair.get('wide',{})
        reasons[n] = dict(action=wide.get('action'),reason=wide.get('reason'),
                          narrow=pair.get('narrow',{}).get('result',{}).get('decision'),
                          accepted=bool(pair.get('accepted')),refusal=pair.get('refusal'))
    results = read(OUT/'predictions.json')
    check(list(results)==list(METHODS) and list(reference)==SLOTS,'different methods or slots')
    scores,stats = {},{}
    for title,method in results.items():
        check(list(method)==SLOTS,'missing condition')
        rows = scores[title] = {n:grade(row,reference[n]) for n,row in method.items()}
        stats[title] = {k:sum(row[k] for row in rows.values()) for k in
                        ('intact','gap','controls','exact','agree','passed')}
        stats[title]['max_ms'] = max((call['ms'] for item in method.values()
                                     for frame in item['frames'].values() for call in frame.values()),default=None)
    emit(OUT/'scores.json',scores)
    report = dict(stats=stats,live=reasons,lock=pin,scores=sha(OUT/'scores.json'),reference=summary['scores'],
                  qualification=False,authority=False,new_families=0)
    emit(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected sealed input')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
