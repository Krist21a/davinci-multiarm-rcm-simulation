"""Screen single-view proposals after a camera step. No command or temporal confirmation."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_pair_vision as parent
from phase4_field_pair_vision import ROOT,HOME,DATA,FIELD,trial,SLOTS,METHODS,KEYS,check,read,sha,emit,lock
import phase4_second_live as live
import phase4_next_stroke as path

ID = 'phase4_field_restart_v1'
OUT = DATA/ID
BASE = parent.OUT


def plan(pin):
    cfg = read(BASE/'start.json')
    check(sha(BASE/'lock.json')==pin and read(BASE/'lock.json')==lock(BASE) and
          cfg==parent.plan(cfg['source']),'unbound optical cohort')
    files = [Path(__file__),*(Path(x.__file__) for x in (
        parent,live,live.sensor,live.eyes,live.eyes.work,live.eyes.window,path,path.chart_reader,
        path.stage,path.stage.previous,path.geo,parent.audit.base.framing,sys.modules['phase4_functional_path']))]
    return dict(id=ID,source=pin,physical=cfg['physical'],calibration=live.eyes.work.CALIBRATION,
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        authority=False,qualification=False,independent_trials=0,
        design='Same three WORK conditions on every available image. Isolated standard observer '
        'reset per image with original calibration. No signal from view approval, task history, '
        'kinematics or simulator. Do not pool shots from one instant or different optical poses. '
        'After each single optical return, check the original single-view constraints for a '
        'five-row remote slit with measured camera and immobilized joint readings. Freeze all '
        'refusals and hypothetical closed approaches before material audit. Compare with row five, '
        'alignment and clearance at 16 poses. Count a joint positive only on verified histories '
        'with independently confirmed framing and plan geometry. No two-frame confirmation, '
        'motion, recovery or qualification. Keep missing shots in the denominator.')


def single(result,q,R,t,model,limits):
    """Geometric part of next_stroke.observe only. No synthetic shutter or pair."""
    report = dict(eligible=False)
    try:
        chart,mark = result['chart'],result['landmark']
        check(result['bound'] is True and result['jaw']=='closed','unreadable closed tool')
        check(chart and chart['observed'] and mark and chart['state']=='remote' and
              path.chart_reader.coordinates(chart)[0]=='remote' and mark==path.chart_reader.landmark(chart)
              and not mark['cross_checked'] and type(mark['prefix']) is int and mark['prefix']==5
              and .70<mark['pitch_mm']<1.10,'missing five-row slit')
        q = path.geo.array(q,(6,))
        R,t = path.geo.orthogonal(R),path.geo.array(t,(3,))
        tip = R@path.geo.array(chart['tip_m'],(3,))+t
        report['tip_mm'] = float(path.distance(tip,model.pose(q)[:,3]))
        check(report['tip_mm']<=.40,'tip and encoders disagree')
        u,v = (R@path.geo.array(chart[k],(3,)) for k in ('u','v'))
        path.geo.orthogonal([u,v,np.cross(u,v)])
        target = R@path.geo.array(mark['point_m'],(3,))+t
        front = target-.001*(1.5*mark['pitch_mm']-.10)*v
        report['slit_mm'] = float(path.distance(front,R@path.geo.array(result['front_m'],(3,))+t))
        check(report['slit_mm']<=.15,'inconsistent slit')
        check(.004<(front-tip)@v<.013,'not parked')
        goal,_ = path.stage.previous.approach(model,limits,q,front,u,v)
        margins = path.common_start([dict(q=q,u=u,v=v,front=front)],model,limits,goal,13.)
        check(0.<margins['travel_mm']<13.,'invalid closed travel')
        report.update(eligible=True,goal=goal.tolist(),margins=margins)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        report['reason'] = str(exc)
    return report


def certify(proposal,q,model,front,u,v):
    if not proposal['eligible']:
        return dict(verified=False)
    poses = [model.pose(j) for j in np.linspace(q,proposal['goal'],16)]
    end = bool(path.stage.geometry(model,poses[-1],front,u,v)['ok'])
    aligned = bool(path.stage.alignment(model,poses[-1],front,u,v)['admissible'])
    gap = float(min(path.clearance(model,p,front,v) for p in poses))
    return dict(verified=end and aligned and gap>=.40,geometry=end,aligned=aligned,gap_mm=gap)


def state(n,key,files):
    f = trial.OUT/n/'run.json'
    check(sha(f)==files[n+'/run.json'],'changed sensor record')
    d = read(f)
    at = d[key]['instant']
    park = d['second_park']
    check(at['closed'] and at['parked'] and at['closures']==2 and
          np.allclose(park['jaws'],[0.,0.],atol=1.e-6,rtol=0.) and
          at['tick']>=park['steps'],'invalid parked record')
    R,t = parent.audit.base.framing.projection_context(d,key)[1:]
    return park['q'],R,t,at['tick']


def proposals():
    source = read(BASE/'predictions.json')['rows']
    files = read(trial.OUT/'lock.json')
    model,limits = trial.first.reach.constants()[:2]
    rows = {n:{key:{} for key in source[n]} for n in SLOTS}
    for kind in METHODS:
        channel = live.eyes.work.channel if kind=='native' else live.sensor.channel
        with channel(*trial.first.archive.constants()) as reader:
            for n,seq in rows.items():
                for key,group in seq.items():
                    item = source[n][key][kind]
                    arrays = parent.image(n,key,kind,files)
                    if arrays is None:
                        check(item is None,'lost image')
                        group[kind] = None
                        continue
                    reader.reset()
                    shot = live.eyes.capture(reader,arrays)
                    result = shot['result']
                    check(result['digest']==item['digest'],'changed camera sample')
                    q,R,t,tick = state(n,key,files)
                    group[kind] = dict(shot,proposal=single(result,q,R,t,model,limits),tick=tick)
    return rows


def predict(pin):
    start = plan(pin)
    check(not (FIELD/'scores.json').exists(),'scores already available')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    rows = proposals()
    check(start==plan(pin) and not (FIELD/'scores.json').exists(),'changed or scored source')
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows,reviews,source):
    check(list(rows)==list(reviews)==list(source['rows'])==list(source['reviews'])==list(SLOTS),'missing trial')
    totals = {}
    for kind in METHODS:
        samples = read_ok = eligible = physical = joint = timely = 0
        post = {}
        for n,seq in rows.items():
            post[n] = False
            check(list(seq)==list(reviews[n])==list(source['rows'][n])==list(KEYS[:len(seq)]),'lost shot')
            for key,group in seq.items():
                check(list(group)==list(reviews[n][key])==list(METHODS),'missing view')
                r,ref = group[kind],reviews[n][key][kind]
                raw = source['rows'][n][key][kind]
                if r is None:
                    check(raw is None and ref is None,'unaccounted omission')
                    continue
                m,p = r['result'],r['proposal']
                check(m['digest']==raw['digest'] and r['timely_200_ms']==(0.<=r['ms']<=200.)
                      and r['ms']>=0. and r['tick']>=353,'bad exposure')
                if p['eligible']:
                    check(m['bound'] and m['jaw']=='closed' and m['chart']['state']=='remote'
                          and m['landmark']['prefix']==5 and len(p['goal'])==6
                          and 0.<=p['tip_mm']<=.40 and 0.<=p['slit_mm']<=.15
                          and 0.<p['margins']['travel_mm']<13. and p['margins']['min_clearance_mm']>=.4
                          and ref['verified']==(ref['geometry'] and ref['aligned'] and ref['gap_mm']>=.4),
                          'unsupported plan')
                else:
                    check('reason' in p and 'goal' not in p and ref==dict(verified=False),'unsupported refusal')
                view = source['reviews'][n]
                good = bool(ref['verified'] and view['verified'] and view['shots'][key][kind]['confirmed'])
                samples += 1
                read_ok += m['bound']
                eligible += p['eligible']
                physical += ref['verified']
                joint += good
                timely += r['timely_200_ms']
                if key==KEYS[-1]:
                    post[n] = good
        totals[kind] = dict(samples=samples,missing=len(SLOTS)*len(KEYS)-samples,bound=read_ok,
            proposals=eligible,verified=physical,failed_geometry=eligible-physical,
            joint=joint,reader_200_ms=timely,post=post)
    return dict(results=totals,slots=len(rows),authority=False,qualification=False,
                temporal_confirmations=0,independent_trials=0)


def score(pin):
    def verify():
        start = read(OUT/'start.json')
        s = read(BASE/'summary.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and
              start==plan(start['source']) and not (OUT/'scores.json').exists() and
              s['lock']==start['source'] and sha(BASE/'scores.json')==s['scores'] and
              sha(FIELD/'summary.json')==s['parent'] and
              read(FIELD/'summary.json')['physical']==start['physical'],'different optical cohort')
        return sha(BASE/'summary.json')
    prior = verify()
    source = read(BASE/'scores.json')
    files = read(trial.OUT/'lock.json')
    rows = read(OUT/'predictions.json')['rows']
    replay = proposals()
    model = trial.first.reach.constants()[0]
    reviews = {}
    for n,seq in rows.items():
        group = reviews[n] = {}
        if not seq:
            continue
        f = trial.OUT/n/'support.npz'
        check(sha(f)==files[n+'/support.npz'],'changed geometry')
        with np.load(f,allow_pickle=False) as raw:
            x,u,v = raw['nodes'],raw['u'],raw['v']
        for key,items in seq.items():
            q,_,_,tick = state(n,key,files)
            check(353<=tick<=len(x),'no same-step geometry')
            front = x[tick-1,5,11:13].mean(0)
            entry = group[key] = {}
            for kind,r in items.items():
                again = replay[n][key][kind]
                if r is None:
                    check(again is None,'missed proposal')
                    entry[kind] = None
                    continue
                check(r['tick']==tick and r['result']==again['result'] and
                      r['proposal']==again['proposal'],'unreproducible observation')
                entry[kind] = certify(r['proposal'],q,model,front,u,v)
    summary = summarize(rows,reviews,source)
    check(prior==verify(),'changed evidence')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json'),parent=prior))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply optical seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
