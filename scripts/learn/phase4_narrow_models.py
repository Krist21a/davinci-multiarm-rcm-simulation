"""Narrow ECM development only. Fit two optical vetoes, calibrate, then measure."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_narrow_predict as blind
from phase4_narrow_predict import ROOT,PIN,SHOTS,NAMES,put,read,sha,check,optics
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_narrow_audit as audit

SPEC = ROOT/'config/learn/phase4_narrow_fit_v1.json'
READS = SHOTS[1::2]
GROUP = ('train','calibration','evaluation')


def sources():
    paths = [SPEC,Path(__file__),ROOT/'scripts/task/run_phase4_narrow_cohort.py',
             ROOT/'scripts/learn/phase4_narrow_release.py']
    return {**blind.source_pins(),**audit.pins(),**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}}


def bundle(path,stage):
    obj = read(path)
    check(obj['schedule']==PIN and obj['sources']==sources() and obj['stage']==stage
          and obj.get('ready') and not obj['qualification'] and not obj['online'],'unapproved preceding model')
    return obj


def load_data(pred,labels,split,model=None):
    lock = blind.verified(pred,split,model)
    receipt = read(labels/'audit.json')
    check(receipt['lock']==sha(pred/'lock.json') and receipt['schedule']==PIN and receipt['split']==split
          and receipt['sources']==audit.pins() and list(receipt['files'])==list(lock['files']),
          'unbound scorer')
    rows = []
    for name,pin in receipt['files'].items():
        path = labels/(name+'.json')
        check(sha(path)==pin,'family grade changed')
        i = int(name.split('_')[1])
        seal = audit.check_training(pred,i) if split=='train' else receipt['lock']
        rec = audit.verified_family(labels,pred,split,i,seal)
        p = read(pred/(name+'.json'))
        for k,episode in enumerate(rec['episodes']):
            case = episode['name']
            check(case==NAMES[k] and [v['key'] for v in episode['reviews']]==READS,
                  'wrong episode or exposure order')
            seq = [p[case][key] for key in READS]
            check(all(x['late']==(x['ms']>200.) and x['ms']>=0 and x['ms']==v['ms']
                      for x,v in zip(seq,episode['reviews'],strict=True)),'timing mismatch')
            rows.append(dict(key=name+'/'+case,band=k//2,pair=rec['pairs'][k//2]['matched'],
                             actual=episode['actual'],sequence=seq))
    check(len(rows)==8*len(blind.cohorts()[split]),'incomplete rows')
    return rows,receipt


def ridge(x,y,weights):
    """FP64 Newton optimizer, penalize weights only. All features use pixels."""
    x,y,w = [np.asarray(v,dtype=float) for v in (x,y,weights)]
    check(x.ndim==2 and x.shape[0]==len(y) and y.shape==w.shape==(len(y),)
          and np.isfinite(x).all() and set(y)=={0.,1.} and np.all(w>0)
          and np.isclose(np.sum(w),1.),'bad training matrix')
    a = np.column_stack((x,np.ones(len(x))))
    beta = np.zeros(a.shape[1])
    penalty = np.eye(a.shape[1])*.02
    penalty[-1,-1] = 0.
    for _ in range(32):
        p = 1./(1.+np.exp(-np.clip(a@beta,-40.,40.)))
        grad = a.T@(w*(p-y))+penalty@beta
        hessian = a.T@((w*p*(1.-p))[:,None]*a)+penalty
        beta -= np.linalg.solve(hessian,grad)
    check(np.isfinite(beta).all() and np.max(np.abs(grad))<1e-7,'unstable logistic fit')
    return dict(w=beta[:-1].tolist(),b=float(beta[-1]))


def eligible(seq):
    return (len(seq)==5 and all(not x['late'] and x['optical']['bound'] for x in seq)
            and seq[0]['optical']['wall']=='UNCUT'
            and all(x['optical']['wall']=='FULL' and x['optical']['prefix']==p
                    for x,p in zip(seq[1:4],(3,5,7),strict=True)))


def fit(rows):
    pairs,progress,targets = [],[],[]
    for row in rows:
        for call,n in zip(row['sequence'][1:],(3,5,7,9),strict=True):
            opt = call['optical']
            if (n<9 or row['actual']=='FULL') and opt['bound'] and not call['late'] and opt['mm'] is not None:
                progress.append(opt['mm'])
                targets.append(n)
    check(len(progress)>2 and set(targets)=={3,5,7,9},'insufficient chord data')
    a,b = np.polyfit(progress,targets,1)
    check(.8<=a<=1.2 and abs(b)<=1.,'invalid optical scale')
    for j in range(0,len(rows),2):
        pair = rows[j:j+2]
        check(len(pair)==2 and pair[0]['band']==pair[1]['band'],'broken order')
        if (all(t['pair'] and eligible(t['sequence']) for t in pair)
                and {t['actual'] for t in pair}=={'FULL','PARTIAL'}):
            pairs.extend(pair)
    counts = Counter(t['band'] for t in pairs)
    check(all(counts[k]>=80 for k in range(4)),'too few eligible training pairs')
    y = [float(r['actual']=='PARTIAL') for r in pairs]
    w = [1./(4*counts[r['band']]) for r in pairs]
    models = {}
    for variant in optics.NAMES:
        x = []
        for r in pairs:
            old,now = [c['optical']['features'] for c in r['sequence'][-2:]]
            v = optics.descriptor(now,old,variant)
            check(v is not None,'missing contour')
            x.append(v)
        models[variant] = ridge(x,y,w)
    return dict(models=models,line=[float(a),float(b)],eligible_pairs=[counts[k]//2 for k in range(4)],
                chord_observations=len(targets),ready=True)


def limits(rows,line):
    a,b = line
    residuals = dict(approach=[],distal=[])
    for row in rows:
        for f,n in zip(row['sequence'][1:],(3,5,7,9),strict=True):
            q = f['optical']
            if n==9 and row['actual']!='FULL':
                continue
            if q['bound'] and not f['late'] and q['mm'] is not None:
                residuals['distal' if n==9 else 'approach'].append(abs(a*q['mm']+b-n))
    check(all(residuals.values()),'no valid chord calibration')
    return {k:float(np.ceil((max(v)+.015)*1000)/1000) for k,v in residuals.items()}


def threshold(rows,variant):
    values = {'PARTIAL':[],'FULL':[]}
    for t in rows:
        if t['actual'] in values and eligible(t['sequence']):
            p = t['sequence'][-1]['optical']['probabilities'][variant]
            if p is not None:
                check(0<=p<=1,'nonfinite probability')
                values[t['actual']].append(p)
    check(all(values.values()),'missing calibration class')
    hi,lo = max(values['FULL']),min(values['PARTIAL'])
    return ((lo+hi)*.5 if lo>hi else lo),lo-hi


def classify(row,selection,replay):
    calls = row['sequence']
    valid = True
    answers = []
    for idx,frame in enumerate(calls):
        q = frame['optical']
        if valid and q['bound'] and not frame['late']:
            d = optics.decide(q,selection)
        else:
            d = dict(optics.UNKNOWN)
        if replay:
            check(all(q.get(k)==v for k,v in d.items()),'prediction and offline replay disagree')
        answers.append(d)
        if idx<4:
            valid &= (d['decision']==('UNCUT' if idx==0 else 'BELOW')
                      and q['prefix']==(0,3,5,7)[idx])
    d = answers[-1]
    return dict(key=row['key'],matched=row['pair'],band=row['band'],actual=row['actual'],
                history=valid,head=d['head'],candidate=d['candidate'],terminal=d['decision'],
                bounds_mm=d.get('bounds_mm'),worst_ms=max(c['ms'] for c in calls),
                unknowns=sum(z['decision']=='UNKNOWN' for z in answers),calls=len(calls))


def totals(cases):
    out = {}
    for truth in ('PARTIAL','FULL','OFF_TARGET'):
        group = [x for x in cases if x['actual']==truth]
        out[truth] = dict(n=len(group),head={h:sum(c['head']==h for c in group)
                           for h in ('clean','partial','unknown')},
                          target=sum(c['candidate'] for c in group),
                          abstained=sum(c['terminal']=='UNKNOWN' for c in group))
    return dict(confusion=out,unavailable_history=sum(not c['history'] for c in cases),
                calls=sum(c['calls'] for c in cases),worst_ms=max((c['worst_ms'] for c in cases),default=None))


def validate(rows,selection,n,minimum,replay=False):
    cases = [classify(row,selection,replay) for row in rows]
    bands = []
    for b in range(4):
        group = [x for x in cases if x['band']==b]
        all_cases = totals(group)
        matched = totals([x for x in group if x['matched']])
        half,full = [all_cases['confusion'][k] for k in ('PARTIAL','FULL')]
        ok = (len(group)==2*n and half['n']==full['n']==n and matched['calls']>=20
              and all_cases['unavailable_history']==0 and all_cases['worst_ms']<=200
              and half['head']['clean']==half['target']==0
              and full['head']['clean']>=minimum and full['target']>=minimum)
        bands.append(dict(band=b,all=all_cases,matched=matched,passed=ok))
    return dict(passed=all(r['passed'] for r in bands),bands=bands,cases=cases)


def select(rows,fit):
    line = fit['line']
    radius = limits(rows,line)
    candidates = {}
    order = []
    for i,name in enumerate(optics.NAMES):
        cut,margin = threshold(rows,name)
        choice = dict(variant=name,cutoff=cut,line=line,limits=radius)
        stats = validate(rows,choice,16,13)
        counts = [v['all']['confusion']['FULL']['target'] for v in stats['bands']]
        candidates[name] = dict(selection=choice,margin=margin,summary=stats)
        if stats['passed'] and radius['approach']<1. and radius['distal']<=.25 and 0<cut<1:
            order.append((min(counts),sum(counts),margin,-i,name))
    best = max(order)[-1] if order else None
    return dict(ready=best is not None,models=fit['models'],candidates=candidates,
                selection=candidates[best]['selection'] if best else None)


def run(split,pred,labels,output,model):
    check(read(SPEC)['schedule']==PIN and not output.exists(),'changed design or existing record')
    which = GROUP.index(split)
    check(bool(which)==bool(model),'wrong predecessor')
    parent = None if which==0 else bundle(model,('fit','selected')[which-1])
    rows,receipt = load_data(pred,labels,split,model)
    check(receipt['prior']==({} if not parent else parent['audits']),'foreign physical audit')
    result = dict(stage=('fit','selected','development')[which],schedule=PIN,sources=sources(),
                  audits={**receipt['prior'],split:sha(labels/'audit.json')},
                  parent=sha(model) if model else None,predictions=receipt['lock'],
                  physical=receipt['counts'],qualification=False,online=False,ready=False)
    if not receipt['physical_coverage']:
        result['reason'] = 'inconclusive_physical_coverage'
    elif which==0:
        result.update(fit(rows))
    elif which==1:
        result.update(select(rows,parent))
    else:
        report = validate(rows,parent['selection'],32,26,replay=True)
        result.update(report,ready=report['passed'],selection=parent['selection'])
    put(output,result)
    print(result['stage'],'ready',result['ready'],sha(output))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=GROUP)
    for k in ('pred','labels','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--model',type=Path)
    a=p.parse_args()
    run(a.split,a.pred,a.labels,a.out,a.model)
