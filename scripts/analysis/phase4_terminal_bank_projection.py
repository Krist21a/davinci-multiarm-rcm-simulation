"""Exercise two genuine projections from one frozen neural decode and one physical aperture."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_terminal_bank_scale as prior
from phase4_terminal_bank_scale import (ROOT,HOME,DATA,TRIALS,read,sha,emit,check,lock,fields,paired,SLOTS,old)
import phase4_bank_projection_worker as worker
from phase4_bank_projection_worker import projection

ID = 'phase4_terminal_bank_projection_v1'
OUT = DATA/ID
SOURCE = HOME/prior.ID
PIN = 'fc9953655331354b3357382e97cbfd91ab07128704eb45888d5370132f9cdbc5'
exp = fields.exp


def plan():
    report = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and report['scores']==sha(SOURCE/'scores.json')
          and report['lock']==sha(SOURCE/'lock.json') and read(SOURCE/'start.json')==prior.plan()
          and report['eligible']==['span','local'] and projection.CAL==prior.calibrate()['span']
          and read(SOURCE/'lock.json')==lock(prior.OUT),'unbound calibration')
    files = [Path(__file__),Path(worker.__file__),Path(projection.__file__),SOURCE/'summary.json',
             SOURCE/'scores.json',*(ROOT/'scripts/learn'/f for f in ('s2u3b1_slit_reader_v5_1.py',
             's2u3b1_scale.py','s2u3b_uncertainty_conformal_v5.py','phase4_endpoint_wall_worker.py',
             'phase4_bank_frontier_worker.py','phase4_vertical_tie_worker.py','phase4_distal_review_worker.py'))]
    return dict(id=ID,parent=PIN,mode='span',trials=TRIALS,slots=SLOTS,
        sources={**prior.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Development after examining four full and one incomplete projection. Choose all '
               'nonterminal pairs for lower worst leave-one-out error and lower partial maximum. '
               'Replay every prior evaluation shutter through the isolated detector. Add every '
               'available preceding seven-row wide camera visit as a negative control. Use one '
               'unchanged decode. Require original supported aperture, original fixed-face TARGET, '
               'supported distal stations 8 and 10, displacement along the measured normal from '
               'half a pixel into the face to one pixel into the wall, reprojected certified TARGET '
               'and overlapping original and updated wide intervals. Apply the frozen head again, '
               'including its original quantile and width limits. Require both banks and all folds '
               'inside the resulting interval. Freeze before checking independent narrow agreement '
               'and damage. Require all full intervals to cover 9, all 28 resumed pairs to agree, '
               'no incomplete or earlier target. These old frames are not new control trials. '
               'Existing calibration does not establish new-scene statistical coverage.')


def packets():
    yield from prior.packets()
    for name in TRIALS:
        with patch.object(exp.sensor,'OUT',DATA/name),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
            for slot in SLOTS:
                folder,files,d,_ = fields.load_slot(name,slot)
                if 'fourth' not in d:
                    continue
                def load(tag,role,index):
                    return exp.sensor.load(folder,role,index,'wide',d[tag]['frames'],files)[:2]
                pair = [load('pair','arrival',1),load('fourth','park',3)]
                check(paired.host.optics.fingerprint(pair[1])==d['fourth']['wide_hash'],'wrong earlier image')
                yield name+'/'+slot+'/earlier',pair


def predict():
    info = plan()
    rows = {}
    sensor = fields.prior.base.trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for key,pair in packets():
            digests = list(map(paired.host.optics.fingerprint,pair))
            data = ask(fields.WINDOW.FOCAL,pair)['after']
            check(digests==list(map(paired.host.optics.fingerprint,pair)) and key not in rows
                  and data['event']['setting']==[.85,.2],'changed image or duplicate')
            rows[key] = dict(digests=digests,proof=data['proof'])
            if len(rows)%10==0:
                print('sealed inputs processed',len(rows),flush=True)
    check(info==plan(),'different inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def inside(proof):
    if not proof.get('accepted'):
        return False
    old,new,obs = (proof[k] for k in ('original','revised','measured'))
    check(obs==projection.bank.measure(proof['front']['banks'],projection.CAL)
          and -.5<=proof['delta_px']<=1. and abs(new['mm']-obs['mm'])<=1.e-4,'unsupported correction')
    for x in (old,new):
        a,b = x['interval']
        check(x['status']=='TARGET_CERT' and 8.5<a<=x['mm']<=b<10.5 and b-a<=.50 and
              abs((a+b)*.5-x['mm'])<1.e-9 and abs(3.105427690933453*x['u']-(b-a)*.5)<1.e-9,
              'invalid projection')
    check(max(a,old['interval'][0])<=min(b,old['interval'][1]) and
          all(a<=y<=b for y in obs['banks_mm']+obs['fold_mm']),'uncorroborated interval')
    return True


def summarize(rows):
    previous = read(SOURCE/'scores.json')
    earlier = [n+'/'+s+'/earlier' for n in TRIALS for s,x in read(HOME/n/'resume/scores.json').items()
               if 'fourth' in x['visits']]
    check(list(rows)==[*previous,*earlier] and len(earlier)>=28,'missing exposure')
    matched = covered = recovered = lost = false = previous_false = certified = 0
    errors,intervals,shift = [],[],[]
    for k,r in rows.items():
        p = r['proof']
        ok = inside(p)
        check(type(p['accepted']) is bool and len(set(r['digests']))==2 and all(len(h)==64 for h in r['digests']),
              'unbound answer')
        if k in earlier:
            name,slot,_ = k.split('/')
            record = read(HOME/name/'resume/scores.json')[slot]
            check(record['closures']>=3 and record['damage']['events'][2]['exact']
                  and record['damage']['events'][2]['target']==7,'wrong negative control')
            previous_false += int(ok)
            continue
        ctrl = previous[k]
        check(r['digests'][1]==ctrl['digest'],'mismatched terminal shot')
        if not ctrl['full']:
            false += int(ok)
            continue
        if ok:
            orig,new = p['original'],p['revised']
            check([orig['mm'],*orig['interval']]==ctrl['native'] and p['front']==ctrl['front']
                  and p['measured']==ctrl['values']['span'],'changed original reading')
            certified += 1
            a,b = new['interval']
            covered += int(a<=9.<=b)
            errors.append(abs(new['mm']-9.))
            intervals.append(b-a)
            shift.append(p['delta_px'])
        if ctrl['narrow']:
            name,slot = k.split('/')
            v = read(HOME/name/'resume/scores.json')[slot]['visits']['fifth']
            x,y = ctrl['narrow']
            agree = (ok and max(a,x)<=min(b,y) and all(abs(new['mm']-v['measurements'][idx])<=.80
                                                      for idx in (0,1,3)))
            matched += int(agree)
            lost += int(ctrl['accepted'] and not agree)
            recovered += int(not ctrl['accepted'] and agree)
    return dict(shots=len(rows),earlier=len(earlier),full=34,partial=4,resumed=28,certified=certified,
        covered=covered,overlap=matched,lost=lost,recovered=recovered,partial_false=false,
        earlier_false=previous_false,mae_mm=float(np.mean(errors)) if errors else None,
        maximum_mm=max(errors,default=None),maximum_width_mm=max(intervals,default=None),
        pixel_range=[min(shift),max(shift)] if shift else None,
        eligible=certified==covered==34 and matched==28 and not (false or previous_false or lost)
                 and recovered==2,qualification=False,authority=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed prediction')
    rows = read(OUT/'predictions.json')
    for key,pair in packets():
        check(rows[key]['digests']==list(map(paired.host.optics.fingerprint,pair)),'changed images')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
