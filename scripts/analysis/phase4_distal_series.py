"""Repeat the complete visual sequence with one preselected distal optical field and unchanged veto."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','learn','vision')]
import phase4_distal_review as live
import phase4_distal_wall as study
import phase4_bank_series as original
import phase4_chain_receipt_audit as audit
import run_phase4_visual_chain_v7 as exp
from phase4_bank_series import (ROOT,HOME,DATA,read,sha,emit,check,SLOTS,lock,paired,chain,narrow,control)

ID = 'phase4_distal_series_v1'
OUT = DATA/ID
BASE = HOME/study.ID
PIN = '185b749f209c473bb82d037c97c03d8e721c511565c41066c9f34cf04e648602'
SETTING = [.85,.2,'p00','fixed_face']


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report==dict(study.summarize(read(BASE/'scores.json')),
          scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')) and report['selected']==SETTING
          and report['choice']['partial']==0 and read(BASE/'start.json')==study.registration(),
          'different optical comparison')
    files = [Path(__file__),live.WORKER,Path(live.__file__),Path(live.approach.__file__),
             Path(study.__file__),Path(paired.__file__),Path(original.__file__),Path(chain.__file__)]
    return dict(id=ID,prior=PIN,slots=SLOTS,setting=SETTING,sources={
                p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Replay all recorded V7 optical histories, including refusals. Only two WORK '
                       'readings in the distal range on the fourth closed return select the new field. '
                       'One shutter and inference. Retain the aperture, distal planes, interval, '
                       'partial and narrow vetoes. Require identical earlier non-timing measurements, '
                       'both eligible fifth observations to match the selected isolated projection and '
                       'the full review sequence and a single-use withdrawal check. No movement or qualification.')


def pixels(exp,folder,files,pipe,observer):
    with patch.object(original,'live',live):
        return original.pixels(exp,folder,files,pipe,observer)


def verify_inputs():
    return audit.replay.verify(exp,read(HOME/exp.ID/'chain/summary.json')['lock'])


def predict():
    plan = registration()
    verify_inputs()
    files = read(exp.OUT/'lock.json')
    models,selection = paired.host.parameters()
    with (patch.object(exp.sensor,'OUT',exp.OUT),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS),
          live.optical(),exp.parent.channel()() as pipe,narrow.channel(models,selection) as camera):
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',plan)
        rows = {n:pixels(exp,exp.OUT/n,files,pipe,camera) for n in SLOTS}
    check(plan==registration(),'changed optical inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    baseline = read(HOME/exp.ID/'chain/scores.json')
    projection = read(BASE/'scores.json')
    j = study.SETTINGS.index(tuple(SETTING))
    check(list(rows)==SLOTS,'incomplete replay')
    early,eligible,joint,spent = 0,0,0,0
    times = []
    for name,case in rows.items():
        prior = baseline[name]['visits']
        check(list(case)==list(prior),'different views')
        for key,item in case.items():
            check(item['same_narrow'],'changed narrow view')
            times.append(item['ms'])
            if key!='fifth':
                check(item['same_wide'] and item['accepted']==prior[key]['accepted'],'changed earlier decision')
                early += 1
                continue
            eligible += 1
            expected = projection['live/'+name][j]
            check(expected[0] and len(expected)==4,'missing distal observation')
            if item['accepted']:
                check(item['action']=='TARGET_CERT' and item['prefix']==9 and item['setting']==SETTING
                      and [item['mm'],*item['interval']]==expected[1:],'changed distal result')
                joint += 1
            spent += int(item.get('spent',False))
    return dict(cases=len(rows),early=early,eligible=eligible,joint=joint,spent=spent,
                timely_200_ms=sum(t<=200 for t in times),worst_ms=max(times),
                passed=spent==joint==eligible==2,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed inputs')
    batch,_,second,_ = verify_inputs()
    model,limits,_ = exp.first.reach.constants()
    rows = {}
    for name,case in read(OUT/'predictions.json').items():
        d = read(exp.OUT/name/'run.json')
        veto = paired.host.Veto(*paired.host.parameters())
        records = rows[name] = {}
        for i,(key,fresh) in enumerate(case.items()):
            entry = d[key]
            work = entry['work']
            call = fresh['narrow']
            row = dict(fresh['wide'],post_bite_mm=work.get('post_mm'))
            def core(r):
                return {k:v for k,v in r.items() if not k.endswith('_ms') and k!='post_bite_mm'}
            item = records[key] = dict(same_narrow=call['result']==entry['narrow']['result']
                      and fresh['narrow_hash']==entry['narrow_hash'],prefix=call['result']['prefix'],
                      same_wide=core(row)==core(entry['wide']) and fresh['wide_hash']==entry['wide_hash'],
                      action=row['action'],reference=row['reference'],mm=row['s_hat_mm'],ms=row['ready_to_reply_ms'],
                      accepted=False)
            if i==4:
                info = row.get('distal',{})
                item.update(interval=row.get('interval_mm'),setting=info.get('setting'),
                            score=row.get('partial_score'),raw=info.get('network_mm'),reason=row.get('reason'))
            try:
                detail = call
                decision = veto.reconcile(row,work,work.get('post_mm'),i,tuple(entry['token']),
                                          fresh['wide_hash'],fresh['narrow_hash'],detail)
                item.update(accepted=decision.prefix==(0,3,5,7,9)[i],upper=decision.upper)
            except paired.fsm.Stop as exc:
                item.update(refusal=str(exc))
                continue
            if i==0:
                with patch.object(exp.gate,'valid',audit.live.functional):
                    decision = exp.inspect(d['open'],d['observations']['settled'],d['opening']['ticket'],
                                           batch['station'],model,limits,veto)
                check(decision==d['open']['decision'] and veto.phase=='review','unverified opening')
            if i in (1,2,3):
                cycle = d['follow'] if i==1 else d['cycles'][str(i)]
                keys = control.STAGED if i==1 else chain.tags(i)[2:4]
                images = second[name]['landmarks'] if i==1 else cycle['images']
                previous = d['reserve'] if i==1 else cycle['reserve']
                check(previous==chain.progress.reserve(veto,cycle['proof'],[images[k] for k in keys],
                      [d[k] for k in keys],batch['station'],model),'changed earlier reservation')
            if i==4:
                proof = dict(entry,accepted=True,verdict=vars(decision),wide=row,narrow=detail)
                ready = chain.withdrawal(veto,dict(d,fifth=proof))
                check(ready==d['observations']['reference']['q'] and veto.phase=='stopped','unspent terminal')
                try:
                    veto.take('withdraw')
                except paired.fsm.Stop:
                    item['spent'] = True
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
