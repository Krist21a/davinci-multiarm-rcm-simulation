"""Check the three genuine visits, optical progress, command history and both closures."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_progress_replay as replay
import run_phase4_route_review as route
from phase4_progress_replay import predict,prior,session,paired,control,old,read,sha,check,emit,SLOTS

progress = session.progress


def routes(pair):
    skin = [i for i,e in enumerate(route.route.parent.catalog()[1],1) if 'Patient_Skin' in e]
    model = route.route.parent.topology()
    counts = []
    check(len(pair['route_audit'])==2,'incomplete camera route')
    for i,command in enumerate(pair['route_audit']):
        check(command['stamp']==pair['stamp'] and command['serial']==5+i and command['filtered'] is True
              and command['forward'] is (i==0) and command['accepted'] is True and 'fault' not in command
              and len(command['rows'])==9,'invalid camera motion')
        for item in command['rows']:
            expected = sorted(skin+route.route.parent.selection(item['matrices'],model))
            check(item['accepted'] is True and sorted(item['selection'])==expected,'missing collision check')
            counts.append(len(expected))
    return counts


def station(exp,log,batch,pair):
    check(pair['returned']==log['station_audit'] and pair['pose']==batch['binding']['review']
          and pair['sensor']==log['pair']['sensor'] and pair['work']==log['measured_progress']
          and pair['stamp']==log['second_park']['stamp'] and list(pair['frames'])==list(exp.KINDS),
          'unbound third station')
    exp.at(exp.sensor.validate_camera(pair),batch['review'])
    guards = pair['guards']
    check(len(guards)==5+int(pair['accepted']) and guards[0]['actual']==log['before_third']
          and guards[-1]['actual']==pair['returned'],'incomplete camera guards')
    for i,g in enumerate(guards):
        home = i in (0,len(guards)-1)
        exp.at(exp.sensor.validate_camera(g['actual']),batch['station'] if home else pair)
        exp.sync.review.validate(g['sample'],True,pair['stamp'])
        check(g['arms']==log['follow']['actions'][-1]['after']
              and g['pose']==(batch['binding']['camera'] if home else pair['pose'])
              and (home or g['sample']['digest']==guards[1]['sample']['digest']),'changed station')
    targets = pair['render_targets']
    proofs = pair['render_proofs']
    matrix = np.column_stack((pair['cam_R'],pair['cam_t'])).ravel()
    check(len(proofs)==2 and targets==log['second']['render_targets']==log['pair']['render_targets']
          and pair['elapsed_ms']>=sum(pair['acquisition_ms'])+sum(g['sample']['ns'] for g in guards)*1.e-6,
          'different surfaces or clock')
    for i,kind in enumerate(exp.KINDS):
        p = proofs[i]
        check(p['kind']==kind and p['serial']==i+5 and p['stamp']==pair['stamp'],'changed surface order')
        session.resident.validate(p['proof'],pair['sensor'],targets[kind],matrix)
        with patch.object(session.core,'camera',exp.camera):
            session.receipt(pair['frames'][kind]['shutter'],pair['sensor'],pair['stamp'],5+i)
    return routes(pair)


def compare(log,pred):
    def core(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms') and k!='post_bite_mm'}
    pairs = pred['pairs']
    check(list(pairs)==[k for k in ('pair','second','third') if k in log],'incomplete review replay')
    for k,item in pairs.items():
        raw = log[k]
        check(core(item['wide'])==core(raw['wide']) and item['narrow']['result']==raw['narrow']['result']
              and all(raw[z]==item[z] for z in ('wide_hash','narrow_hash')),'changed review content')
    calls = ([log['anchor']] if 'anchor' in log else [])+[log[k]['call'] for k in paired.review.EYES if k in log]
    calls += log.get('post_gauge',[])
    check(len(calls)<=len(pred['gauge']) and all(x['result']==y['result'] for x,y in zip(calls,pred['gauge'])),
          'different independent span')
    return {k:paired.clocks(log[k]) for k in pairs}


def grade(exp,batch,log,measured,pred,models,selection):
    result = dict(times=compare(log,pred),reserve=None,work=None,third=None)
    if not log['adjustment']['confirmed']:
        check('reserve' not in log and 'third' not in log,'progress without confirmed start')
        return result
    veto = paired.host.Veto(models,selection)
    paired.checked(veto,log['pair'])
    model,limits,_ = exp.first.reach.constants()
    with patch.object(exp.gate,'valid',session.live.functional):
        decision = exp.inspect(log['open'],log['observations']['settled'],log['opening']['ticket'],
                               batch['station'],model,limits,veto)
    check(decision==log['open']['decision'] and veto.phase=='review','different first displacement')
    paired.after_first(veto,log['second'],paired.review.witness(log))
    try:
        cap = progress.reserve(veto,log['follow']['proof'],[measured['landmarks'][k] for k in control.STAGED],
                              [log[k] for k in control.STAGED],batch['station'],model)
    except (ValueError,paired.fsm.Stop):
        check('reserve' not in log and not log['follow']['actions'] and 'third' not in log,'unreviewed advance')
        return result
    check(cap==log['reserve'] and veto.phase=='review','changed advance limit')
    result['reserve'] = cap
    if len(log.get('post_gauge',[]))<2:
        check('third' not in log,'review missing paired work')
        return result
    try:
        work = progress.witness(pred['gauge'][0],log['observations']['arrival'],log['second']['work'],
            log['second_arrival'],measured['landmarks']['second_arrival'],[log[k] for k in control.POST],
            pred['gauge'][3:],2)
    except (ValueError,paired.fsm.Stop):
        check('third' not in log and 'measured_progress' not in log,'continued after lost WORK')
        return result
    check(work==log['measured_progress'],'changed progress')
    result['work'] = work
    pair = log['third']
    counts = station(exp,log,batch,pair)
    try:
        status = paired.reconcile(veto,pair,work,2)
    except paired.fsm.Stop as exc:
        check(not pair['accepted'] and str(exc)==pair['refusal'] and 'verdict' not in pair,'changed refusal')
    else:
        check(pair['accepted'] and pair['verdict']==dict(vars(status),token=list(status.token)),
              'different paired decision')
    wide,detail = pair['wide'],pair['narrow']['result']
    interval = wide.get('interval_mm')
    result['third'] = dict(accepted=pair['accepted'],refusal=pair.get('refusal'),wide=wide['action'],
        narrow=detail['decision'],prefix=detail['prefix'],wide_mm=wide.get('s_hat_mm'),narrow_mm=detail['mm'],
        interval_mm=interval,bounds_mm=detail.get('bounds_mm'),checks=counts,
        elapsed=paired.clock.assess(pair['accepted'],pair['elapsed_ms']))
    return result


def results(row):
    outcome = row['progress']
    motion,work,third = (outcome[k] for k in ('reserve','work','third'))
    if not third:
        return False,False
    check(motion and motion['prefix']==3 and motion['closures']==1 and motion['token']==[1,13]
          and .2<=motion['forward_mm']<=motion['cap_mm']<=2. and motion['room_mm']>motion['cap_mm']
          and work and work['closures']==2 and work['tick']==20 and len(third['checks'])==18
          and third['elapsed']==paired.clock.assess(third['accepted'],third['elapsed']['ms'])
          and third['accepted']==(row['outcome']=='completed'),'unjustified third review')
    functional = bool(row['verified'] and third['accepted'] and third['wide']=='BELOW_CERT'
                      and third['narrow']=='BELOW' and third['prefix']==5
                      and all(abs(v-5.)<=.80 for v in
                      (work['mm'],work['post_mm'],third['wide_mm'],third['narrow_mm'])))
    interval = third['interval_mm']
    return functional,bool(functional and interval[0]<=5.<=interval[1])


def summarize(rows):
    report = prior.summarize(rows)
    for r in rows.values():
        check((r['functional_progress'],r['interval_verified'])==results(r),'different row-five result')
        check(bool(r['progress']['third'])==('third' in r['progress']['times']),'missing review')
    visits = [v for r in rows.values() for v in r['progress']['times'].values()]
    third = [v['progress']['third'] for v in rows.values() if v['progress']['third']]
    complete = sum(r['interval_verified'] for r in rows.values())
    return dict(report,two_bite_verified=report['verified'],two_bite_passed=report['passed'],
                observed_pairs=len(visits),processing_200_ms=sum(v['processing']['strict'] for v in visits),
                third_reviews=len(third),accepted_third=sum(v['accepted'] for v in third),
                third_visits=prior.clocks(v['elapsed']['ms'] for v in third),
                functional_progress=sum(r['functional_progress'] for r in rows.values()),
                verified=complete,passed=complete==len(SLOTS),third_bites=0,withdrawals=0)


def score(exp,pin):
    batch,initial,second,observed = replay.verify(exp,pin)
    models,selection = paired.host.parameters()
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    earlier = old.pair_grade
    def first_station(module,pair,log,*args):
        # The next trip has its own independent return pose. Bind each audit to its actual instant.
        if 'third' in log:
            check(log['second']['returned']==log['before_third'],'moved between reviews')
            log = dict(log,station_audit=log['before_third'])
        return earlier(module,pair,log,*args)
    with (paired.development(),patch.object(old,'pair_grade',first_station),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for n in SLOTS:
            log = read(exp.OUT/n/'run.json')
            item = rows[n] = prior.original.grade_slot(exp,n,batch,initial[n],second[n],models,selection,runtime)
            item['additional'] = prior.recoveries(log,second[n],item['hold'])
            item['progress'] = grade(exp,batch,log,second[n],observed[n],models,selection)
            item['functional_progress'],item['interval_verified'] = results(item)
    report = summarize(rows)
    replay.verify(exp,pin)
    out = exp.OUT/'progress'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
          scorer=sha(Path(__file__)),tracking=sha(Path(prior.__file__)),base_scorer=sha(Path(prior.original.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
