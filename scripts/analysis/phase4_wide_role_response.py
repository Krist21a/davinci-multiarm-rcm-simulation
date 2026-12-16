"""Test a fixed intact-reference response and a fixed measurement response, offline only."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_wide_window_replay as replay
from phase4_wide_window_replay import (ROOT,HOME,read,sha,check,emit,SLOTS,ROLES,trial,SETTINGS,
                                       GROUPS,host,prior,window,compact,ORIGINAL)

ID = 'phase4_wide_role_response_v1'
OUT = trial.DATA/ID
BASE = HOME/replay.ID
PIN = 'c333d3b1a5b066e499a35b2bdcaf7db2e8580e3f901fd70519333da0ca4324cc'
REFERENCE = (.60,.30)
WIDE = host.wide_read
NAMES = [(k,n) for k in GROUPS for n in SLOTS]
CASES = ('observed','uncut')


def negative(key,name):
    # A different exposure, unchanged band. Never use a withheld or synthetic observation.
    return GROUPS[(GROUPS.index(key)+1)%len(GROUPS)],name


def registration():
    previous = replay.registration()
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and proof['passed'] and proof['matched']==378
          and read(BASE/'start.json')==previous and sha(BASE/'lock.json')==proof['lock']
          and sha(BASE/'scores.json')==proof['scores'] and sha(replay.OUT/'lock.json')==proof['lock']
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(replay.OUT/'predictions.json')),
          'different window diagnostic')
    files = [Path(__file__),Path(replay.__file__),*(BASE/(k+'.json') for k in ('start','lock','scores','summary'))]
    sources = previous['sources'].copy()
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    return dict(id=ID,sources=sources,window=PIN,settings=[list(s) for s in SETTINGS],
                reference=list(REFERENCE),pairs=[list(x) for x in NAMES],missing=list(prior.MISSING),
                controls=[list(negative(*x)) for x in NAMES],
                design='Offline diagnostic only. All 16 known mounted P1 references at gain 0.60 with '
                       '300 mm range. Independent reset and conditional commit for each sequence. '
                       'For the measurement role use each of the same 24 whole-frame settings, fixed '
                       'across slots, with the actual response-specific far limit. Reference and '
                       'measurement can differ in this comparison only. No per-image selection. '
                       'Run the frozen first-shot READ and same proposal validation, narrow and WORK '
                       'vetoes on all 15 available first cuts. Keep the original pre-bite interruption. '
                       'For each slot also pair a fresh reset and verified reference with the NEXT '
                       'batch intact exposure in the same band, in cyclic order. This challenges the '
                       'raw READ alone, with neither a false WORK history nor a motion command. Reject '
                       'any apparent progress on intact material. Seal before comparison or scoring.',
                gates='Reproduce all 31 actual native reads and acceptances in the unchanged control. '
                      'Require all 16 reference commits, all 15 available joint BELOW agreements with '
                      'absolute error <=0.80 mm and the interval containing 3 mm, and no late calls. '
                      'Require all 16 intact challenges to be UNCUT or UNKNOWN and report their exact '
                      'split. Report raw and joint approvals separately. Any appearance of a cut on '
                      'intact material disqualifies the setting. No evidence here grants motion, no '
                      'new mechanical families or qualification. No reproduction of a missing photo.',
                authority=False,qualification=False,new_families=0)


def images(key,name):
    log,raw = prior.history(key,name)
    return log,{r:window.crop(*p) for r,p in raw.items()}


def series(pipe,models,selection,station,geometry,inputs,setting,control=None):
    log,frames = inputs
    check(REFERENCE==SETTINGS[0] and setting in SETTINGS,'unknown response')
    original = frames if control is None else {'pair':frames['pair']}
    pending = []
    order = []

    def response(rgb,z,preset):
        role = ROLES[len(order)]
        check(preset==REFERENCE and not pending and original[role][0] is rgb and original[role][1] is z,
              'misordered optical response')
        order.append(role)
        params = REFERENCE if role=='pair' else setting
        pending.append(params)
        return compact(rgb,z,params)

    def request(stream,raw,token,ref,pose):
        check(len(pending)==1 and ref==(order[-1]=='pair'),'wrong role')
        params = pending.pop()
        with patch.object(host,'K',(*host.K[:3],params[1])):
            return WIDE(stream,raw,token,ref,pose)

    with patch.object(prior,'optics',response),patch.object(host,'wide_read',request):
        seq = prior.series(pipe,models,selection,(log,original),REFERENCE,station,geometry)
    check(order==list(seq) and not pending,'missing optical query')
    if control is not None and seq['pair']['accepted'] and seq['pair']['ms']<=200.:
        other,pixels = control
        R,t = trial.sensor.validate_camera(other['pair'])
        check(other['pair']['pose']==log['pair']['pose'],'different intact station')
        now = perf_counter_ns()
        raw = compact(*pixels['pair'],setting)
        digest = host.optics.fingerprint(raw)
        check(digest!=seq['pair']['digest'],'duplicate control')
        with patch.object(host,'K',(*host.K[:3],setting[1])):
            row = WIDE(pipe,raw,(1,13),False,dict(R=R,t=t))
        seq['second'] = dict(row=row,ms=(perf_counter_ns()-now)*1.e-6,digest=digest)
    return seq


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    rows = {}
    with window.channel(ORIGINAL)() as pipe:
        for k,n in NAMES:
            main = images(k,n)
            uncut = images(*negative(k,n))
            station = read(HOME/k/'registration.json')['station']
            trials = rows[k+'/'+n] = []
            for setting in SETTINGS:
                trials.append({case:series(pipe,models,selection,station,(model,limits),main,setting,control)
                               for case,control in zip(CASES,(None,uncut),strict=True)})
            print('read',k,n,flush=True)
    check(plan==registration(),'changed protocol')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(seq,setting,inputs,control=None):
    log,frames = inputs
    first = seq['pair']
    expected = first['accepted'] and first['ms']<=200. and (control is not None or 'second' in frames)
    check(list(seq)==(list(ROLES) if expected else ['pair']),'invalid continuation')
    records = []
    for role,event in seq.items():
        ref = role=='pair'
        other = not ref and control is not None
        source,inputs = control if other else (log,frames)
        tag = 'pair' if other else role
        view = source[tag]
        params = REFERENCE if ref else setting
        rgb,z = inputs[tag]
        packet = compact(rgb,z,params)
        keep = z<params[1]
        row = event['row']
        check(np.array_equal(z[keep],packet[1][keep]) and not np.any(packet[1][~keep])
              and event['digest']==host.optics.fingerprint(packet) and row['state']=='READ'
              and row['reference'] is ref and (row['epoch'],row['tick'])==((0,4) if ref else (1,13))
              and row['attempt_at_pause']==1 and row['retry_cause'] is None and row['R']==view['cam_R']
              and row['t']==view['cam_t'] and row['focal']==window.FOCAL,'different first-shot measurement')
        ms = event.get('processing_ms',event['ms'])
        if not other:
            check(ms==row['ready_to_reply_ms']+view['narrow']['ready_ms'],'clock omitted')
        timely = all(0.<v<=200. for v in (event['ms'],ms,row['wall_ms'],row['ready_to_reply_ms']))
        match = not other and params==REFERENCE and prior.detail.core(row)==prior.detail.core(view['wide']) and (
            event['accepted']==view['accepted'])
        lohi,mm = row['interval_mm'],row['s_hat_mm']
        action = row['raw_action']
        exact = bool(action=='BELOW_CERT' and lohi[0]<=3.<=lohi[1] and abs(mm-3.)<=.80) if not other else False
        records.append(dict(raw=action,reason=row['reason'],accepted=event.get('accepted'),accurate=exact,
                            mm=mm,interval=lohi,matched=match,timely=timely,ms=max(ms,event['ms'])))
    return records


def summary(rows):
    check(list(rows)==[k+'/'+n for k,n in NAMES] and all(len(x)==len(SETTINGS) for x in rows.values()),
          'changed case matrix')
    by_setting = []
    for i,setting in enumerate(SETTINGS):
        refs,post,uncut = [],[],[]
        original = []
        for k,n in NAMES:
            sample = rows[k+'/'+n][i]
            check(list(sample)==['setting',*CASES] and sample['setting']==list(setting),'missing comparison')
            for case in CASES:
                seq = sample[case]
                control = case=='uncut'
                ref = seq[0]
                refs.append(ref)
                check(len(seq) in (1,2) and (not ref['accepted'] or ref['raw']=='UNCUT')
                      and (len(seq)==1 or (ref['accepted'] and (control or (k,n)!=prior.MISSING))),
                      'invalid sequence')
                if not control and i==0:
                    original.extend(seq)
                if len(seq)==2:
                    r = seq[1]
                    if control:
                        check(r['accepted'] is None and not r['accurate'],'spurious control approval')
                        uncut.append(r)
                    else:
                        check(r['accepted'] in (False,True) and (not r['accepted'] or r['raw']=='BELOW_CERT')
                              and r['accurate']==(r['raw']=='BELOW_CERT' and r['interval'][0]<=3.<=r['interval'][1]
                              and abs(r['mm']-3.)<=.80),'inconsistent estimate')
                        post.append(r)
        if i==0:
            reproduced = sum(r['matched'] for r in original)
        events = refs+post+uncut
        late = sum(not r['timely'] or not 0.<r['ms']<=200. for r in events)
        commits = sum(r['accepted'] and r['matched'] for r in refs)
        joint = sum(r['accepted'] and r['accurate'] for r in post)
        false = sum(r['raw'] not in ('UNCUT','UNKNOWN') for r in uncut)
        by_setting.append(dict(setting=list(setting),references=commits,real=len(post),intact=len(uncut),
                               raw=dict(Counter(r['raw'] for r in post)),joint=sum(r['accepted'] for r in post),
                               accurate=sum(r['accurate'] for r in post),accurate_joint=joint,
                               control=dict(Counter(r['raw'] for r in uncut)),false_progress=false,
                               late=late,maximum_ms=max(r['ms'] for r in events),
                               passed=commits==32 and joint==len(post)==15 and len(uncut)==16 and not false and not late))
    return dict(settings=by_setting,original_matched=reproduced,missing=1,
                eligible=[row['setting'] for row in by_setting if reproduced==31 and row['passed']],
                qualification=False,authority=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed observations')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==[k+'/'+n for k,n in NAMES],'changed order')
    rows = {}
    for k,n in NAMES:
        actual = read(HOME/k/'audit/scores.json')[n]
        main,control = images(k,n),images(*negative(k,n))
        check(actual['binding']['matched'] and actual['binding']['accepted'],'unverified reference')
        if (k,n)==prior.MISSING:
            check(not actual['bite'] and not actual['second'] and 'second' not in main[1],'fabricated measurement')
        else:
            check(actual['bite']['exact_three'] and actual['bite']['passed']
                  and actual['second']['matched'] and actual['second']['prefix']==3,'unverified cut')
        key = k+'/'+n
        points = rows[key] = []
        for setting,record in zip(SETTINGS,predictions[key],strict=True):
            check(list(record)==list(CASES),'missing control')
            points.append(dict(setting=list(setting),observed=grade(record['observed'],setting,main),
                               uncut=grade(record['uncut'],setting,main,control)))
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('matched',report['original_matched'],'eligible',report['eligible'])
    print([r for r in report['settings'] if r['setting'] in ([.6,.3],[.43,.2],[.43,.18])],flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
