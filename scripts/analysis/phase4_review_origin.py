"""Can the fixed wide response recognize the intact reference at the original REVIEW pose?"""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import phase4_hold_stations as audit
from phase4_hold_stations import sensor,host,rig,read,sha,emit,check,optics,SLOTS
import phase4_fixed_response as light

ID = 'phase4_review_origin_v1'
OUT = rig.DATA/ID
BASE = rig.HOME/rig.ID
SUMMARY = '1274393f3badf9d35d506c19110e1f8734352c36ec2a2d76cf12081fff71f614'
INDEX = 1
MODES = ('native','fixed')


def design():
    report = BASE/'observer'
    plan,lock,grade = [read(report/k) for k in ('start.json','lock.json','summary.json')]
    source = read(BASE/'lock.json')
    cfg = read(rig.SPEC)
    check(sha(report/'summary.json')==SUMMARY and grade['physical'] and grade['lock']==sha(report/'lock.json')
          and grade['mechanics']==sha(report/'physical.json') and grade['scores']==sha(report/'scores.json')
          and lock['start']==sha(report/'start.json') and plan['lock']==sha(BASE/'lock.json')
          and plan['registration']==source['registration.json']==sha(BASE/'registration.json')
          and cfg==plan['plan'] and sha(rig.SPEC)==rig.PIN and list(lock['files'])==[n+'.json' for n in SLOTS]
          and cfg['poses'][INDEX]==list(host.fsm.REVIEW)==[0.,4.5,.088],'changed reference fixture')
    files = [BASE/'registration.json',BASE/'lock.json',*(report/(k+'.json') for k in
             ('start','lock','scores','summary','physical'))]
    check(all(sha(rig.OUT/p.relative_to(BASE))==sha(p) for p in files)
          and all(sha(sensor.REPORT/k)==v for k,v in lock['files'].items()),'unverified native record')
    sources = dict(plan['sources'])
    for p in [*files,rig.SPEC,Path(__file__),Path(light.__file__),Path(host.fsm.__file__)]:
        key = p.relative_to(rig.ROOT).as_posix()
        check(key not in sources or sources[key]==sha(p),'source mismatch')
        sources[key] = sha(p)
    check(all(sha(rig.ROOT/k)==v for k,v in sources.items()),'observer changed')
    return dict(id=ID,pose=cfg['poses'][INDEX],index=INDEX,original=SUMMARY,sources=sources,
                slots=SLOTS,orders=[list(MODES[::1 if i%2==0 else -1]) for i in range(len(SLOTS))],
                method='Only the existing paired first arrival at the original fixed REVIEW pose in all '
                       'four known cases. Compare native wide RGB against the already fixed 0.60 neutral '
                       'lookup table, including mapping and digest in both clocks. Keep wide depth, narrow '
                       'pixels and measured pose unchanged. Reset both independent optical readers for each '
                       'counterfactual input. Lock all outputs before comparing prior results. No reshoot, '
                       'other pose, history, commit, live WORK credential, action or reclassification.',
                gates='Reproduce the four native optical decisions exactly apart from clocks and reproduce '
                      'the four original narrow results in both modes. Require all four simultaneous UNCUT '
                      'decisions in the fixed mode, with every individual and combined optical time <=200 ms. '
                      'No acquisition, motion, clinical or online inference.')


def images(name):
    views,narrow = sensor.images(read(BASE/'observer/start.json'),read(BASE/'lock.json'),name,INDEX)
    check(narrow is not None and 'arrival' in views,'missing first shot')
    return views['arrival'],narrow


def response(pipe,reader,frame,detail,mode):
    meta,(rgb,z) = frame
    check(mode in MODES,'unknown response')
    start = perf_counter_ns()
    pixels = (light.mapped(rgb) if mode=='fixed' else rgb),z
    token = optics.fingerprint(pixels)
    prep = (perf_counter_ns()-start)*1.e-6
    item = sensor.read_pair(pipe,reader,(meta,pixels),detail)
    return dict(item,input_sha=token,prep_ms=prep,wide_ms=item['wide_ms']+prep,total_ms=item['total_ms']+prep)


def acquire(plan):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    models,selection = host.parameters()
    results = {}
    with (sensor.ADAPTER.run.__globals__['channel']() as pipe,
          host.projected.channel(models,selection) as reader):
        for name,order in zip(SLOTS,plan['orders'],strict=True):
            frame,detail = images(name)
            results[name] = {k:response(pipe,reader,frame,detail,k) for k in order}
    emit(OUT/'predictions.json',results)
    check(plan==design(),'changed comparison')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(item,frame,detail,mode,original,selection):
    def without_clocks(x):
        return {k:v for k,v in x.items() if not k.endswith('_ms')}
    meta,(rgb,z) = frame
    check(item['narrow']['result']==original['narrow']['result']
          and item['stamp']==original['stamp']==meta['stamp']
          and item['wide_digest']==original['wide_digest']==meta['digest']
          and item['input_sha']==optics.fingerprint((light.mapped(rgb) if mode=='fixed' else rgb,z))
          and item['wide_ms']>=item['prep_ms']>0.
          and (mode=='fixed' or without_clocks(item['row'])==without_clocks(original['row'])),
          'changed native prediction, narrow view or wide binding')
    return dict(audit.grade_read(item,frame,detail,selection),rgbd=item['input_sha'],
                narrow_hash=item['narrow']['result']['digest'],stamp=item['stamp'])


def summarize(plan,results):
    check(list(results)==SLOTS and len(SLOTS)==4,'missing case')
    for name,order in zip(SLOTS,plan['orders'],strict=True):
        a,b = (results[name][k] for k in MODES)
        check(list(results[name])==order and a['stamp']==b['stamp'] and a['narrow_hash']==b['narrow_hash']
              and a['rgbd']!=b['rgbd'],'not paired at the same pose')
    summary = {}
    for mode in MODES:
        rows = [results[name][mode] for name in SLOTS]
        for r in rows:
            check(r['combined']==audit.timely(r['total_ms'])
                  and r['passed']==all(r[k] for k in ('wide_time','narrow_time','wide_ok','narrow_ok')),
                  'inconsistent clock or grade')
        summary[mode] = dict(wide=sum(r['wide_ok'] for r in rows),narrow=sum(r['narrow_ok'] for r in rows),
                           paired=sum(r['passed'] and r['combined'] for r in rows),
                           maximum_ms=max(r['total_ms'] for r in rows))
    return dict(modes=summary,passed=summary['fixed']['paired']==4,authority=False,online=False,
                committed=False,qualification=False,new_families=0)


def score(plan,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==plan
          and read(OUT/'lock.json')==dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')),
          'unsealed comparison')
    _,selection = host.parameters()
    records = read(OUT/'predictions.json')
    check(list(records)==SLOTS,'wrong batch order')
    scores = {}
    for slot in SLOTS:
        frame,detail = images(slot)
        original = read(sensor.REPORT/(slot+'.json'))[INDEX]['entry']
        scores[slot] = {k:grade(v,frame,detail,k,original,selection) for k,v in records[slot].items()}
    summary = summarize(plan,scores)
    check(design()==plan and sha(OUT/'lock.json')==pin and
          sha(OUT/'predictions.json')==read(OUT/'lock.json')['predictions'],'changed during scoring')
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--score')
    args = cli.parse_args()
    if args.score:
        score(design(),args.score)
    else:
        acquire(design())
