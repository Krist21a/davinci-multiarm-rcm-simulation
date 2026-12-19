"""Audit performance separately before applying the unchanged paired contact comparison."""
import argparse
from pathlib import Path

import phase4_right_lead_effect as study
from phase4_right_lead_effect import exp,OLD,OUT,HOME,ROOT,read,emit,sha,check,audit,forecast
import phase4_stationary_clock as clock

START = 'faffdbd83ba972207db3a532152f16f14a3f3369794deeb8a25ce5b6f59ceb41'
DUAL = 'edf5c1460d9177f37ceac5e887b9f39dfda3920a1ebef147bca005a188560952'


def functional(d):
    """Verify the full original clocks, then compare only actions and the functional verdict."""
    observed,elapsed = [],[]
    timely = True
    for i in range(3):
        k = 'recovery_'+str(i)
        shot,view = d[k],d['dual_evidence'][k]
        command = shot.get('decision')
        timer = None
        if command is not None:
            timer = command['clock']
            check(timer==clock.assess(True,shot['event']['timing']['ms']),'unverified recovery clock')
            timely &= timer['timely_200_ms']
            check(command['all_timely_200_ms'] is timely,'invalid cumulative timing flag')
            command = {key:v for key,v in command.items() if key!='all_timely_200_ms'}
            command['clock'] = dict(functional=timer['functional'])
        elapsed.append(dict(command=timer,dual_ms=clock.elapsed(view['view']['ms']),
                            combined_ms=clock.elapsed(view['elapsed_ms'])))
        observed.append((shot['consumed'],command,view['accepted'],audit.dual.content(view['view'])))
    return observed,elapsed


def reassess(n,record):
    def get(module):
        return read(audit.dual.evidence(module.OUT/n,read(module.OUT/'lock.json'),'run.json'))
    old,new = get(OLD),get(exp)
    original = audit.prefix(exp,n,new)
    check(original==record['prefix'] and original['matched']==all(original['flags'].values()),
          'changed original prefix')
    a,earlier = functional(old)
    b,later = functional(new)
    flags = dict(original['flags'],wide=a==b)
    check(all(flags.values()),'functional or physical mismatch in prefix')
    return dict(original,flags=flags,matched=True),dict(first=original,control_ms=earlier,
        observed_ms=later,functional=flags)


def verify():
    cfg = study.plan()
    check(sha(OUT/'start.json')==START and read(OUT/'start.json')==cfg,'different analysis')
    old,_ = study.verify(OLD,cfg['scores'][1])
    new,proof = study.verify(exp,DUAL)
    rows = {}
    for n in exp.SLOTS:
        check(new[n]['prefix']==proof[n]['prefix'],'different evaluations')
        prefix,rows[n] = reassess(n,new[n])
        new[n] = dict(new[n],prefix=prefix)
    paths = (Path(__file__),Path(clock.__file__),Path(study.__file__),Path(audit.__file__))
    plan = dict(start=START,dual=DUAL,original=sha(exp.OUT/'recovery/summary.json'),rows=rows,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},qualification=False,
        reason='The original comparison included wall clock milliseconds and their three speed flags '
               'inside each command. Retain that result. Rebuild both clocks and compare all other '
               'fields including functional acceptance, optical content, actions and physical history. '
               'No change to acquisition, forecasts, recorded controls, stops or scores.')
    return cfg,plan,old,new,proof


def score():
    cfg,plan,old,new,proof = verify()
    file = OUT/'pairing.json'
    check(not (OUT/'scores.json').exists(),'already scored')
    if not file.exists():
        emit(file,plan)
    check(plan==read(file),'changed correction')
    prior = read(HOME/forecast.ID/'scores.json')
    rows = {}
    for name in exp.SLOTS:
        key = OLD.ID+'/'+name
        rows[name] = study.compare(name,old[name],new[name],proof[name]['recovery'],prior.get(key),
                                   cfg['exposures'].get(key))
    summary = study.summarize(rows)
    check(study.plan()==cfg and sha(exp.OUT/'dual/summary.json')==DUAL and plan==read(file) and
          read(exp.OUT/'lock.json')==exp.seal(),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,start=START,dual=DUAL,pairing=sha(file),scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--score',required=True)
    check(parser.parse_args().score==DUAL,'wrong dual score')
    score()
