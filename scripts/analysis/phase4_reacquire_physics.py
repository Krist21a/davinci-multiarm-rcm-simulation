"""Score the frozen optical readout against the recovered recorded dynamics."""
from pathlib import Path
import numpy as np

import phase4_reacquire_audit as optical
from phase4_reacquire_audit import (trial,source,task,read,sha,emit,lock,check,stress,
    BEFORE,OUT,HOME,SLOTS,TICKS,MODES)

ARMS = task.drive.ARMS


def responses(rec,plan,tcp,u):
    p = rec['playback']
    check(len(p['events'])==66 and np.array_equal(p['initial'],tcp[414]),'changed restart pose')
    travel = (0.,0.)
    errors = []
    last = 415
    for i,(tick,pair) in enumerate(task.steps(plan)):
        for k in range(last,tick):
            errors.extend(task.readback(tcp[414],u,travel,tcp[k])['distance_mm'])
        travel = tuple(x+y for x,y in zip(travel,pair,strict=True))
        for k in (tick,tick+1):
            proof = task.readback(tcp[414],u,travel,tcp[k])
            errors.extend(proof['distance_mm'])
        for j,a in enumerate(ARMS):
            row = p['events'][2*i+j]
            check(row['kind']==a and row['closures']==2 and row['closed'] and row['accepted']
                  and row['readback'] and row['start']==tick and row['end']==tick+2
                  and row['step_m']==pair[j] and np.shape(row['q'])==(6,) and np.isfinite(row['q']).all()
                  and abs(row['net_mm']-proof['displacement_mm'][j])<1.e-9
                  and abs(row['residual_mm']-proof['distance_mm'][j])<1.e-9,'unconfirmed actuator pair')
        last = tick+2
    for k in range(last,len(tcp)):
        errors.extend(task.readback(tcp[414],u,travel,tcp[k])['distance_mm'])
    check(last==482 and (tcp[481:]==tcp[481]).all() and p['terminal']==proof
          and len(errors)==2*(516-415),'invalid final hold')
    return max(errors)


def exposures(d,r,raw,record):
    ids = raw['paired']
    rec = d['recovery']
    check(record['images']==ids[:7]==rec['playback']['images'] and len(ids)==11
          and rec['observed']==['recovery_'+str(i) for i in range(8)],'changed pre-stimulus reference')
    shots = [s for pair in raw['observed'] for s in pair['shots']]
    check(len(shots)==6 and [s['record']['digest'] for s in shots[:2]]==ids[7::2] and
          len(set(ids+[s['record']['digest'] for s in shots[2:]]))==15,'unbound paired images')
    for j,t in enumerate((414,415,*TICKS)):
        x = d[rec['observed'][j]]
        at = x['before']
        check(at==x['after'] and at['closed'] and at['parked'] and at['closures']==2 and
              at['tick']==x['steps']==t and at['epoch']==(30 if j<2 else 63) and
              at['stamp']==x['stamp']==x['shutter']['stamp']==r['monitor'][t-1]['time_s'] and
              x['shutter']['sensor']==at['sensor']==d['recovery_0']['before']['sensor'] and
              x['shutter']['serial']==j+1 and x['shutter']['entropy']==[d['seed'],353,j+1] and
              x['arms']==d['recovery_0' if j<2 else 'recovery_2']['arms'] and
              x['arms']['psm2']==d['third']['guards'][-1]['arms']['psm2'],'wrong exposure')
        if j>=2:
            s = shots[j-2]
            check(s['record']=={k:x[k] for k in ('digest','steps','stamp','shutter','q','jaws')}|{'consumed':True}
                  and s['hold']['images']==[ids[0],x['digest']]==[ids[0],s['observation']['result']['digest']],
                  'unmatched independent reader')


def compare(n,raw,files,batch):
    prior = read(HOME/BEFORE.ID/'lock.json')
    def get(k,old=False):
        p = (BEFORE if old else trial).OUT/n/k
        check(sha(p)==(prior if old else files)[n+'/'+k],'changed physical evidence')
        return p
    r,d = read(get('result.json')),read(get('run.json'))
    check(sha(trial.OUT/'registration.json')==d['registration_sha256']==r['batch_sha256'] and
          d['slot']==n and r['run_sha256']==sha(get('run.json')) and
          r['dedicated']['exited'] and r['dedicated']['ports_free'] and
          r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0 and
          r['plain']['skins']==[1196,144] and not r['truth'].get('mechanical_cut_planning')
          and not d['released'] and not d['returned'] and not d['cycles'] and not d['authorized']
          and r['support_sha256']==sha(get('support.npz')) and r['final_sha256']==sha(get('final.json'))
          and r['passed']==(r['outcome']=='completed') and r['outcome']==read(trial.OUT/'outcomes.json')[n],
          'invalid experiment')
    report = dict(verified=False,observation=raw)
    if not r['passed'] or not raw['observed']:
        return dict(report,reason=r.get('error') or 'incomplete')
    original,parent = read(get('result.json',True)),read(get('run.json',True))
    check(r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored']
          and r['plain']==original['plain'] and d['restored'] and d['seed']==parent['seed'] and
          d['state']=='SUPPORT_CONFIRMED_CLOSED' and d['closed'] and d['closures']==2 and not d['ready']
          and r['phase']=='complete' and all(r[k][:415]==original[k] for k in ('monitor','tracking')) and
          r['checkpoints']['visual_field']['edges']==original['checkpoints']['visual_field']['edges']
          and r['checkpoints']['visual_field']['edges']['newly_dead_edges']==10
          and not r['tissue']['torn'] and r['tissue']['cut_events']==original['tissue']['cut_events']
          and [x['constraints'] for x in r['tissue']['cut_events']]==[6,4]
          and len(r['rcm'])==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005
          for x in r['rcm']),'changed two-stroke prefix')
    with np.load(get('support.npz'),allow_pickle=False) as buf, np.load(get('support.npz',True),allow_pickle=False) as old:
        nodes,tcp,u,v = [buf[k] for k in ('nodes','tcp','u','v')]
        check(all(np.array_equal(buf[k][:415],old[k]) for k in ('nodes','tcp'))
              and all(np.array_equal(buf[k],old[k]) for k in ('u','v')),'mismatched mechanics')
    rec = d['recovery']
    record = batch['binding']['reacquire'][n]
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])==rec['steps']==516 and
          rec['complete'] and rec['epoch']==63 and len(rec['events'])==30 and
          all(rec[k]==parent['recovery'][k] for k in ('events','levels_um','initial','axis')),
          'different first 30 pairs')
    error = responses(rec,record['plan'],tcp,u)
    exposures(d,r,raw,record)
    trace = stress.actual_contacts(r,nodes,tcp,u,v)
    for arm in ARMS:
        check(len(set.intersection(*(set(x[arm]['ids']) for x in r['tracking'])))>=3 and
              all(sorted(x[arm]['ids'])==sorted(c['node'] for c in m['contacts'][arm])
                  for x,m in zip(r['tracking'],r['monitor'],strict=True)),'unverified held contact')
    for t,item in enumerate(trace,354):
        check(t==item['tick'] and r['monitor'][t-1]['closures']==2 and
              all(len(item[a]['deep'])>=2 and item[a]['state']=='stable' and item[a]['drift_mm']<.15
                  and len(r['monitor'][t-1]['health'][a]['retained'])>=3 and
                  r['tracking'][t-1][a]['deepest_mm']>=2.5 for a in ARMS),'lost contact')
    return dict(report,verified=True,steps=len(nodes),cuts=2,pairs=63,
                max_rcm_mm=1000.*max(x['max_drift_m'] for x in r['rcm']),
                min_deep=min(len(x[a]['deep']) for x in trace for a in ARMS),
                max_slip_mm=max(x[a]['drift_mm'] for x in trace for a in ARMS),
                error_mm=error,spans={str(t):source.ref.material.spans(nodes[143],nodes[t-1]) for t in TICKS})


def validate(pair,ticks):
    g = pair['geometry']
    shots = pair['shots']
    ids = [s['record']['digest'] for s in shots]
    check(len(set(ids))==2 and ids==g['images'] and
          g['ticks']==list(ticks)==[s['record']['steps'] for s in shots] and not g['authority'],
          'stale park')
    for s in shots:
        h = s['hold']
        check(h['images'][1]==s['observation']['result']['digest']==s['record']['digest'] and
              h['normal']==(h['mode']=='baseline' and h['hd']['action']==h['transverse']['action']
                            ==h['action']=='in_band'),'lost support veto')
    check(pair['normal']==all(s['hold']['normal'] for s in shots),'invalid pair support')
    if g['approach'] is None:
        check(not g['plans'] and list(g['refusals'])==['approach'],'proposal without approach')
    else:
        check(g['approach']['digests']==ids and g['approach']['prefix']==5 and
              set(g['plans'])|set(g['refusals'])==set(MODES) and not set(g['plans'])&set(g['refusals']),
              'missing or ambiguous method')
    for m,p in g['plans'].items():
        check(p['mode']==m and not p['authority'] and p['digests']==ids and p['closed_mm']<=.4
              and p['clearance_mm']>=.4 and .20<=p['travel_mm']<=2. and p['max_end_mm']<=.40
              and np.shape(p['end_q'])==(6,) and np.isfinite(p['end_q']).all(),'invalid geometry')


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases'])==list(SLOTS) and cfg['methods']==list(MODES)
          and cfg['ticks']==list(TICKS) and not cfg['authority'],'missing slots')
    ok = [r for r in rows.values() if r['verified']]
    samples = []
    for r in rows.values():
        validate(r['observation']['control'],(354,355))
        if not r['verified']:
            continue
        check(r['steps']==516 and r['pairs']==63 and r['cuts']==2 and r['error_mm']<=.01 and
              r['min_deep']>=2 and r['max_slip_mm']<.15 and r['max_rcm_mm']<=.5,'inconsistent grade')
        for j,pair in zip((0,2,4),r['observation']['observed'],strict=True):
            validate(pair,TICKS[j:j+2])
            for shot in pair['shots']:
                truth = r['spans'][str(shot['record']['steps'])]
                check(set(truth)=={'left','right','full'},'missing span')
                normal = all(m['action']=='in_band' for m in truth.values())
                samples.append((shot,normal))
    views = [r['observation']['observed'] for r in ok]
    return dict(attempts=len(rows),verified=len(ok),steps=sum(r['steps'] for r in ok),cuts=2*len(ok),
                trips=63*len(ok),images=len(samples),
                max_slip_mm=max((r['max_slip_mm'] for r in ok),default=None),
                min_deep=min((r['min_deep'] for r in ok),default=None),
                max_rcm_mm=max((r['max_rcm_mm'] for r in ok),default=None),
                max_error_mm=max((r['error_mm'] for r in ok),default=None),
                support=sum(int(s['hold']['normal']) for s,y in samples),
                three_spans=sum(int(y) for s,y in samples),
                false_normal=sum(int(s['hold']['normal'] and not y) for s,y in samples),
                false_veto=sum(int(not s['hold']['normal'] and y) for s,y in samples),
                first_support=sum(int(v[0]['normal']) for v in views),
                continued_support=sum(int(all(x['normal'] for x in v)) for v in views),
                first_approach=sum(int(v[0]['geometry']['approach'] is not None) for v in views),
                first_proposals={m:sum(int(m in v[0]['geometry']['plans']) for v in views) for m in MODES},
                hold_200_ms=sum(int(s['hold']['timing']['ms']<=200.) for s,y in samples),
                chart_200_ms=sum(int(s['observation']['ms']<=200.) for s,y in samples),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(OUT/'start.json')
    def verify():
        check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
              and cfg==optical.plan(cfg['physical']) and not (OUT/'scores.json').exists(),
              'wrong optical seal or repeated grading')
    verify()
    raw = read(OUT/'predictions.json')
    batch,files = read(trial.OUT/'registration.json'),read(trial.OUT/'lock.json')
    rows = {n:compare(n,raw[n],files,batch) for n in SLOTS}
    summary = summarize(rows,cfg)
    verify()
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,scorer=sha(Path(__file__)),lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--score',required=True)
    score(parser.parse_args().score)
