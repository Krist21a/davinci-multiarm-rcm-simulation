"""Independent sensor replay and material-free estimate, followed by a separate physical audit."""
from pathlib import Path

import numpy as np

from phase4_direction_pair_audit import separation,source,stress
from phase4_optical_split_audit import emit,lock
from phase4_span_partition import read,sha,check,DATA,HOME,trial
import phase4_bilateral_warning_audit as prior
import phase4_uneven_reader as eye

BASE = HOME/trial.ID


def calibration():
    p = prior.OUT
    check(sha(p/'lock.json')==sha(HOME/prior.ID/'lock.json') and lock(p)==read(p/'lock.json'),
          'changed optical calibration')
    data = read(p/'predictions.json')[trial.ID]
    samples = [x['samples'][0] for x in data.values()]
    check(len(samples)==4 and all(x['pair'][3]==x['images'][1] for x in samples),'unpaired scale')
    return dict(gains=eye.gains([x['channels'] for x in samples]),images=[x['pair'] for x in samples])


def setup(exp,pin):
    p = exp.OUT
    check(sha(p/'lock.json')==pin and exp.seal()==read(p/'lock.json') and
          sha(BASE/'lock.json')==sha(trial.OUT/'lock.json')==read(BASE/'recovery/summary.json')['physical'],
          'unsealed experiments')
    return dict(physical=pin,baseline=sha(BASE/'lock.json'),calibration=calibration(),
                config=read(exp.SPEC),audit=sha(Path(__file__)),authority=False,qualification=False)


def observations(exp,folder,files,cfg):
    pairs = [['second_park','split_wide_0'],['recovery_0','split_wide_1'],['recovery_1','split_wide_2']]
    if not all(folder.name+'/'+k+'.npz' in files for pair in pairs for k in pair):
        return dict(status='incomplete',prediction=None)
    with source(folder,files):
        result = separation.observe(exp.ID,folder.name,dict(pairs=pairs,unpaired=[]))
    check(result['ticks']==[353,414,415] and not result['authority'],'wrong epochs')
    ids = result['images']
    samples = [dict(images=ids[:3]+ids[3+2*i:5+2*i],channels={k:o['results'][k] for k in eye.SOURCES})
               for i,o in enumerate(result['observations'])]
    check(all(x['missing']==4 for x in result['observations']),'incomplete masking controls')
    return dict(status='read',samples=samples,ms=[x['ms'] for x in result['observations']],
                prediction=eye.forecast(samples,cfg['calibration']['gains']))


def predict(exp,pin):
    cfg = setup(exp,pin)
    files = read(exp.OUT/'lock.json')
    rows = {n:observations(exp,exp.OUT/n,files,cfg) for n in exp.SLOTS}
    check(cfg==setup(exp,pin),'changed observations')
    q = exp.REPORT
    q.mkdir(exist_ok=False)
    emit(q/'start.json',cfg)
    emit(q/'predictions.json',rows)
    emit(q/'lock.json',lock(q))
    print('seal',sha(q/'lock.json'),flush=True)


def compare(exp,name,raw,files,cfg):
    folder = exp.OUT/name
    def get(k,base=False):
        p = trial.OUT/name if base else folder
        manifest = read(BASE/'lock.json') if base else files
        check(sha(p/k)==manifest[name+'/'+k],'changed file')
        return p/k
    r,d = read(get('result.json')),read(get('run.json'))
    check(sha(folder.parent/'registration.json')==d['registration_sha256']==r['batch_sha256']
          and d['slot']==name and r['run_sha256']==sha(folder/'run.json') and
          r['dedicated']['exited'] and r['dedicated']['ports_free'] and
          r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0 and
          r['plain']['skins']==[1196,144] and not r['truth'].get('mechanical_cut_planning')
          and not d['released'] and not d['returned'] and not d['cycles'] and not d['authorized']
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(get('final.json'))
          and r['passed']==(r['outcome']=='completed') and r['outcome']==read(exp.OUT/'outcomes.json')[name],'invalid experiment')
    if not r['passed'] or raw['prediction'] is None:
        return dict(verified=False,reason=r.get('error'),observation=raw)
    original = read(get('result.json',True))
    parent = read(get('run.json',True))
    controls = read(exp.OUT/'registration.json')
    check(r['controller_sha256']==r['physics_sha256']==controls['controllers']['monitored']
          and r['plain']==original['plain'] and d['restored'],'changed scene')
    check(d['seed']==parent['seed'] and d['state']=='SUPPORT_CONFIRMED_CLOSED' and
          d['closed'] and d['closures']==2 and not d['ready'] and r['phase']=='complete' and
          all(r[k][:353]==original[k][:353] for k in ('monitor','tracking')) and
          r['checkpoints']['visual_second_park']['edges']==original['checkpoints']['visual_second_park']['edges']
          and not r['tissue']['torn'] and r['tissue']['cut_events']==original['tissue']['cut_events'][:2]
          and [x['constraints'] for x in r['tissue']['cut_events']]==[6,4]
          and len(r['rcm'])==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005
          for x in r['rcm']),'changed two-stroke prefix')
    check(raw['samples'][0]['images'][:3]==[parent['observations']['arrival']['digest'],
          parent['second_park']['digest'],parent['split_wide_0']['digest']],'different reference')
    with np.load(get('support.npz'),allow_pickle=False) as buf, np.load(get('support.npz',True),allow_pickle=False) as old:
        nodes,tcp,u,v = [buf[k] for k in ('nodes','tcp','u','v')]
        check(all(np.array_equal(buf[k][:353],old[k][:353]) for k in ('nodes','tcp'))
              and all(np.array_equal(buf[k],old[k]) for k in ('u','v')),'mismatched mechanics')
    rec = d['recovery']
    levels = cfg['config']['levels_um'][name]
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])==rec['steps']==415 and
          rec['complete'] and rec['levels_um']==levels and rec['epoch']==len(rec['events'])==30 and
          rec['observed']==['recovery_0','recovery_1'] and np.array_equal(tcp[352],rec['initial'])
          and np.array_equal(u,rec['axis']) and np.array_equal(tcp[412],tcp[413])
          and np.array_equal(tcp[413],tcp[414]),'incomplete or moving capture')
    trace = stress.actual_contacts(r,nodes,tcp,u,v)
    for arm in exp.task.drive.ARMS:
        check(len(set.intersection(*(set(x[arm]['ids']) for x in r['tracking'])))>=3 and
              all(sorted(x[arm]['ids'])==sorted(c['node'] for c in m['contacts'][arm])
                  for x,m in zip(r['tracking'],r['monitor'],strict=True)),'unverified held contact')
    errors = []
    for i,item in enumerate(trace):
        t = 354+i
        event = rec['events'][min(i//2,29)]
        count = min(i//2+1,30)
        target = [-1.e-6*x*count/30. for x in levels]
        proof = exp.task.readback(tcp[352],u,target,tcp[t-1])
        check(event['start']==351+2*count and event['end']==event['start']+2 and
              event['readback'] and event['accepted']==list(exp.task.drive.ARMS) and
              np.allclose(event['target_m'],target,atol=1.e-15,rtol=0.) and
              np.shape(event['q'])==(2,6) and np.isfinite(event['q']).all() and
              all(len(item[a]['deep'])>=2 and item[a]['state']=='stable' and item[a]['drift_mm']<.15
                  and len(r['monitor'][t-1]['health'][a]['retained'])>=3 and
                  r['tracking'][t-1][a]['deepest_mm']>=2.5 for a in exp.task.drive.ARMS) and
              r['monitor'][t-1]['closures']==2,'invalid movement or contact')
        errors.extend(proof['distance_mm'])
    for j,k in enumerate(rec['observed']):
        shot = d[k]
        wide = d['split_wide_'+str(j+1)]
        check(shot['steps']==414+j and shot['before']==shot['after'] and shot['before']['epoch']==30 and
              shot['arms']==d['recovery_0']['arms'] and shot['stamp']==wide['instant']['stamp']
              and shot['arms']['psm2']==d['third']['guards'][-1]['arms']['psm2'] and
              shot['digest']==wide['paired_digest'] and wide['before']==wide['after'] and
              shot['shutter']['entropy']==[d['seed'],353,j+1]==wide['entropy'] and
              wide['lens']['restored'] and wide['lens']['original']==wide['lens']['final'] and
              raw['samples'][j]['images'][-2:]==[shot['digest'],wide['digest']],'different sensor receipt')
    actual = -1000.*((tcp[-1,:,:,3]-tcp[352,:,:,3])@u)*np.array([-1.,1.])
    report = dict(verified=True,observation=raw,actual_mm=actual.tolist(),
                  reference=eye.side(actual[0]-actual[1]),steps=len(nodes),cuts=2,
                  min_deep=min(len(x[a]['deep']) for x in trace for a in exp.task.drive.ARMS),
                  max_slip_mm=max(x[a]['drift_mm'] for x in trace for a in exp.task.drive.ARMS),
                  error_mm=max(errors),spans=separation.material.spans(nodes[143],nodes[-1]))
    return report


def summarize(rows,cfg):
    check(list(rows)==list(cfg['config']['levels_um']),'missing slots')
    ok = [r for r in rows.values() if r['verified']]
    correct = unknown = raw_correct = within = 0
    errors = []
    for r in ok:
        data = r['observation']
        y = data['prediction']
        actual = r['actual_mm']
        check(y==eye.forecast(data['samples'],cfg['calibration']['gains']) and not y['authority'] and
              r['reference']==eye.side(actual[0]-actual[1]) and r['cuts']==2 and r['steps']==415 and
              r['error_mm']<=.01 and r['min_deep']>=2 and r['max_slip_mm']<.15,'inconsistent grade')
        correct += y['side']==r['reference']
        unknown += y['side']=='unknown'
        raw_correct += y['raw']==r['reference']
        within += sum(v<=200. for v in data['ms'])
        for v in y['views']:
            if v['estimate'] is not None:
                errors.extend(abs(x-z) for x,z in zip(v['estimate'],actual,strict=True))
    return dict(attempts=len(rows),verified=len(ok),steps=sum(x['steps'] for x in ok),
                exact_cuts=2*len(ok),raw_correct=raw_correct,correct=correct,unknown=unknown,
                wrong=len(ok)-correct-unknown,estimates=len(errors),worst_mm=max(errors,default=None),
                mae_mm=sum(errors)/len(errors) if errors else None,within_200_ms=within,
                passed=correct==4 and len(errors)==16 and max(errors)<=.12,
                authority=False,qualification=False,independent_trials=0)


def score(exp,pin):
    q = exp.REPORT
    cfg = read(q/'start.json')
    check(sha(q/'lock.json')==pin and lock(q)==read(q/'lock.json') and cfg==setup(exp,cfg['physical'])
          and not (q/'scores.json').exists(),'wrong optical seal or repeated grading')
    raw = read(q/'predictions.json')
    files = read(exp.OUT/'lock.json')
    rows = {n:compare(exp,n,raw[n],files,cfg) for n in exp.SLOTS}
    summary = summarize(rows,cfg)
    check(cfg==setup(exp,cfg['physical']) and lock(q)==read(q/'lock.json'),'changed data')
    emit(q/'scores.json',rows)
    emit(q/'summary.json',dict(summary,lock=pin,scores=sha(q/'scores.json')))
    print('seal',sha(q/'summary.json'),flush=True)
