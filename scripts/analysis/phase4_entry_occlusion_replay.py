"""Same-shutter first-bite comparison. Frozen optical records precede the native material audit."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_first_bite as first
from run_phase4_first_bite import ROOT,HOME,DATA,check,sha,read,emit,bite
import phase4_entry_occlusion as optic
import phase4_continuation_view as eyes
import phase4_first_advance_audit as original
import phase4_second_session as session
from phase4_second_replay import lock

ID = 'phase4_entry_occlusion_v1'
OUT = DATA/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f0510a53a4fabfb1c6c382c13bb98f41ff4dcc1237c27e790ec75c99d3f40d12'
METHODS = ('baseline','candidate')


def population(cfg):
    groups = {}
    for group,pin in cfg['groups'].items():
        p = HOME/group
        check(sha(p/'lock.json')==pin,'changed manifest')
        files = read(p/'lock.json')
        check(sha(p/'registration.json')==files['registration.json'] and
              read(p/'registration.json')['acquisition_sources']['scripts/task/phase4_first_bite.py']
              ==sha(Path(bite.__file__)),'different arrival guard')
        for key,h in files.items():
            if key.startswith('probe_') and key.endswith('/advanced.npz'):
                groups.setdefault(h,[]).append(group+'/'+key.split('/')[0])
    return {h:sorted(v) for h,v in groups.items()}


def plan(pin):
    cfg = read(SPEC)
    check(sha(SPEC)==PIN==pin and cfg['id']==ID and not cfg['authority'],'invalid experiment')
    groups = population(cfg)
    files = [Path(__file__),*(Path(x.__file__) for x in (
        first,bite,original,first.grade,original.stage.native,session,eyes,optic,optic.eye,
        optic.eye.start,optic.chart,optic.wall,optic.station,optic.work,optic.window,
        sys.modules[first.previous.arrival.__module__])),original.stage.native.TISSUE]
    return dict(id=ID,spec=pin,groups=groups,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        calibration=optic.work.CALIBRATION,authority=False,qualification=False,independent_trials=0,
        design='Original arrival and new mask in one isolated camera process on the original 195th '
        'step. No averaging of different exposures. Original receipt and open motion unchanged. '
        'Recheck each archived advanced packet before evaluating its existing first-bite geometry. '
        'Use the historical first-bite independent thresholds of tip <0.05 mm, front <=0.40 mm, '
        'positive clearance, exactly six central connections and zero off-axis loss. Check frozen '
        'native Lua sweep at step 195. No permission, new timing claim or physical cut. '
        'Report joint two-reader wall time against 200 ms independently of acceptance.')


def predict(pin):
    start = plan(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    rows = {}
    with patch.dict(original.host.packet.VIEWS,work=original.window.VIEW),optic.channel(original.archive.constants()) as reader:
        for h,aliases in start['groups'].items():
            folder = DATA/aliases[0]
            arrays = original.frame(folder,'advanced',h)
            for a in arrays:
                a.flags.writeable = False
            reader.reset()
            shot = eyes.capture(reader,arrays)
            m = shot['result']
            check(m['bound'] and m['digest']==original.optics.fingerprint(arrays),'unbound optical reply')
            check(m['evidence'] or m['baseline']==m['candidate'],'change without measured occlusion')
            other = lambda v:{k:x for k,x in v.items() if k not in ('failed_at','entrance')}
            check(other(m['baseline'])==other(m['candidate']),'changed blade')
            if m['baseline']==m['candidate']:
                m['candidate'] = None
            else:
                m['candidate'] = {k:m['candidate'][k] for k in ('failed_at','entrance')}
            rows[h] = shot
            if len(rows)%40==0:
                print('read',len(rows),flush=True)
    check(start==plan(pin),'changed study')
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def offline(log,station,model,result):
    # The opening and the arrival pose/tip are common to both readers. Use the
    # actual recorded receipt for every interlock and skip any refused input.
    row,opened = log['advanced'],log['open']
    observed = row['call']['result']
    item = dict(result,digest=row['digest'],bound=True)
    check(all(item.get(k)==observed.get(k) for k in set(item)|set(observed)
              if k not in ('entrance','failed_at')),'changed input to blade gate')
    ticket = log['opening']['ticket']
    history = ticket['review']+ticket['exposures']
    try:
        with patch.object(first.gate,'valid',session.functional):
            basis = first.previous.arrival(row,opened,station,model,history)
        trial = dict(row,call=dict(row['call'],result=item))
        choice = bite.evaluate(lambda *args:basis,trial,opened,station,model,history)
        check(session.functional(choice,row['ms']),'invalid recorded observation')
    except (ValueError,bite.bind.fsm.Stop) as exc:
        return dict(accepted=False,reason=str(exc))
    return dict(accepted=True,tip=choice['tip'],front=choice['front_m'],change_mm=choice['change_mm'])


def grade(h,aliases,shot,model,runtime):
    group,name = aliases[0].split('/')
    p,folder = HOME/group,DATA/aliases[0]
    files = read(p/'lock.json')
    check(all(sha(folder/k)==files[name+'/'+k] for k in
              ('run.json','result.json','advanced.npz','support.npz','uncut.json')),'changed raw input')
    log = read(folder/'run.json')
    row,m = log['advanced'],shot['result']
    check(row['steps']==195 and row['digest']==m['digest'] and files[name+'/advanced.npz']==h,
          'changed exposure')
    matched = row['call']['result']==dict(m['baseline'],digest=m['digest'],bound=True)
    station = read(p/'registration.json')['station']
    samples = dict(baseline=m['baseline'],candidate=dict(m['baseline'],**(m['candidate'] or {})))
    decisions = {k:offline(log,station,model,item) if matched else
                 dict(accepted=False,reason='unreproduced archived observation') for k,item in samples.items()}
    check(log['stroke']['issued'] and log['stroke']['after']['psm2']['q']==row['q'] and
          row['jaws']==log['stroke']['after']['psm2']['joints'] and
          np.allclose(row['q'],log['open']['decision']['projection']['hypothetical_q'],atol=1.e-6,rtol=0.),
          'different approach')
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        x,u,v = raw['nodes'][194],raw['u'],raw['v']
    after = original.geo.array(log['advanced_sidecar']['tcp'],(3,4))
    before = original.geo.array(log['open_sidecar']['tcp'],(3,4))
    origin = x[0,11:13].mean(0)
    with chdir(OUT):
        _,sweep = original.stage.native.evaluate(runtime,model,after,x,read(folder/'uncut.json'),u,v)
    room = min(original.path.clearance(model,after,p,v) for p in x[3,11:13])-.30
    travel = original.path.distance(before[:,3],after[:,3])
    gap = original.path.distance(after[:,3],model.pose(np.array(row['q']))[:,3])
    physical = dict(exact=sweep['exact_three'],lost=len(sweep['lost']),off_axis=sweep['off_centre'],
                    room_mm=float(room),travel_mm=float(travel),encoder_mm=float(gap),
                    forward=bool((after[:,3]-before[:,3])@v>0.))
    for item in decisions.values():
        if item['accepted']:
            item.update(tip_mm=float(bite.distance(after[:,3],item.pop('tip'))),
                        front_mm=float(bite.distance(origin,item.pop('front'))))
    return dict(physical=physical,decisions=decisions,matched=matched,consumed=row['consumed'])


def exact(p):
    return (p['exact'] and p['lost']==6 and not p['off_axis'] and p['forward']
            and p['room_mm']>0. and .2<=p['travel_mm']<=3. and p['encoder_mm']<.01)


def verified(p,item):
    return (item['accepted'] and exact(p) and item['tip_mm']<.05 and item['front_mm']<=.40
            and item['change_mm']<.05)


def summarize(rows,reviews,start):
    groups = start['groups']
    cfg = read(SPEC)
    check(list(rows)==list(reviews)==list(groups) and groups==population(cfg),'changed packet selection')
    results = {}
    flags = {}
    digests = set()
    for h,shot in rows.items():
        m,r = shot['result'],reviews[h]
        digests.add(m['digest'])
        changed = m['candidate'] is not None
        check(shot['ms']>0. and shot['timely_200_ms']==(shot['ms']<=200.) and m['bound']
              and (not changed or m['evidence'] and set(m['candidate'])=={'failed_at','entrance'})
              and all(x['gap_mm']>3. and x['metal']>x['wall']>=3 and x['metal']+x['wall']>=8
                      for x in m['evidence']),'unsupported mask')
        a,b = (r['decisions'][k] for k in METHODS)
        check((changed or a==b) and (r['matched'] or not a['accepted'] and not b['accepted']),
              'unattributable decision')
        for method,item in zip(METHODS,(a,b),strict=True):
            if item['accepted']:
                sample = m[method] or m['baseline']
                fit = sample['entrance']['wall']
                check(sample['failed_at'] is None and 24<=fit['hidden_columns']<=32 and
                      abs(fit['fits_px'][0]-fit['fits_px'][1])<=1.5 and
                      0.<=item['change_mm']<.05 and min(item['tip_mm'],item['front_mm'])>=0.,
                      'unbound arrival')
        p = r['physical']
        old,new = verified(p,a),verified(p,b)
        flags[h] = dict(seen=any(x.split('/')[0] in cfg['seen'] for x in groups[h]),
            matched=r['matched'],mask=bool(m['evidence']),changed=changed,exact=exact(p),
            baseline=a['accepted'],candidate=b['accepted'],baseline_verified=old,candidate_verified=new,
            baseline_false=a['accepted'] and not old,candidate_false=b['accepted'] and not new,
            new_false=b['accepted'] and not new and not a['accepted'],gain=new and not old,
            loss=old and not new,refused=a['accepted'] and not b['accepted'],timely=shot['timely_200_ms'])
    for name,seen in (('examined',True),('remaining',False),('all',None)):
        keys = [h for h,f in flags.items() if seen is None or seen==f['seen']]
        totals = {k:sum(int(flags[h][k]) for h in keys) for k in next(iter(flags.values())) if k!='seen'}
        results[name] = dict(samples=len(keys),**totals)
    return dict(batches=len(cfg['groups']),records=sum(map(len,groups.values())),distinct=len(digests),
                results=results,authority=False,independent_trials=0,qualification=False)


def score(pin):
    def verify():
        s = read(OUT/'start.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
              and not (OUT/'scores.json').exists() and s==plan(PIN),'unbound predictions')
        return s
    start = verify()
    rows = read(OUT/'predictions.json')['rows']
    model = original.reach.constants()[0]
    runtime = original.stage.native.LuaRuntime()
    reviews = {}
    for h,aliases in start['groups'].items():
        reviews[h] = grade(h,aliases,rows[h],model,runtime)
        if len(reviews)%40==0:
            print('verified',len(reviews),flush=True)
    report = summarize(rows,reviews,start)
    check(verify()==start,'changed comparison')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply study seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
