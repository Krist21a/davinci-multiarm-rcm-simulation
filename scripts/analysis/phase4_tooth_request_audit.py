"""Exercise the isolated first-burst reader on paired stationary shutter sequences."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_tooth_channel as channel
from phase4_tooth_channel import reader
import phase4_tooth_views_audit as paired
from phase4_tooth_views_audit import ROOT,HOME,DATA,SLOTS,trial,read,sha,emit,check,study
from phase4_reacquire_audit import frame,live,replay,bridge,wide,instant,task,lock,compact

ID = 'phase4_tooth_request_v1'
OUT = DATA/ID
OLD = trial.prior.ID
CURRENT = trial.ID
CASES = ('initial','after','prior_after')
MASKS = ('left_hd','right_wide')


def plan(pin):
    cfg = read(reader.SPEC)
    gains,radii = reader.calibration()
    check(pin==reader.PIN and cfg['id']==ID and gains==read(HOME/trial.parent.ID/'audit/start.json')['calibration']['gains']
          and radii==read(HOME/study.vision.history.ID/'start.json')['radii'],'changed optical calibration')
    for g,k in ((OLD,'original'),(CURRENT,'acquisition')):
        p = HOME/g/'audit'
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[k]==sha(DATA/g/'audit/summary.json') and
              sha(p/'scores.json')==s['scores'] and sha(p/'lock.json')==s['lock'] and
              read(p/'lock.json')['start']==sha(p/'start.json') and
              sha(HOME/g/'lock.json')==read(p/'start.json')['physical']==sha(DATA/g/'lock.json'),
              'different witness')
    v = HOME/study.vision.ID
    check(sha(v/'summary.json')==cfg['allocation'] and read(v/'summary.json')['scores']==sha(v/'scores.json')
          and read(v/'lock.json')==lock(study.vision.OUT),'different comparison')
    paths = [Path(__file__),reader.SPEC,*(Path(m.__file__) for m in
             (channel,reader,reader.native,reader.bounds,reader.direction,reader.separation,
              reader.separation.shaft,reader.separation.jaw,bridge.transverse,paired.optics,wide)),
             ROOT/'scripts/task/phase4_recovery_hold.py',ROOT/'scripts/vision/phase4_uneven_response.py']
    return dict(id=ID,spec=pin,sources=cfg,sets=list(CASES),masks=list(MASKS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False,independent_trials=0,
                design='Rebuild from seven images without assigned amplitudes or previous plans. '
                'Test pre-return 414/415 in the latest four acquisitions and post-return 483/484 '
                'in both the latest and prior four. Omit duplicate pre-return exposures. First '
                'burst only. Require two direct pull decisions, optical separation intervals and '
                'two stable native estimates. Preserve missing data, overshoot and no-pull stops. '
                'Mask the second current left HD or right wide field in the four pre-return pairs. '
                'Check image binding and abstention. Compare first-burst estimates to actual travel '
                'only after sealing. Verify all three material widths before interpreting requests. '
                'No later request, confirmation, movement, release or cut. Timing includes the '
                'new worker and serialization but excludes existing width checks and acquisition.')


def images(folder,files,d,key,j):
    k = 'split_wide_'+str(j)
    a,b = d[key],d[k]
    at = instant(b)
    task.camera.check_proof(b['before'],at,b['before']['target'])
    hd = frame(folder,files,d,key)
    full = wide.load(folder,files,k)
    check(b['before']==b['after'] and b['serial']==j and b['lens']['restored']
          and b['lens']['original']==b['lens']['final'] and b['hd']==key and b['paired_digest']==a['digest']
          and at.tick==a['steps'] and at.stamp==a['stamp'] and
          b['digest']==reader.separation.fingerprint(full),'wrong simultaneous pair')
    return hd,full


def blind(pairs,kind):
    # Remove photons in one field, retain the depth and all other measurements.
    check(kind in MASKS,'unknown occlusion')
    a,b = pairs[-1]
    if kind=='left_hd':
        hd = a[0].copy()
        hd[:,:hd.shape[1]*3//4] = 0
        a = (hd,*a[1:])
    else:
        rgb = b[0].copy()
        rgb[:,rgb.shape[1]//2:] = 0
        b = (rgb,*b[1:])
    return [*pairs[:-1],(a,b)]


def observe(g,n,ask):
    folder = DATA/g/n
    files = read(HOME/g/'lock.json')
    check(sha(folder/'run.json')==files[n+'/run.json'],'changed camera log')
    d = read(folder/'run.json')
    loaded = frame(folder,files,d,'arrival')
    axis = d['observations']['arrival']['call']['result']
    reference,old = live.measurement(ask,None,loaded)
    check(old['reply']==d['hold']['arrival']['reply'] and old['ids']==d['hold']['arrival']['ids']
          and d['observations']['arrival']['steps']==144 and d['second_park']['steps']==353,
          'different reference')
    park = images(folder,files,d,'second_park',0)
    def request(shots):
        ids = [axis['digest']]+[reader.separation.fingerprint(a) for p in shots for a in p]
        return channel.image_pair(axis,loaded,old['reply'],shots,ids)
    output = {}
    with bridge.transverse.optical.channel() as host:
        measure = bridge.transverse.combined(host,loaded,axis)
        for j in ([0,2] if g==CURRENT else [2]):
            tag = 'prior_after' if g==OLD else 'after' if j else 'initial'
            seq = [park]
            events = []
            first = d['recovery_'+str(j)]
            for i in (j,j+1):
                name = 'recovery_'+str(i)
                row = d[name]
                check(row['steps']==(483 if j else 414)+i-j and row['arms']==first['arms'] and
                      row['before']==row['after'] and row['before']['closed'] and row['before']['parked']
                      and row['before']['closures']==2 and row['before']['epoch']==(63 if j else 30),
                      'not a stationary closed observation')
                seq.append(images(folder,files,d,name,i+1))
                _,event = measure(ask,reference,seq[-1][0])
                events.append(event)
            visual,ms = request(seq)
            result = channel.first_request(visual,events,old['ids'][0])
            masks = {}
            if j==0:
                for kind in MASKS:
                    altered,_ = request(blind(seq,kind))
                    check(sum(a!=b for a,b in zip(altered['images'],visual['images'],strict=True))==1,
                          'invalid mask experiment')
                    masks[kind] = dict(estimate=altered['estimate'],images=altered['images'])
            output[tag] = dict(visual=visual,decision=result,ms=ms,masks=masks,
                               holds=[compact(e) for e in events])
    return output


def predict(pin):
    cfg = plan(pin)
    rows = {}
    with (trial.optics(),trial.route.development(),patch.dict(replay.old.host.packet.VIEWS,work=replay.old.window.VIEW),
          live.instruments() as (ask,chart)):
        for n in SLOTS:
            rows[n] = {**observe(CURRENT,n,ask),**observe(OLD,n,ask)}
            print(n,'observed',flush=True)
    check(cfg==plan(pin),'changed calibration')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows):
    before = read(HOME/study.vision.ID/'scores.json')['plans']
    results = {}
    for n,batch in rows.items():
        results[n] = {}
        for g in (CURRENT,OLD):
            witness = read(HOME/g/'audit/scores.json')[n]
            check(witness['verified'],'unverified physical history')
            path = DATA/g/n/'support.npz'
            key = read(HOME/g/'lock.json')[n+'/support.npz']
            check(sha(path)==key,'changed material')
            with np.load(path,allow_pickle=False) as f:
                tcp,x,u = f['tcp'],f['nodes'],f['u']
            check(sha(path)==key and len(tcp)==len(x)==516,'incomplete history')
            for name in (CASES[:2] if g==CURRENT else CASES[2:]):
                r = batch[name]
                initial = name=='initial'
                t = 414 if initial else 483
                ids = witness['observation']['paired']
                v = r['visual']
                check(v['images']==(ids[:7] if initial else ids[:3]+ids[7:]),'unmatched visual inputs')
                if initial:
                    check(v['wide']==before[n]['original'] and v['estimate']==before[n]['proposal'],
                          'different optical allocation')
                else:
                    for a,s in zip(r['holds'],witness['observation']['observed'][0]['shots'],strict=True):
                        check(all(a[k]==b for k,b in s['hold'].items() if k!='timing'),'changed existing veto')
                spans = [study.ref.material.spans(x[143],x[k-1]) for k in (t,t+1)]
                mm = (1000.*((tcp[t-1,:,:,3]-tcp[352,:,:,3])@u)*[1.,-1.]).tolist()
                results[n][name] = dict(spans=spans,mm=mm)
    return results


def summarize(rows,physical):
    check(list(rows)==list(physical)==list(SLOTS),'missing cases')
    counts = {}
    for name in CASES:
        a = counts[name] = dict(pairs=0,allocated=0,first=0,both_inward=0,wrong_first=0,
                                mask_attempts=0,masked_allocations=0,timely_200_ms=0)
        for n,batch in rows.items():
            check(list(batch)==list(physical[n])==list(CASES),'missing series')
            x,y = batch[name],physical[n][name]
            obs,decision = x['visual'],x['decision']
            data = y['spans']
            inward = all(all(v['action']=='would_pull' for v in r.values()) for r in data)
            request = decision['first_mm'] is not None
            check(len(data)==2 and not decision['authority'] and not obs['authority']
                  and list(x['masks'])==(list(MASKS) if name=='initial' else [])
                  and request==(decision['reason']=='first_only'),'changed decision')
            if request:
                check(decision['first_mm']==[v*12./30. for v in obs['estimate']['mm']]
                      and all(h['action']=='would_pull' for h in x['holds']),'unverified support')
            a['pairs'] += 1
            a['first'] += int(request)
            a['both_inward'] += int(inward)
            a['wrong_first'] += int(request and not inward)
            a['allocated'] += int(obs['estimate'] is not None)
            a['mask_attempts'] += len(x['masks'])
            a['masked_allocations'] += sum(v['estimate'] is not None for v in x['masks'].values())
            a['timely_200_ms'] += int(x['ms']<=200.)
    return dict(results=counts,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan(reader.PIN)
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT)
          and cfg==read(OUT/'start.json') and not (OUT/'scores.json').exists(),'changed or repeated')
    rows = read(OUT/'predictions.json')
    physical = grade(rows)
    s = summarize(rows,physical)
    check(cfg==plan(reader.PIN) and read(OUT/'lock.json')==lock(OUT),'changed receipts')
    emit(OUT/'scores.json',dict(rows=rows,physical=physical))
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected specification or forecast seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
