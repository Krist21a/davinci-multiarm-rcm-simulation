"""Compare D2_train and actual P1 first cuts. This is a paired diagnosis, never a controller."""
from collections import Counter
from io import BytesIO
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import numpy as np

import phase4_primary_witness_replay as prior
from phase4_primary_witness_replay import ROOT,trial,HOME,read,sha,check,emit,SLOTS,ROLES
import phase4_wide_edges as edge

ID = 'phase4_wide_domain_v1'
OUT = trial.DATA/ID
WORKER = ROOT/'scripts/learn/phase4_wide_domain_worker.py'
D2 = HOME/'markerless_stage2_v1/s2u3b_v1/train_cache.json'
CACHE = trial.DATA/'markerless_stage2_models_v1/u3b/train_cache'
TRAIN = 'f07127d2e62985e4bc505d3316bb4f5a339f56c7ffe8f4281e5c0c2c839d2134'
PREVIOUS = {
    'phase4_first_review_v2':prior.REPORT,
    'phase4_review_pipeline_v1':'d1ab1074a69ea43a4619f491567cec573fba95f80910e512fefbb0c86a88a54a',
    'phase4_span_live_v1':'4c31ae6a8d5cc768d380f0373a3acc94e7b5857bca49df2d810a74f306c786fc',
}
MODES = ('native','edge')
F = trial.bind.host.K[2]


def registration():
    base = prior.registration()
    check(sha(D2)==TRAIN and len(read(D2)['rows'])==160,'wrong training index')
    paths = [Path(__file__),WORKER,Path(edge.__file__),D2,Path(prior.__file__),
             HOME/'markerless_stage2_v1/s2c_closed_loop_v1/optical_deployment.json']
    paths.extend(WORKER.with_name(k+'.py') for k in ('s2u3b1_scale','s2u3b_uncertainty_conformal_v5',
                 's2u3b_train_cache','s2u3b_train_v5','s2u3a_sensors_v1','render_twin_unprinted'))
    for key,digest in PREVIOUS.items():
        root = HOME/key
        summary = read(root/'audit/summary.json')
        check(sha(root/'audit/summary.json')==digest and summary['scores']==sha(root/'audit/scores.json')
              and summary['physical']==sha(root/'lock.json')==sha(trial.DATA/key/'lock.json')
              and summary['lock']==sha(root/'audit/lock.json'),'different live history')
        paths += [root/(k+'.json') for k in ('lock','audit/summary','audit/lock','audit/scores')]
    sources = base['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed measurement')
    return dict(id=ID,sources=sources,train=TRAIN,batches=PREVIOUS,slots=SLOTS,methods=list(MODES),
                design='Use all 160 D2_train HD sequences with their own review_closed_ref and first '
                       'review_closed, chosen by role only. No D2_cal, D2_val, qualification or holdout '
                       'input. Compare with the 12 known P1 slots including one pre-opening interruption. '
                       'There must be 11 complete pairs. Never invent a missing exposure. Use current '
                       'response 0.6 on live wide, training RGB as recorded. Bind each 512-pixel native '
                       'crop to its source. Send RGB, noisy Z and focal only. Compute both diagnostics '
                       'independently, even on a failed reference, with no commitment, action or retry. '
                       'Native is the unmodified feature input. Edge simulates only the training 3 mm '
                       'neighbor discontinuity rule on observed noisy Z for network features. All geometry '
                       'and occlusion tests use every original return in BOTH cases. Never fill missing Z. '
                       'Seal predictions before reading training masks, landmark flags or grading outcomes.',
                gates='Match the original native status, reason and interval on all 22 paired live '
                      'exposures. Record first-view support separately. For a joint optical match require '
                      'UNCUT then BELOW_CERT, <=0.80 mm error, interval containing the structural prefix '
                      'and both measured calls within 200 ms. At least 11/11 existing pairs for any '
                      'further consideration. The missing pair stays a failure against 12. Describe '
                      'training by actual prefix after sealing, including all 2 and 3 mm first cuts. '
                      'Summarize opening area, missing and near/far support, minimum landmark heat, '
                      'valid bilateral stations and bank color. No fit or claim of generalization. '
                      'Worker timing includes diagnostic decoding, excludes camera and transfer.',
                new_families=0,authority=False,qualification=False)


def archive(row):
    i = row['index']
    rec = row['views']['hd']
    check(type(i) is int and 0<=i<160 and rec['name']==f'ep{i:05d}_hd.npz','wrong training member')
    raw = (CACHE/rec['name']).read_bytes()
    check(sha256(raw).hexdigest()==rec['sha256'],'training file changed')
    return np.load(BytesIO(raw),allow_pickle=False)


def indices(row):
    keys = row['roles']
    a,b = keys.index('review_closed_ref'),keys.index('review_closed')
    check(keys.count('review_closed_ref')==1 and a<b,'missing or out of order')
    return [a,b]


def training(row):
    ids = indices(row)
    with archive(row) as data:
        k = data['k'][ids]
        check(np.allclose(k,[[F,F,255.5,255.5]]*2,atol=.001,rtol=0.),'different HD lens')
        return list(zip(data['rgb'][ids],data['z'][ids],strict=True))


def live(key,name):
    sensor = trial.sensor
    root = trial.DATA/key
    lock = read(root/'lock.json')
    folder = root/name
    check(sha(folder/'run.json')==lock[name+'/run.json'],'unbound logs')
    log = read(folder/'run.json')
    check('pair' in log and ('second' not in log)==(key=='phase4_review_pipeline_v1' and name=='probe_0_0'),
          'changed exposure count')
    images = []
    with patch.object(sensor,'OUT',root),patch.dict(sensor.packet.VIEWS,trial.camera.VIEWS):
        for tag,role in zip(prior.pixels.VIEWS,ROLES,strict=True):
            if role not in log:
                break
            event = log[role]
            rgb,z,_ = sensor.load(folder,tag,1,'wide',event['frames'],lock)
            im = trial.bind.response.mapped(rgb)
            check(event['pose']==list(trial.bind.fsm.REVIEW) and event['wide']['focal']==F and
                  trial.bind.host.optics.fingerprint((im,z))==event['wide_hash'],'wrong camera input')
            images.append(tuple(np.ascontiguousarray(x[224:736,384:896]) for x in (im,z)))
    return images,log


def fingerprint(images):
    return [trial.bind.host.optics.fingerprint(frame) for frame in images]


def process(ask,images):
    pins = fingerprint(images)
    check(1<=len(pins)<=2 and len(set(pins))==len(pins),'duplicate exposure')
    if len(pins)==1:
        return dict(source=pins,observations=None)
    result = ask(F,images)
    check(list(result)==list(MODES) and all(len(v)==2 for v in result.values())
          and pins==fingerprint(images),'invalid optical reply')
    return dict(source=pins,observations=result)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    data = dict(train=[],live={})
    sensor = trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for key in PREVIOUS:
            data['live'][key] = {n:process(ask,live(key,n)[0]) for n in SLOTS}
            print('paired',key,flush=True)
        for i,row in enumerate(read(D2)['rows']):
            check(i==row['index'],'changed training order')
            data['train'].append(process(ask,training(row)))
            if (i+1)%40==0:
                print('training pairs',i+1,flush=True)
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(pred,mm):
    ref,post = pred
    pix = post['pixels']
    area = pix['aperture']
    check(area==pix['near']+pix['far']+pix['missing'] and 0<=pix['missing']<=pix['input_missing']<=area
          and 0.<=pix['tile_missing']<=pix['input_tile_missing']<=1.,'invalid depth accounting')
    value = post['mm']
    timed = all(0.<x['ms']<=200. for x in pred)
    intact = ref['status']=='UNCUT'
    known = post['status']=='BELOW_CERT'
    accurate = bool(known and abs(value-mm)<=.80 and post['interval'][0]<=mm<=post['interval'][1])
    return dict(pix,ref=intact,ref_reason=ref['reason'],below=known,mm=value,accurate=accurate,
                timed=timed,joint=bool(intact and accurate and timed),reason=post['reason'],
                heat=min(post['heat']),visible=all(post['visible']),stations=sum(post['valid']))


def stats(rows):
    check(rows,'no observations')
    n = sum(r['aperture'] for r in rows)
    medians = {k:median([r[k] for r in rows]) for k in
               ('aperture','tile_missing','input_tile_missing','heat','stations','bank')}
    colors = [r['bank_rgb'] for r in rows if r['bank_rgb'] is not None]
    return dict(n=len(rows),median=medians,median_rgb=np.median(colors,axis=0).tolist() if colors else None,
                total_opening=n,depth={k:sum(r[k] for r in rows) for k in ('missing','input_missing','near','far')},
                reasons=dict(Counter(r['reason'] or 'measured' for r in rows)),
                **{k:sum(r[k] for r in rows) for k in ('ref','below','accurate','visible','timed','joint')})


def summarize(rows):
    check(list(rows['live'])==list(PREVIOUS) and all(list(g)==SLOTS for g in rows['live'].values())
          and len(rows['train'])==160 and all(row['index']==i for i,row in enumerate(rows['train'])),
          'lost data')
    field = [r for group in rows['live'].values() for r in group.values() if r]
    train = rows['train']
    check(len(field)==11 and rows['live']['phase4_review_pipeline_v1']['probe_0_0'] is None
          and all(t['matched']==2 for t in field) and all(t['prefix']==3 for t in field)
          and Counter(r['prefix'] for r in train)=={2:84,3:76},'unmatched outcomes')
    out = {}
    for key,group in [('train2',[r for r in train if r['prefix']==2]),
                      ('train3',[r for r in train if r['prefix']==3]),('live3',field)]:
        info = out[key] = {m:stats([r[m] for r in group]) for m in MODES}
        if group is not field:
            info.update(labeled_visible=sum(t['truth']['visible'] for t in group),
                        labeled_area_median=median([t['truth']['area'] for t in group]),
                        labeled_total=sum(t['truth']['area'] for t in group),
                        labeled_missing=sum(t['truth']['missing'] for t in group))
    return dict(out,matched=sum(t['matched'] for t in field),missing=1,slots=12,
                all_pairs=[k for k in MODES if out['live3'][k]['joint']==11],
                new_families=0,qualification=False,authority=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')} and
          read(OUT/'start.json')==registration(),'different prediction seal')
    data = read(OUT/'predictions.json')
    rows = dict(train=[],live={})
    for row,pred in zip(read(D2)['rows'],data['train'],strict=True):
        i = indices(row)[1]
        mm = row['prefix'][i]
        with archive(row) as a:
            xy = indices(row)
            rgb,z = a['rgb'][xy],a['z'][xy]
            check(fingerprint(list(zip(rgb,z,strict=True)))==pred['source'],'different training pair')
            mask = a['mask'][i]==1
            truth = dict(visible=bool(a['ok'][i,:3].all()),area=int(mask.sum()),
                         missing=int((z[1][mask]==0.).sum()))
        rows['train'].append(dict(index=row['index'],prefix=mm,truth=truth,
                                  **{k:grade(pred['observations'][k],mm) for k in MODES}))
    for key,group in data['live'].items():
        witnesses = read(HOME/key/'audit/scores.json')
        out = rows['live'][key] = {}
        for name,record in group.items():
            pair,log = live(key,name)
            check(fingerprint(pair)==record['source'],'substituted live exposure')
            packets = record['observations']
            if len(pair)==1:
                check(packets is None and not witnesses[name]['bite'],'invented follow-up')
                out[name] = None
                continue
            measured = witnesses[name]['bite']
            check(measured['passed'] and measured['exact_three'] and measured['edges']['prefix_rows']==3,
                  'changed first bite')
            matched = 0
            for role,item in zip(ROLES,packets['native'],strict=True):
                original = log[role]['wide']
                matched += (item['status']==original['raw_action'] and item['reason']==original['reason']
                            and item['interval']==original['interval_mm'] and item['mm']==original['s_hat_mm'])
            out[name] = dict(prefix=3,matched=matched,**{k:grade(packets[k],3) for k in MODES})
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
