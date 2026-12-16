"""Explain four sealed native READ rejections. Never issue a new reading or action."""
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import numpy as np

import phase4_first_review_pixels as pixels
from phase4_first_review_pixels import trial,HOME,read,sha,check,emit,SLOTS

ID = 'phase4_primary_witness_v1'
OUT = trial.DATA/ID
ROOT = trial.ROOT
WORKER = ROOT/'scripts/learn/phase4_primary_witness.py'
BASE = HOME/trial.ID/'audit'
RAW = '70ce98ee4b2c0e78628ed1481f657e8769e19c730fac48141b1d8de909158515'
REPORT = '938a688a18d7ca2d6ac0248a4cd5c1ecfa97c9fc1bcc5f11beab4dc7d44958d9'
ROLES = ('pair','second')
CUES = ('lip_0','lip_1','apex')


def registration():
    parent = pixels.registration(RAW)
    sources = parent['sources'].copy()
    dependencies = ['phase4_wide_landmarks','s2q3_refdiag_tap_v1','s2q3_refdiag_worker_v1',
                    's2q2_optics_v1','s2q2_pipe_v1','s2c_online_perception_v1','s2c_optical_assets_v1',
                    's2u3b1_slit_reader_v5_1','s2u3b_slit_net_v5','s2u3b_slit_reader_v5',
                    's1b_reader_v4_1','s1b_reader_v3_1','s2u3b1_planes']
    for path in [Path(__file__),WORKER,Path(pixels.__file__),
                 *(WORKER.with_name(m+'.py') for m in dependencies)]:
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
    check(sha(BASE/'summary.json')==REPORT and sha(trial.REPORT/'summary.json')==REPORT,
          'different live comparison')
    return dict(id=ID,physical=RAW,summary=REPORT,slots=SLOTS,roles=list(ROLES),sources=sources,
                method='All four known first-review v2 pairs. Use the original fixed response, depth, '
                       '512x512 crop, focal length, network and committed first-frame token. '
                       'No reference swaps, adaptation, retries or new permissions. Record the three '
                       'landmark heat and visibility logits separately (both must be positive), six '
                       'bilateral stations, cycle <=1.5 px, paired mask and fitted depth checks. '
                       'Count predicted opening pixels on either side of 170 mm for diagnosis only. '
                       'Seal outputs before comparing with live results and clock records.',
                criteria='Require an exact geometry reason and intact flag match on all eight images. '
                         'Attribute the earliest failed gate without reinterpreting later gates. '
                         'Partition each recorded wall clock into acquisition before decoding, '
                         'processing including decoding, protection sampling and remaining time. '
                         'Keep overlapping acquisition and processing clocks separate. Record the '
                         'optimistic arithmetic of removing all processing or all remaining time '
                         'individually at fixed other costs. Never credit these estimates as measured '
                         'latencies. Preserve the full 200 ms deadline on all eight actual visits.',
                authority=False,qualification=False,new_families=0)


def log_for(name,lock):
    folder = trial.OUT/name
    file = folder/'run.json'
    check(sha(file)==lock[name+'/run.json'],'changed trial manifest')
    return folder,read(file)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    sensor = trial.sensor
    host = trial.bind.host
    lock = read(trial.OUT/'lock.json')
    rows = {}
    seen = set()
    with (patch.object(sensor,'OUT',trial.OUT),patch.dict(sensor.packet.VIEWS,trial.camera.VIEWS),
          sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask):
        for name in SLOTS:
            folder,log = log_for(name,lock)
            crops,hashes = [],[]
            for key,role in zip(pixels.VIEWS,ROLES,strict=True):
                pair = log[role]
                rgb,z,_ = sensor.load(folder,key,1,'wide',pair['frames'],lock)
                rgb = trial.bind.response.mapped(rgb)
                digest = host.optics.fingerprint((rgb,z))
                check(digest==pair['wide_hash'] and digest not in seen and pair['pose']==[0,4.5,.088]
                      and pair['wide']['focal']==host.K[2],'stale or changed input')
                seen.add(digest)
                hashes.append(digest)
                crops.append((rgb[224:736,384:896],z[224:736,384:896]))
            observations = ask(host.K[2],crops)
            rows[name] = {role:dict(digest=d,observation=obs)
                          for role,d,obs in zip(ROLES,hashes,observations,strict=True)}
    check(registration()==plan,'changed observer')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def explain(row):
    logits,peaks = np.asarray(row['visibility']),np.asarray(row['heat'])
    check(logits.shape==peaks.shape==(15,) and np.isfinite([logits,peaks]).all(),'bad logits')
    visible = (logits>0.)&(peaks>0.)
    check(row['visible']==visible[:3].tolist() and row['seen']==visible[3:].reshape(6,2).all(1).tolist()
          and 0<=row['near']+row['far']<=row['opening'],'different visibility')
    missing = {key:[tag for tag,v in (('heat',peaks[i]),('visibility',logits[i])) if v<=0.]
               for i,key in enumerate(CUES) if not visible[i]}
    causes = {}
    for i in range(6):
        cycle = row['cycle'][i]
        good = len(cycle)==2 and all(x is not None and 0.<=x<=1.5 for x in cycle)
        check(row['cycle_ok'][i]==good,'changed cycle check')
        lost = [k for k in ('seen','cycle_ok','paired') if not row[k][i]]
        if row['valid'][i]:
            check(not lost and row['lifted'][i] is not None,'unfounded bank support')
        else:
            causes[str(2*i)] = lost or ['depth_fit']
    ids = np.flatnonzero(row['valid'])
    enough = len(ids)>=3 and ids[0]<=1
    return dict(missing=missing,failed_stations=causes,valid_stations=(ids*2).tolist(),
                stage='station' if not enough else 'landmark' if missing and
                row['reason']=='invisible_lips_or_apex' else 'other',
                opening=row['opening'],far=row['far'],near=row['near'])


def partition(pair):
    calls = [pair['wide']['ready_to_reply_ms'],pair['narrow']['ready_ms']]
    raw,overlap = [],[]
    check(len(pair['acquisition_ms'])==2 and len(pair['guards']) in (5,6),'incomplete visit')
    for i,key in enumerate(('wide','narrow')):
        frame = pair['frames'][key]
        parts = frame['parts_ns']
        check(len(parts)==4 and all(type(t) is int and t>=0 for t in parts) and
              abs(sum(parts)*1.e-6-frame['acquisition_ms'])<1.e-6 and
              frame['acquisition_ms']==pair['acquisition_ms'][i],'changed acquisition clock')
        raw.append(sum(parts[:2])*1.e-6)
        overlap.append(sum(parts[2:])*1.e-6)
    sampling = [g['sample']['ns'] for g in pair['guards']]
    check(all(type(t) is int and t>=0 for t in sampling),'invalid protection duration')
    guards = sum(sampling)*1.e-6
    processing = pair['processing_ms']
    wall = pair['elapsed_ms']
    other = wall-sum(raw)-processing-guards
    check(abs(processing-sum(calls))<1.e-6 and all(a>=b>=0. for a,b in zip(calls,overlap))
          and 0.<=other<=wall and all(np.isfinite([wall,processing,other])),'overcounted clock')
    return dict(wall=wall,acquire=sum(raw),processing=processing,sampling=guards,other=other,
                overlap=sum(overlap),without_processing=wall-processing,without_other=wall-other,
                optical_only=sum(raw)+processing,raw=raw,calls=calls)


def summarize(scores):
    check(list(scores)==SLOTS and all(list(s)==list(ROLES) for s in scores.values()),'incomplete series')
    rows = [r for seq in scores.values() for r in seq.values()]
    check(len({r['digest'] for r in rows})==8,'duplicated wide exposure')
    current = [s['second'] for s in scores.values()]
    clocks = {}
    for k in ('wall','acquire','processing','sampling','other','overlap','without_processing',
              'without_other','optical_only'):
        times = [r['ms'][k] for r in rows]
        clocks[k] = dict(min=min(times),median=median(times),max=max(times),within=sum(v<=200. for v in times))
    return dict(matched=sum(r['matched'] for r in rows),accepted=sum(r['accepted'] for r in current),
                stations=sum(r['stage']=='station' for r in current),
                landmarks=sum(r['stage']=='landmark' for r in current),
                missing={c:sum(c in r['missing'] for r in current) for c in CUES},
                ms=clocks,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')} and
          registration()==read(OUT/'start.json'),'wrong seal')
    lock = read(trial.OUT/'lock.json')
    report = read(BASE/'summary.json')
    check(report['physical']==RAW and report['scores']==sha(BASE/'scores.json')
          and report['second_matched']==report['verified_bites']==4,'wrong live study')
    rows = read(OUT/'predictions.json')
    scores = {}
    for name,series in rows.items():
        _,log = log_for(name,lock)
        output = scores[name] = {}
        for role,item in series.items():
            pair = log[role]
            row = item['observation']
            original = pair['wide']
            check(item['digest']==pair['wide_hash'] and original['attempt_at_pause']==1
                  and original['retry_cause'] is None and original['reference'] is (role=='pair')
                  and log['pair']['committed'] is True,'changed READ binding')
            matched = row['reason']==original['reason'] and row['intact'] is (original['action']=='UNCUT')
            output[role] = dict(explain(row),digest=item['digest'],reason=row['reason'],matched=matched,
                                accepted=pair['accepted'],ms=partition(pair))
    totals = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(totals,lock=pin,scores=sha(OUT/'scores.json')))
    print(totals,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
