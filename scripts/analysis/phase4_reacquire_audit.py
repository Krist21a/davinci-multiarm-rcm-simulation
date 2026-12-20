"""Re-read parked views in isolation, then verify the actual two-bite acquisition and all support steps."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_reacquire_v1 as trial
from run_phase4_reacquire_v1 import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,task,source
from phase4_uneven_views_audit import stress
from phase4_support_resume_audit import live,replay,bridge
from phase4_resume_replay import instant,wide
from phase4_optical_split_audit import lock
import phase4_reacquire_optics as eye

OUT = trial.REPORT
BEFORE = trial.parent
TICKS = task.TICKS
PAIRS = [(2,3),(4,5),(6,7)]
MODES = eye.MODES


def plan(pin):
    p = trial.OUT
    check(pin==sha(p/'lock.json') and trial.seal()==read(p/'lock.json') and
          trial.registration()==read(p/'registration.json'),'unsealed photometry')
    design = read(HOME/source.ID/'start.json')
    paths = [Path(__file__),*(Path(m.__file__) for m in (eye,eye.fit,eye.path,eye.direction,eye.adjustment,
             live.eyes,replay,wide,task.camera,bridge.transverse,bridge.transverse.optical,stress,source.ref.material))]
    return dict(id=trial.ID,physical=pin,spec=trial.PIN,parent=sha(BEFORE.OUT/'lock.json'),cases=design['cases'],
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},methods=list(MODES),
                ticks=list(TICKS),authority=False,qualification=False,independent_trials=0,
                design='Acquire the parked prefix by re-reading the WORK images. Check the previous '
                'nominal control against the original chart, hold readout and approach. Only ticks '
                '483 and 484 supply proposals. At 499/500 and 515/516 measure stability separately. '
                'Use the intact optical reference, a new common blade direction and the unchanged '
                'third-stroke lever, IK, clearance and 2 mm budget. Compare camera positions, same-frame '
                'tip-relative positions and the latter with equal intact/local transverse weighting. '
                'Record pairwise repeatability on the original optical axes, encoder discrepancy and '
                'the diameter of the proposed endpoints, without fitting a threshold. Retain absent '
                'observations and every HD or transverse veto. Grade measurements only '
                'after sealing. Check two historical closures and contacts through 516 and all paired '
                'readbacks. No third closure, release or optical authorization. Independent physical '
                'counterfactuals must count any extra or missing edge and every span failure.')


def frame(folder,files,d,key):
    row = d['observations'][key] if key in ('arrival','settled') else d[key]
    pixels = replay.old.frame(folder,key,files[folder.name+'/'+key+'.npz'])
    check(replay.old.optics.fingerprint(pixels)==row['digest'] and np.array_equal(pixels[1]>0,pixels[2]),
          'unbound WORK frame')
    for x in pixels:
        x.flags.writeable = False
    return pixels


def compact(event):
    x = event['reply']['current']
    a = x['baseline']['measurement']
    b = x['transverse']['result']['guarded']
    return dict(ids=event['ids'],images=x['transverse']['ids'],mode=x['mode'],hd=a,transverse=b,
                action=x['measurement']['action'],timing=event['timing'],
                normal=x['mode']=='baseline' and a['action']==b['action']==x['measurement']['action']=='in_band')


def pair(folder,files,d,batch,indices,ask,chart,combined,reference,control=False):
    shots,frames,rows = [],[],[]
    for i in indices:
        key = 'recovery_'+str(i)
        raw = d[key]
        pixels = frame(folder,files,d,key)
        _,event = combined(ask,reference,pixels)
        check(event['ids'][0]==d['hold']['arrival']['ids'][0] and
              event['reply']['current']['transverse']['ids']==[d['observations']['arrival']['digest'],raw['digest']],
              'changed reference')
        chart.reset()
        image = live.eyes.capture(chart,pixels)
        if control:
            check(image['result']==d['resume']['images'][key]['result'] and
                  event['reply']==raw['event']['reply'] and event['ids']==raw['event']['ids'],
                  'nonreproducible nominal reading')
        evidence = {k:raw[k] for k in ('digest','steps','stamp','shutter','q','jaws')}
        check(image['result']['digest']==evidence['digest'] and raw['arms']['psm2']['q']==evidence['q']
              and evidence['jaws']==[0.,0.],'unbound closed blade')
        evidence['consumed'] = True  # Consumed by this offline observer only.
        rows.append(evidence)
        shots.append(dict(observation=image,hold=compact(event),record=evidence))
        frames.append(image)
    original = d['observations']['settled']
    anchor = {k:original[k] for k in ('consumed','digest','stamp','steps','shutter','jaws')}
    anchor['call'] = {'result':original['call']['result']}
    result = eye.propose(frames,rows,anchor,batch['station'],
                         *bridge.first.reach.constants()[:2],batch['binding']['settings'])
    if control:
        p = result['approach']
        check(p is not None and dict(p,serial=20,auxiliary_serial=p['serial'])==d['resume']['plan'],
              'different nominal approach')
    return dict(shots=shots,anchor=anchor,geometry=result,normal=all(x['hold']['normal'] for x in shots))


def observe(folder,files,batch,ask,chart,control=False):
    check(sha(folder/'run.json')==files[folder.name+'/run.json'],'changed camera manifest')
    d = read(folder/'run.json')
    pairs = [(0,1)] if control else PAIRS
    if not all(folder.name+'/recovery_'+str(i)+'.npz' in files for ab in pairs for i in ab):
        check(not control,'incomplete nominal control')
        return []
    frame(folder,files,d,'settled')
    pixels = frame(folder,files,d,'arrival')
    reference,old = live.measurement(ask,None,pixels)
    check(old['reply']==d['hold']['arrival']['reply'] and old['ids']==d['hold']['arrival']['ids'],
          'changed arrival reading')
    axes = d['observations']['arrival']['call']['result']
    with bridge.transverse.optical.channel() as reader:
        measure = bridge.transverse.combined(reader,pixels,axes)
        return [pair(folder,files,d,batch,ab,ask,chart,measure,reference,control) for ab in pairs]


def paired_images(folder,files):
    d = read(folder/'run.json')
    ids = [d['observations']['arrival']['digest']]
    for i,key in enumerate(['second_park',*('recovery_'+str(i) for i in range(4))]):
        k = 'split_wide_'+str(i)
        raw = d[key]
        row = d[k]
        at = instant(row)
        task.camera.check_proof(row['before'],at,row['before']['target'])
        pixels = wide.load(folder,files,k)
        check(at.stamp==raw['stamp'] and at.tick==raw['steps'] and row['hd']==key
              and row['before']==row['after'] and row['lens']['restored']
              and row['lens']['original']==row['lens']['final'] and row['paired_digest']==raw['digest']
              and row['entropy']==[d['seed'],353,i] and row['digest']==task.camera.optics.fingerprint(pixels),
              'unbound paired exposure')
        if i<3:
            frame(folder,files,d,key)
        ids.extend([raw['digest'],row['digest']])
    check(len(set(ids))==11,'reused views')
    return ids


def predict(cfg):
    check(not OUT.exists(),'previous observation')
    batch = read(trial.OUT/'registration.json')
    files = read(trial.OUT/'lock.json')
    rows = {}
    with (trial.optics(),trial.route.development(),patch.dict(replay.old.host.packet.VIEWS,work=replay.old.window.VIEW),
          live.instruments() as (ask,chart)):
        for n,g in cfg['cases'].items():
            ref = observe(DATA/g/n,read(HOME/g/'lock.json'),batch,ask,chart,True)
            current = observe(trial.OUT/n,files,batch,ask,chart)
            wide_ids = paired_images(trial.OUT/n,files) if current else []
            rows[n] = dict(control=ref[0],observed=current,paired=wide_ids)
            print(n,'observed',flush=True)
    check(plan(cfg['physical'])==cfg,'changed images')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict',required=True)
    predict(plan(parser.parse_args().predict))
