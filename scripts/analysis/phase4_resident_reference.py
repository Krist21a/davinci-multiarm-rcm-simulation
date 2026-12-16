"""Audit the intact reference on sealed, noisy images. Raw renders only enter a byte comparison."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_resident_review as live
from run_phase4_resident_review import (ROOT,DATA,HOME,read,sha,emit,check,bind,SLOTS,sensor,KINDS,
                                        experiment,prior,PROBE,camera)
import phase4_entry_bind_witness as witness

ID = 'phase4_resident_reference_v1'
OUT = DATA/ID
PIN = '31959b0c6b64ca7eb32ac75e60e62335c3c26bd0437d19edc05ec2513d727c27'
STUDIES = (prior,live)
WINDOW = live.DUAL.window


def plan():
    files = [Path(__file__),Path(live.__file__),Path(experiment.__file__),Path(sensor.__file__),
             Path(WINDOW.__file__),Path(witness.__file__),Path(bind.response.__file__),
             witness.W,witness.W.with_name('s2q3_refdiag_tap_v1.py'),ROOT/'scripts/learn/s2q2_pipe_v1.py']
    for module,pin in zip(STUDIES,(read(live.SPEC)['control'],PIN),strict=True):
        folder = HOME/module.ID
        report = read(folder/'audit/summary.json')
        check(sha(folder/'audit/summary.json')==pin and sha(folder/'lock.json')==report['physical']
              and sha(folder/'audit/lock.json')==report['lock'] and report['pairs']==4
              and sha(folder/'audit/scores.json')==report['scores']
              and sha(folder/'registration.json')==read(folder/'lock.json')['registration.json']
              and sha(module.OUT/'lock.json')==report['physical'],'unbound review')
        files.extend(folder/(name+'.json') for name in ('registration','lock','audit/summary','audit/scores','audit/lock'))
    check(sha(PROBE/'summary.json')==read(live.SPEC)['camera_probe'] and read(PROBE/'summary.json')['passed']
          and sha(PROBE/'lock.json')==sha(experiment.OUT/'lock.json')==read(PROBE/'summary.json')['lock'],
          'unbound sensor witness')
    files.extend([PROBE/'summary.json',PROBE/'lock.json',live.SPEC])
    return dict(id=ID,sources={f.relative_to(ROOT).as_posix():sha(f) for f in files},
                design='Both complete four-slot reference series. Reuse the original wide network diagnostic '
                       'on their exact noisy optical inputs. Check every intact decision and refusal, and '
                       'report all bad pixels in the original coordinates. No alternate exposure, repair, '
                       'new thresholds, training or fallback. After sealing, independently reapply each logged '
                       'noise stream to the raw switched and fixed counterpart from the earlier closed '
                       'arrival stop. Count exact matches and differences with the actual live sensors. '
                       'Raw renders are never supplied to the reader. Attribute a change to depth noise alone '
                       'only on byte-exact reconstruction with identical clean source and colour. No authority.')


def load(module,slot):
    folder = module.OUT/slot
    lock = read(module.OUT/'lock.json')
    check(sha(folder/'run.json')==lock[slot+'/run.json'],'changed history')
    log = read(folder/'run.json')
    pair = log['pair']
    check(log['seed']==read(module.SPEC)['seed_base']+SLOTS.index(slot),'unexpected noise')
    with patch.object(sensor,'OUT',module.OUT),patch.dict(sensor.packet.VIEWS,camera.VIEWS):
        images = {kind:sensor.load(folder,'arrival',1,kind,pair['frames'],lock) for kind in KINDS}
    return log['seed'],pair,images


def diagnose(pin):
    check(pin==PIN,'unbound result')
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    evidence = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,witness.W) as ask:
        for module in STUDIES:
            rows = evidence[module.ID] = {}
            for slot in SLOTS:
                seed,pair,arrays = load(module,slot)
                rgb,z,_ = arrays['wide']
                observed = bind.response.mapped(rgb),z
                check(sensor.optics.fingerprint(observed)==pair['wide_hash']
                      and pair['wide']['focal']==WINDOW.FOCAL,'different reference input')
                result = ask(WINDOW.FOCAL,[observed,observed])
                wide = pair['wide']
                check(result['uncut'] is (wide['action']=='UNCUT') and result['ref_reason']==wide['reason'],
                      'diagnostic disagreement')
                info = result['witness']
                for point in info.get('bad',[]):
                    x,y = point['x']-WINDOW.ORIGIN[1],point['y']-WINDOW.ORIGIN[0]
                    check(0<x<511 and 0<y<511 and z[y,x]==point['depth'],'unbound ray')
                    point.update(window_mm=witness.window(z,x,y))
                rows[slot] = dict(seed=seed,digest=pair['wide_hash'],accepted=pair['accepted'],
                                  action=wide['action'],reason=wide['reason'],witness=info)
    check(plan()==spec,'changed diagnostic')
    emit(OUT/'evidence.json',evidence)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),evidence=sha(OUT/'evidence.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def replay(rgb,z,width,height,seed,index):
    check(rgb.dtype==z.dtype==np.uint8 and rgb.size==width*height*3 and z.size==width*height*4,
          'invalid native buffers')
    raw = z.view('<f4').reshape(height,width)[::-1]
    color = rgb.reshape(height,width,3)[::-1].copy()
    rng = np.random.default_rng(np.random.SeedSequence([seed,1],spawn_key=(1,index)))
    depth = raw+rng.standard_normal(raw.shape,dtype=np.float32)*np.float32(.0005)
    valid = (raw>0.) & (raw<.30-1.e-6) & (depth>0.) & (depth<.30)
    depth[~valid] = 0.
    return color,depth,valid


def compare(arrays,live_images):
    result = {}
    for key,a,b in zip(('rgb','depth','valid'),arrays,live_images,strict=True):
        check(a.shape==b.shape and a.dtype==b.dtype,'incomparable image')
        result[key] = int(np.count_nonzero(a.view('u1')!=b.view('u1')))
    return result


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),evidence=sha(OUT/'evidence.json'))
          and read(OUT/'start.json')==plan(),'changed optical evidence')
    evidence = read(OUT/'evidence.json')
    lock = read(PROBE/'lock.json')
    records = {}
    for slot in SLOTS:
        folder = experiment.OUT/slot
        check(sha(folder/'run.json')==lock[slot+'/run.json'],'different mechanical run')
        stop = read(folder/'run.json')['stops']['arrival']
        R,t = sensor.validate_camera(stop['stations'][0])
        rows = records[slot] = {}
        for module in STUDIES:
            seed,pair,images = load(module,slot)
            check(seed==evidence[module.ID][slot]['seed'] and pair['wide_hash']==evidence[module.ID][slot]['digest'],
                  'different reference')
            pose = sensor.validate_camera(pair)
            delta = max(float(np.max(np.abs(a-b))) for a,b in zip((R,t),pose,strict=True))
            row = rows[module.ID] = dict(pose_delta=delta,images={})
            for index,kind in enumerate(KINDS):
                width,height,_ = camera.VIEWS[kind]
                check(pair['frames'][kind]['noise']==[1,index],'different draw address')
                modes = row['images'][kind] = {}
                for mode in ('switch','resident'):
                    source, = [f for f in stop['frames'] if f['role']==kind and f['mode']==mode]
                    check(lock[slot+'/sweep/'+source['file']]==source['sha256'],'raw witness missing')
                    rgb,z = experiment.frame(source,folder)
                    modes[mode] = compare(replay(rgb,z,width,height,seed,index),images[kind])
                check(modes['switch']==modes['resident'],'paired sources differ')
        for kind in KINDS:
            values = [load(module,slot)[2][kind] for module in STUDIES]
            rows[kind] = compare(*values)
    exact = {kind:sum(not any(x[m.ID]['images'][kind]['switch'].values())
                      for x in records.values() for m in STUDIES) for kind in KINDS}
    accepted = {name:sum(r['accepted'] for r in group.values()) for name,group in evidence.items()}
    isolated = [slot for slot,x in records.items() if x['wide']['rgb']==0 and x['wide']['depth']>0
                and all(not any(x[m.ID]['images']['wide']['switch'].values())
                        and x[m.ID]['pose_delta']<=1e-8 for m in STUDIES)]
    check(plan()==read(OUT/'start.json'),'changed evidence')
    emit(OUT/'scores.json',records)
    result = dict(lock=pin,scores=sha(OUT/'scores.json'),matched=8,exact=exact,accepted=accepted,
                  isolated_wide=isolated,authority=False,qualification=False,new_families=0)
    emit(OUT/'summary.json',result)
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--diagnose')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.diagnose:
        diagnose(args.diagnose)
    else:
        score(args.score)
