"""Seal single-frame relative range and direction estimates before independent geometry scoring."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_relative_cues as camera
import phase4_chain_visible as visible
import phase4_chain_direction as chain
from phase4_second_select_replay import (ROOT,HOME,DATA,read,sha,emit,check,first,replay,SLOTS,
                                        STUDIES,PINS)
from phase4_current_surface_replay import load_slot
from phase4_surface_channel import MATERIAL_MM,METAL_MM

ID = 'phase4_relative_cues_v1'
OUT = DATA/ID
FIT = STUDIES[:3]
TEST = STUDIES[3:]+['phase4_visual_resume_v7']
ANCHORS = list(PINS)+['40b6e39404213ccec3f6b1b954a9bf6c60aebcb988006355eb7e55e96b61943e']
NAMES = ('raw','prior','two','three')


def registration():
    for study,pin in zip(FIT+TEST,ANCHORS,strict=True):
        root = HOME/study
        path = root/('resume' if 'resume' in study else 'chain')
        report = read(path/'summary.json')
        check(sha(path/'summary.json')==pin and sha(path/'scores.json')==report['scores']
              and sha(root/'lock.json')==report['physical'],'changed trial')
    files = [Path(m.__file__) for m in (camera,camera.rim,camera.window,camera.planar,chain,visible,
             chain.path,replay,sys.modules[camera.surface.__module__],sys.modules[load_slot.__module__],
             sys.modules['phase4_surface_channel'])]
    return dict(id=ID,training=FIT,evaluation=TEST,anchors=ANCHORS,slots=SLOTS,methods=list(NAMES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),*files]},
        design='Exploratory after V7. Retired runs with repeated mounts, no holdout claim. Include all '
               'consumed third/fourth near and staged observations. Fit one camera gap error vector '
               'and covariance per observed prefix and closed phase on chain 7-9. No evaluation '
               'geometry until the prediction lock. Direct wall/distal tip, existing calibrated face '
               'gap at fourth staging only, two correlated ranges and a third from a disjoint curved '
               'blade band. The projected hinge depth is an occlusion diagnostic only. Compare the '
               'face-to-face chord with the wall-to-far-edge chart against the actual neutral chord. '
               'Keep fixed 2 degree reference, drift and spread checks on the third placement, with '
               'both original parked readings retained. Report all missing measurements separately. '
               'Require no lost observations, lower pooled mean and worst absolute error versus '
               'current values for both stroke numbers, >=90% empirical coverage within two sigma '
               'and no lost direction passes for any further control study. This is not a bound. '
               'No new authority, movement, speed, cut or qualification credit.')


def poses(study,slot,constants,model):
    folder,files,d,station = load_slot(study,slot)
    R,t = np.array(station['cam_R']),np.array(station['cam_t'])
    output = {}
    for n in (2,3):
        cycle = d.get('cycles',{}).get(str(n),{})
        for i,key in enumerate(chain.tags(n)[:4]):
            if not d.get(key,{}).get('consumed'):
                continue
            frame = cycle['images'][key]
            row = d[key]
            o = chain.path.observe(frame,row,station,model,'near')
            with patch.dict(replay.old.host.packet.VIEWS,work=camera.window.VIEW):
                packet = replay.old.frame(folder,key,files[slot+'/'+key+'.npz'])
            for a in packet:
                a.flags.writeable = False
            check(o['digest']==replay.old.optics.fingerprint(packet) and o['prefix']==2*n+1
                  and cycle['hold'][key]['timing']['functional'],'unverified shot')
            group = str(n+1)+('_staged' if i>=2 else '_near')
            data = output[key] = dict(digest=o['digest'],group=group,prefix=o['prefix'],
                       base_mm=float(1000.*((o['front']-o['tip'])@o['v'])))
            try:
                m = camera.observe(packet,constants)
            except (ValueError,ArithmeticError,IndexError,np.linalg.LinAlgError) as e:
                data['error'] = type(e).__name__
                continue
            check(m['prefix']==o['prefix'] and chain.distance(R@m['tip']+t,o['tip'])<1.e-6
                  and chain.distance(R@m['wall']+t,o['front'])<1.e-6
                  and np.allclose(R@m['v'],o['v'],atol=1.e-8,rtol=0.),'camera datum mismatch')
            data.update(m)
    return output


def labels(folder,files,d,model,shots):
    check(sha(folder/'support.npz')==files[folder.name+'/support.npz'],'changed scoring geometry')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'],z['u'],z['v']
    values = {}
    for key,item in shots.items():
        row = d[key]
        nodes = xyz[row['steps']-1]
        origin = model.pose(np.asarray(row['q']))[:,3]
        centre = nodes[item['prefix'],11:13].mean(0)
        chord = nodes[13,11:13].mean(0)-centre
        values[key] = (float(1000.*((centre-origin)@v)),camera.unit(chord-u*(chord@u)))
    return values


def calibrate(constants,model):
    errors,ids = {},[]
    for study in FIT:
        for slot in SLOTS:
            shots = poses(study,slot,constants,model)
            folder,files,d,_ = load_slot(study,slot)
            truth = labels(folder,files,d,model,shots)
            for key,item in shots.items():
                ids.append(item['digest'])
                if key in truth and item.get('consistent'):
                    errors.setdefault(item['group'],[]).append(np.array(item['ranges'])-truth[key][0])
    check(len(ids)==len(set(ids)) and len(errors)==4,'reused calibration data')
    return dict(ids=ids,groups={k:camera.fit(v) for k,v in errors.items()})


def heading(study,slot,shots,model):
    _,_,d,station = load_slot(study,slot)
    R = np.array(station['cam_R'])
    keys = chain.tags(2)[:4]
    if not all(k in shots for k in keys):
        return {}
    cycle = d['cycles']['2']
    obs = [chain.path.observe(cycle['images'][k],d[k],station,model,'near') for k in keys]
    ref = chain.adjustment.reference.reference(d['observations']['settled'],station)
    def test(views):
        try:
            _,result = visible.estimate(cycle['approach'],views,ref)
        except ValueError:
            return False
        return True
    valid = not any('error' in shots[k] for k in keys)
    changed = [dict(o,v=R@shots[k]['direction']) for o,k in zip(obs,keys,strict=True)] if valid else []
    return dict(raw=test(obs),face=valid and test(changed),
                supported=all(shots[k].get('consistent',False) for k in keys))


def predict():
    info = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    constants,model = first.archive.constants(),first.reach.constants()[0]
    fit = calibrate(constants,model)
    emit(OUT/'fit.json',fit)
    print('calibration',{k:v['count'] for k,v in fit['groups'].items()},flush=True)
    rows = {}
    for study in TEST:
        for slot in SLOTS:
            shots = poses(study,slot,constants,model)
            for item in shots.values():
                if not item.get('consistent'):
                    continue
                g = fit['groups'][item['group']]
                item.update(two=camera.combine(item,g,2),three=camera.combine(item,g,3))
            rows[study+'/'+slot] = dict(shots=shots,heading=heading(study,slot,shots,model))
        print(study,flush=True)
    check(info==registration(),'different trial')
    emit(OUT/'predictions.json',dict(fit=sha(OUT/'fit.json'),cases=rows))
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,case,model,fit):
    f,files,d,station = load_slot(*key.split('/'))
    truth = labels(f,files,d,model,case['shots'])
    R = np.array(station['cam_R'])
    rows = {}
    for name,item in case['shots'].items():
        gap,direction = truth[name]
        s = rows[name] = dict(group=item['group'],digest=item['digest'],raw=item['base_mm']-gap)
        if 'error' in item:
            s['error'] = item['error']
            continue
        direct,face,_ = item['ranges']
        check(abs(direct-item['base_mm'])<1.e-6,'changed original gap')
        s.update(disagreement_mm=item['disagreement_mm'],hinge=item['hinge'],
                 raw_deg=chain.direction_error(R@item['v'],direction),
                 face_deg=chain.direction_error(R@item['direction'],direction))
        if not item['consistent']:
            s['error'] = 'wall_surface_disagreement'
            continue
        s['prior'] = (face-MATERIAL_MM+METAL_MM if item['group']=='4_staged' else direct)-gap
        for i,method in enumerate(NAMES[2:],2):
            q = item[method]
            check(q==camera.combine(item,fit['groups'][item['group']],i),'changed combination')
            s[method] = q['mm']-gap
            s[method+'_sigma'] = q['sigma_mm']
            s[method+'_weights'] = q['weights']
    return dict(shots=rows,heading=case['heading'])


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TEST for k in SLOTS],'lost slot')
    shots = [v for r in rows.values() for v in r['shots'].values()]
    check(len(shots)==len({s['digest'] for s in shots}),'reused frame')
    votes = [r['heading'] for r in rows.values() if r['heading']]
    for s in shots:
        check(s['group'] in ('3_near','3_staged','4_near','4_staged') and np.isfinite(s['raw']),
              'wrong shot')
        if 'disagreement_mm' in s:
            check((s['disagreement_mm']<=.4)==('error' not in s),'missing wall veto')
        if 'error' in s:
            check('two' not in s and 'three' not in s,'unsupported estimate')
            continue
        for i,name in enumerate(NAMES[2:],2):
            w = s[name+'_weights']
            check(len(w)==i and min(w)>=0. and abs(sum(w)-1.)<1.e-8 and
                  s[name+'_sigma']>0. and np.isfinite(s[name]),'invalid uncertainty')
    heading = dict(pairs=len(votes),baseline=sum(v['raw'] for v in votes),
                   face_only=sum(v['face'] for v in votes),
                   supported=sum(v['face'] and v['supported'] for v in votes),
                   lost=sum(v['raw'] and not (v['face'] and v['supported']) for v in votes))
    stats = {}
    def metrics(group,key):
        values = [abs(x[key]) for x in group]
        return dict(mae=float(np.mean(values)),worst=max(values))
    for stage in ('3','4'):
        group = [s for s in shots if s['group'].startswith(stage)]
        good = [s for s in group if 'error' not in s]
        axes = [s for s in group if 'face_deg' in s]
        check(good and axes,'no comparable shots')
        gaps = {k:metrics(good,k) for k in NAMES}
        for k in NAMES[2:]:
            gaps[k]['coverage'] = sum(abs(v[k])<=2.*v[k+'_sigma'] for v in good)/len(good)
            gaps[k]['mean_weights'] = np.mean([v[k+'_weights'] for v in good],axis=0).tolist()
        stats[stage] = dict(shots=len(group),available=len(good),axes=len(axes),all_raw=metrics(group,'raw'),
            conflicts=sum(s.get('error')=='wall_surface_disagreement' for s in group),gap_mm=gaps,
            foreground=sum(s['hinge']['state']=='foreground' for s in axes),
            directions={k:metrics(axes,k) for k in ('raw_deg','face_deg')})
    def passed(k):
        for v in stats.values():
            g = v['gap_mm']
            if (v['available']!=v['shots'] or g[k]['coverage']<.9
                    or not all(g[k][m]<g['prior'][m] for m in ('mae','worst'))):
                return False
        return heading['lost']==0
    eligible = [m for m in NAMES[2:] if passed(m)]
    return dict(slots=len(rows),frames=len(shots),stats=stats,heading=heading,eligible=eligible,
                passed=bool(eligible),new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    p,fit = read(OUT/'predictions.json'),read(OUT/'fit.json')
    model = first.reach.constants()[0]
    check(p['fit']==sha(OUT/'fit.json') and fit==calibrate(first.archive.constants(),model)
          and not set(fit['ids']).intersection(v['digest'] for c in p['cases'].values()
                                              for v in c['shots'].values()),'unbound calibration')
    rows = {k:grade(k,v,model,fit) for k,v in p['cases'].items()}
    stats = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
