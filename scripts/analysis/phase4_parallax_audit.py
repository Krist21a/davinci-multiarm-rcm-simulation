"""Seal image remeasurements before comparing support, actual material or baseline."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_view_audit as previous
from phase4_view_audit import (replay,camera,live,read,sha,emit,check,SLOTS,chain,old,entry_receipts,
                               current,ARMS,trace,fixture)
import phase4_full_field as session
import phase4_parallax_trial as trial
import phase4_parallax_screen as screen
import phase4_parallax_request as optical

KEYS = trial.KEYS
eye = optical.model


def one(folder,files):
    check(sha(folder/'run.json')==files[folder.name+'/run.json'],'different episode')
    d = read(folder/'run.json')
    present = [k for k in KEYS if folder.name+'/'+k+'.npz' in files]
    check(present==list(KEYS[:len(present)]),'out-of-order field')
    if not present:
        return {}
    axes = trial.chart(d['observations']['arrival'])
    R0,t0 = eye.pose(eye.HOME,*optical.calibration())
    home = eye.lines(*axes)
    results = {}
    for key in present:
        pixels = replay.load(folder,files,key)
        q = d[key]['instant']['ecm']
        R,t = eye.pose(q,*optical.calibration())
        chart = home if tuple(q)==eye.HOME else (home@R0.T+t0-t)@R
        result = results[key] = dict(digest=camera.optics.fingerprint(pixels),q=q,
            summary=screen.optical(*pixels)[0],observed=eye.edges(eye.measure(pixels[1],chart)))
        if key==KEYS[1]:
            result['request'] = optical.request(pixels[1],axes)
    return results


def predict(exp,pin):
    with patch.object(replay,'one',one):
        replay.predict(exp,pin)


def matched(folder,files,r,nodes,tcp):
    base = screen.DATA/'phase4_field_probe_v3'
    prior = read(base/'lock.json')
    name = folder.name
    prefix = name+'/'
    def images(seq):
        return {k:v for k,v in seq.items() if k.startswith(prefix) and k.endswith('.npz')
                and not k.startswith(prefix+'psm') and Path(k).stem not in
                ('setup','support','field_1','field_2','field_3')}
    before,after = images(prior),images(files)
    check(sha(base/'lock.json')==sha(screen.HOME/base.name/'lock.json')
          and len(before)>=21 and prefix+'field_reference.npz' in before,'missing control')
    for key in ('result.json','support.npz'):
        check(sha(base/name/key)==prior[prefix+key],'altered control')
    ref = read(base/name/'result.json')
    with np.load(base/name/'support.npz',allow_pickle=False) as z:
        same = np.array_equal(z['nodes'][:353],nodes[:353]) and np.array_equal(z['tcp'][:353],tcp[:353])
    return dict(images=len(before),identical=sum(after.get(k)==v for k,v in before.items()),
        physical=same,matched=same and before==after and
        all(ref[key][:353]==r[key][:353] for key in ('monitor','tracking')))


def visibility(folder,files,key,item,pose,nodes,m):
    summary,label,z = screen.optical(*replay.load(folder,files,key))
    check(summary==item['summary'],'different optical labels')
    R,t = pose
    xyz = (nodes-t)@R
    def count(points,kind):
        return screen.count([screen.patch(label,z,p,eye.F,kind) for p in points])
    sides = {}
    for i,arm in enumerate(screen.ARMS):
        ids = m['health'][arm]['retained']
        check(len(set(ids))==len(ids)>0 and min(ids)>=0 and max(ids)<336,'invalid contact')
        sides[arm] = dict(outer=count(xyz[4:8,(1,22)[i]],1),footprint=count(xyz.reshape(-1,3)[ids],2))
    cols = [count(xyz[4:8,c],1)['possible'] for c in range(14,23)]
    return dict(candidates=cols,**sides)


def field(d,r,observed,files,folder,nodes,tcp):
    rec = d.get('field')
    result = dict(complete=False,confirmed=False,shots=[])
    check(list(observed)==(rec['frames'] if rec else [])==list(KEYS[:len(observed)])
          and len({v['digest'] for v in observed.values()})==len(observed),'different field history')
    if not rec:
        check(not r['passed'],'absent field')
        return result
    check(rec['checkpoint']==fixture.checkpoint(d) and rec['complete']==r['passed']
          and len(tcp)>=353 and np.allclose(tcp[352:],tcp[352],atol=1.e-7,rtol=0.)
          and 'obstacle' not in rec and not rec.get('positions'),'changed checkpoint or fixture')
    result['prefix'] = matched(folder,files,r,nodes,tcp)
    pair = d['third']
    for i,(key,item) in enumerate(observed.items()):
        row = d[key]
        at = camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))
        tick = 353+i
        check(row['serial']==i and at.epoch==(0,0,1,2)[i] and list(at.ecm)==item['q']
              and row['digest']==item['digest'] and at.tick==tick and at.sensor==pair['sensor']
              and at.stamp==r['monitor'][tick-1]['time_s'] and abs(at.stamp-pair['stamp']-.05*i)<1.e-7
              and row['entropy']==[d['seed'],353,i] and row['before']==row['after']
              and row['clock']==camera.assess(True,row['clock']['ms'])
              and files[folder.name+'/'+key+'.npz']==row['sha256'],'unverified wide frame')
        pose = camera.check_proof(row['before'],at,pair['render_targets']['wide'])
        screen.observed_rig(at.ecm,*pose)
        if i!=2:
            check(at.ecm==eye.HOME,'missing return')
            session.s.at(pose,pair['returned'])
        else:
            eye.excursion(at.ecm)
            home = eye.pose(eye.HOME,*screen.rig())
            check(np.linalg.norm(pose[1]-home[1])>.0005 and np.linalg.norm(pose[0]-home[0])>.01,
                  'no physical camera motion')
        change = rec['lens'][i]
        proof = row['before']
        check(change['start']==at.stamp and change['restored'] is True
              and session.matches(change['original'],session.REVIEW)
              and session.matches(change['wide'],session.FIELD)
              and change['wide']==[*proof['size'],proof['angle']]
              and session.matches(change['final'],tuple(change['original'])),'changed field or lens')
        result['shots'].append(dict(tick=tick,clock=row['clock'],q=item['q'],observed=item['observed'],
            **visibility(folder,files,key,item,pose,nodes[tick-1],r['monitor'][tick-1])))
    if not rec['complete']:
        return result
    check(len(observed)==len(rec['lens'])==4 and rec['steps']==len(nodes)==356 and len(rec['moves'])==2
          and r['checkpoints']['visual_field']['edges']==r['checkpoints']['visual_follow_2']['edges'],
          'incomplete steps or additional damage')
    decision = rec['decision']
    request = observed[KEYS[1]]['request']
    route = request['route']
    check(request==decision['result'] and decision['source']==observed[KEYS[1]]['digest']
          and decision['anchor']==d['observations']['arrival']['digest']
          and route==[observed[k]['q'] for k in KEYS[1:]] and request['initial']==observed[KEYS[1]]['observed']
          and all(decision[k]==camera.assess(True,decision[k]['ms']) for k in ('compute','process')),
          'changed optical decision')
    for i,kind in enumerate(('optical','restore')):
        check(rec['moves'][i]==dict(kind=kind,start=354+i,end=355+i,before=route[i],target=route[i+1],
              after=route[i+1],accepted=True,source=observed[KEYS[i+1]]['digest']),'changed motion')
    result.update(complete=True,decision=decision,confirmed=result['prefix']['matched'])
    return result


def verified(row):
    s = row['support']
    return bool(row['outcome']=='completed' and s['safe'] and not s['torn'] and s['max_drift_mm']<=.5
        and all(s[a]['deepest_mm']>=2.5 and s[a]['retained']>=3 and s[a]['min_deep_nodes']>=2 for a in ARMS)
        and row['closures']==2 and row['damage']['exact'] and row['damage']['lost']==10
        and not row['damage']['off_centre'] and len(row['damage']['events'])==2
        and all(v['passed'] and v['exact'] for v in row['damage']['events'])
        and len(row['visits'])==3 and all(v['matched'] for v in row['visits'].values())
        and len(row['entry'])==8 and all(v['functional'] and v['accurate'] for v in row['entry'].values())
        and len(row['hold'])==18 and all(v['verified'] for v in row['hold'].values())
        and row['field']['complete'] and row['field']['confirmed'] and len(row['field']['shots'])==4)


def summarize(rows,batch):
    check(list(rows)==list(SLOTS)==list(batch['cases']),'incomplete series')
    moved,returned,errors,gains,control,timings = [],[],[],[],[],[]
    for row in rows.values():
        rec = row['field']
        check(row['verified']==verified(row) and rec['complete']==(row['outcome']=='completed')
              and rec['confirmed']==(rec['complete'] and rec['prefix']['matched']),'unearned credit')
        if not rec['complete']:
            continue
        _,a,b,c = rec['shots']
        decision = rec['decision']
        req = decision['result']
        check(req['route']==[v['q'] for v in (a,b,c)] and req['initial']==a['observed']
              and req['route']==eye.excursion(list(eye.grid(1))[req['selected']['index']])
              and req['selected']['worst_mm']==float(np.min(np.subtract(req['predicted'],req['initial'])))
              and req['selected']['worst_mm']>0.,'invalid direction')
        timings.append(decision)
        moved.append((a,dict(b,edge=req['predicted'])))
        returned.append((a,dict(c,edge=a['observed'])))
        if all(v['observed'] is not None for v in (a,b,c)):
            gains.extend(np.subtract(b['observed'],a['observed']))
            errors.extend(np.abs(np.subtract(c['observed'],a['observed'])))
            control.extend(np.subtract(b['observed'],c['observed']))
    def stats(values):
        return np.percentile(values,[0,50,100]).tolist() if len(values) else None
    out,back = screen.stats(moved),screen.stats(returned)
    ok = bool(all(r['verified'] for r in rows.values()) and len(gains)==16 and min(gains)>0.
              and max(errors)<=.5 and out['error_mm'][1]<=.5 and out['error_mm'][1]<out['static_mm'][1])
    shots = [s for row in rows.values() for s in row['field']['shots']]
    return dict(slots=len(rows),closures=[r['closures'] for r in rows.values()],
        matched=sum(r['field']['confirmed'] for r in rows.values()),verified=sum(r['verified'] for r in rows.values()),
        observations=len(shots),timely_200_ms=sum(s['clock']['timely_200_ms'] for s in shots),
        compute_200_ms=sum(s['compute']['timely_200_ms'] for s in timings),
        process_200_ms=sum(s['process']['timely_200_ms'] for s in timings),
        off_axis=sum(len(r['damage']['off_centre']) for r in rows.values()),
        refused={k:r['error'] for k,r in rows.items() if not r['verified']},
        gain_mm=stats(gains),versus_return_mm=stats(control),return_error_mm=stats(errors),
        moved=out,returned=back,directional_screen=ok,complete_cuts=0,active_recovery=0,
        authority=False,qualification=False)


def score(exp,pin):
    batch,first,second,pairs,repeat = replay.verify(exp,pin)
    files = read(exp.OUT/'lock.json')
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (chain.entry.development(),current.development(),session.native.development(),
          patch.object(exp.gate,'valid',live.functional),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),
          patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for n in SLOTS:
            folder = exp.OUT/n
            d,r = read(folder/'run.json'),read(folder/'result.json')
            stats,nodes,tcp,axes = trace(folder,d,r,batch)
            with patch.object(old.stage,'receipts',entry_receipts):
                history = chain.initial(exp,folder,batch,d,r,first[n],runtime,nodes,axes)
            held,_ = chain.continuation(exp,batch,d,r,second[n],{},nodes)
            visits = chain.paired_decisions(exp,batch,d,second[n],pairs[n])
            rec = field(d,r,repeat[n],files,folder,nodes,tcp)
            item = rows[n] = dict(outcome=r['outcome'],error=r.get('error'),support=stats,
                closures=d['closures'],damage=chain.damage(exp,folder,d,r,nodes,axes),
                entry=history,hold=held,visits=visits,field=rec)
            item['verified'] = verified(item)
    report = summarize(rows,batch)
    replay.verify(exp,pin)
    out = exp.OUT/'field'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
