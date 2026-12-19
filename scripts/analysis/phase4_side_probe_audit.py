"""Audit single-arm movement in the paired two-cut development fixture."""
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import json
import subprocess
import sys

import numpy as np

import phase4_side_probe as trial
import phase4_shaft_reader as reader
import phase4_parallax_audit as prior
import phase4_relax_audit as support
from phase4_parallax_audit import (replay,camera,live,read,sha,emit,check,SLOTS,chain,old,entry_receipts,
                                   current,session,ARMS,fixture,screen)

KEYS,TICKS = trial.KEYS,trial.TICKS
eye = reader.eye
SETUP = replay.setup


def setup(exp,pin):
    return dict(SETUP(exp,pin),scorer=sha(Path(__file__)),worker=sha(Path(reader.__file__)),
                eye=sha(Path(eye.__file__)),support_trace=sha(Path(support.__file__)),
                pairs=[list(t) for t in reader.PAIRS])


def optical(frames,u):
    data = dict(axis=np.asarray(u,float))
    for i,frame in enumerate(frames):
        for name,array in zip(('rgb','depth','valid'),frame,strict=True):
            data[f'{name}_{i}'] = array
    start = perf_counter_ns()
    buf = BytesIO()
    np.savez(buf,**data)
    reply = subprocess.run([sys.executable,'-I','-B',str(Path(reader.__file__).resolve())],
                           input=buf.getvalue(),capture_output=True,timeout=120)
    check(reply.returncode==0,reply.stderr[-1200:].decode(errors='replace'))
    return dict(json.loads(reply.stdout),process_ms=(perf_counter_ns()-start)*1.e-6)


def one(folder,files):
    present = [k for k in KEYS if folder.name+'/'+k+'.npz' in files]
    check(present==list(KEYS[:len(present)]),'out of order')
    if not present:
        return dict(images=[],pairs=[])
    check(sha(folder/'run.json')==files[folder.name+'/run.json'],'different acquisition')
    d = read(folder/'run.json')
    a = d['observations']['arrival']
    loaded = a['call']['result']
    check(loaded['observed'] and loaded['bound'] and loaded['digest']==a['digest'] and a['steps']==144,
          'unbound observed direction')
    pixels = [replay.load(folder,files,k) for k in present]
    out = optical(pixels,loaded['u'])
    for p,record in zip(pixels,out['images'],strict=True):
        check(record['digest']==camera.optics.fingerprint(p),'unbound worker result')
        record['summary'] = screen.optical(*p)[0]
    return out


def predict(exp,pin):
    with patch.multiple(replay,one=one,setup=setup):
        replay.predict(exp,pin)


def verify(exp,pin):
    with patch.object(replay,'setup',setup):
        return replay.verify(exp,pin)


def matched(exp,folder,files,r,nodes,tcp):
    base = exp.previous.OUT
    prior_files = read(base/'lock.json')
    name = folder.name
    prefix = name+'/'
    def images(seq):
        return {k:v for k,v in seq.items() if k.startswith(prefix) and k.endswith('.npz')
                and not k.startswith(prefix+'psm') and Path(k).stem not in
                ('setup','support','field_2','field_3','field_4')}
    before,after = images(prior_files),images(files)
    check(sha(base/'lock.json')==sha(exp.HOME/base.name/'lock.json') and len(before)==28
          and all(prefix+k+'.npz' in before for k in KEYS[:2]),'incomplete historical control')
    for key in ('result.json','support.npz'):
        check(sha(base/name/key)==prior_files[prefix+key],'altered control')
    ref = read(base/name/'result.json')
    with np.load(base/name/'support.npz',allow_pickle=False) as z:
        same = np.array_equal(z['nodes'][:354],nodes[:354]) and np.array_equal(z['tcp'][:354],tcp[:354])
    return dict(images=len(before),identical=sum(after.get(k)==v for k,v in before.items()),
        physical=same,matched=same and before==after and
        all(ref[key][:354]==r[key][:354] for key in ('monitor','tracking')))


def movement(rec,tcp,u,order):
    check(np.array_equal(rec['initial'],tcp[352]) and np.array_equal(rec['axis'],u)
          and rec['steps']==len(tcp) and rec['order']==list(order),'changed fixture start')
    initial = tcp[352]
    plan = list(trial.trajectory(order))
    checked = 0
    residual = []
    events = rec['events']
    check(len(events)<=len(plan) and (len(tcp)<354 or np.array_equal(initial,tcp[353])),
          'unexpected pre-stimulus movement')
    for i,e in enumerate(events):
        index,target = plan[i]
        start = 354+2*i
        check(e['index']==index and e['target_m']==target and e['start']==start and
              np.shape(e['q'])==(2,6) and np.isfinite(e['q']).all(),'changed side or step')
        if not e['readback']:
            check(not rec['complete'] and i==len(events)-1 and
                  e['accepted']==list(ARMS[:len(e['accepted'])]) and len(tcp)<=start+2,
                  'continued after refusal')
            break
        check(e['end']==start+2 and e['accepted']==list(ARMS) and len(tcp)>=start+2,
              'incomplete pair')
        for j in (start,start+1):
            proof = trial.feedback(initial,u,target,tcp[j])
            current_tcp = tcp[j,:,:,3]
            stationary = 1-index
            residual.append(float(1000.*np.linalg.norm(current_tcp[stationary]-tcp[start-1,stationary,:,3])))
        check(all(np.allclose(v,e['proof'][k],rtol=0.,atol=1.e-8) for k,v in proof.items()),
              'unconfirmed position')
        checked += 1
    if rec['complete']:
        check(checked==rec['epoch']==12 and len(tcp)==379 and np.array_equal(tcp[-1],tcp[-2]),
              'incomplete fixture or uncommanded final motion')
    return dict(verified=checked,stationary_max_mm=max(residual,default=0.),order=list(order),
                final_mm=(1000.*((tcp[-1,:,:,3]-initial[:,:,3])@u)*[1.,-1.]).tolist())


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    field,rec = d.get('field'),d.get('recovery')
    frames = observed['images']
    result = dict(complete=False,shots=[],pairs=[],confirmed=False)
    names = list(KEYS[:len(frames)])
    check(len(frames)<=5 and names==(field['frames'] if field else [])
          and len({v['digest'] for v in frames})==len(frames),'wrong closed shutters')
    if not field:
        check(not r['passed'] and not rec,'missing exposure')
        return result
    order = trial.ORDERS[SLOTS.index(folder.name)]
    check(rec['checkpoint']==fixture.checkpoint(d) and rec['complete']==field['complete']==r['passed'],
          'unbound closed checkpoint')
    prefix = matched(exp,folder,files,r,nodes,tcp)
    motion = movement(rec,tcp,u,order)
    result.update(prefix=prefix,motion=motion)
    pair = d['third']
    for i,(key,item) in enumerate(zip(names,frames,strict=True)):
        row = d[key]
        at = camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))
        tick = TICKS[i]
        check(row['serial']==i and at.epoch==0 and at.ecm==trial.HOME and row['digest']==item['digest']
              and at.tick==tick and at.sensor==pair['sensor'] and at.stamp==r['monitor'][tick-1]['time_s']
              and abs(at.stamp-pair['stamp']-.05*(tick-353))<1.e-7 and row['entropy']==[d['seed'],353,i]
              and row['before']==row['after'] and row['clock']==camera.assess(True,row['clock']['ms'])
              and files[folder.name+'/'+key+'.npz']==row['sha256'],'unverified wide shutter')
        pose = camera.check_proof(row['before'],at,pair['render_targets']['wide'])
        check(trial.s.station(pose)==pair['returned']==d['station_audit'],'camera moved')
        change = field['lens'][i]
        proof = row['before']
        check(change['start']==at.stamp and change['restored'] is True
              and session.matches(change['original'],session.REVIEW)
              and session.matches(change['wide'],session.FIELD)
              and change['wide']==[*proof['size'],proof['angle']]
              and session.matches(change['final'],tuple(change['original'])),'changed field or lens')
        visibility = prior.visibility(folder,files,key,item,pose,nodes[tick-1],r['monitor'][tick-1])
        result['shots'].append(dict(tick=tick,clock=row['clock'],components=item['boxes'],
            detect=camera.assess(True,item['component_ms']),**visibility))
    expected = [(i,j) for i,j in reader.PAIRS if j<len(frames)]
    check(expected==[(p['i'],p['j']) for p in observed['pairs']],'missing comparisons')
    for (i,j),p in zip(expected,observed['pairs'],strict=True):
        a,b = TICKS[i]-1,TICKS[j]-1
        actual = 1000.*((tcp[b,:,:,3]-tcp[a,:,:,3])@u)*[1.,-1.]
        outer = [float((1-2*k)*1000.*np.median((nodes[b,4:8,c]-nodes[a,4:8,c])@u))
                 for k,c in enumerate((1,22))]
        result['pairs'].append(dict(p,tcp_mm=actual.tolist(),outer_mm=outer,
            drift_mm=[r['monitor'][b]['health'][arm]['drift_mm'] for arm in ARMS]))
    if not rec['complete']:
        return result
    check(len(field['lens'])==len(frames)==5 and motion['verified']==12 and
          r['checkpoints']['visual_field']['edges']==r['checkpoints']['visual_follow_2']['edges'],
          'incomplete field or new cut')
    result.update(complete=True,confirmed=prefix['matched'],process_ms=observed['process_ms'])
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
        and row['field']['complete'] and row['field']['confirmed'] and len(row['field']['shots'])==5 and
        row['field']['motion']['verified']==12 and row['field']['motion']['stationary_max_mm']<=.01)


def audit_pair(p):
    check(p['missing']==2 and list(p['result'])==list(eye.SIDES) and len(p['tcp_mm'])==2
          and len(p['outer_mm'])==2 and np.isfinite([p['tcp_mm'],p['outer_mm'],p['drift_mm']]).all(),
          'missing movement evidence')
    for results in p['result'].values():
        check(list(results)==list(eye.METHODS),'unregistered method')
        for m in eye.METHODS[:-1]:
            z = results[m]
            check(z['state']==eye.direction(z['mm']) and (z['mm'] is None or
                  z['cycle_px']<=.75 and all(z[k]['score']>=.8 and z[k]['coverage']>=.75 for k in
                  ('forward','reverse'))),'unverified optical label')
        a,b = [results[m]['state'] for m in eye.METHODS[:-1]]
        check(results['agreement']==dict(state=a if a==b else 'unresolved'),'wrong agreement')


def statistics(pairs,method):
    result = dict(comparisons=len(pairs),joint=0,missing=0,wrong=0,opposite_alarms=0,
                  static=[0,0],single=[0,0],both=[0,0])
    for side in eye.SIDES:
        result[side] = dict(correct=0,wrong=0,missing=0,missed_motion=0,quiet_alarms=0,errors_mm=[])
    for p in pairs:
        truth = [eye.direction(v) for v in p['tcp_mm']]
        expected = ('static','single','both')[sum(v!='quiet' for v in truth)]
        states = [p['result'][side][method]['state'] for side in eye.SIDES]
        correct = states==truth
        result[expected][1] += 1
        result[expected][0] += int(correct)
        result['joint'] += int(correct)
        result['missing'] += int('unresolved' in states)
        result['wrong'] += int(not correct and 'unresolved' not in states)
        for j,side in enumerate(eye.SIDES):
            bucket = result[side]
            label,ref = states[j],truth[j]
            bucket['correct' if label==ref else 'missing' if label=='unresolved' else 'wrong'] += 1
            false_alarm = ref=='quiet' and label not in ('quiet','unresolved')
            bucket['missed_motion'] += int(ref!='quiet' and label!=ref)
            bucket['quiet_alarms'] += int(false_alarm)
            result['opposite_alarms'] += int(expected=='single' and false_alarm)
            mm = p['result'][side][method].get('mm')
            if mm is not None:
                bucket['errors_mm'].append(abs(mm-p['tcp_mm'][j]))
    for side in eye.SIDES:
        errors = result[side].pop('errors_mm')
        result[side]['p95_mm'] = float(np.percentile(errors,95)) if errors else None
    return result


def summarize(rows,batch):
    check(list(rows)==list(SLOTS)==list(batch['cases']),'wrong paired histories')
    for k,row in rows.items():
        rec = row['field']
        shots = rec['shots']
        check(row['verified']==verified(row) and rec['complete']==(row['outcome']=='completed')
              and rec['confirmed']==(rec['complete'] and rec['prefix']['matched'])
              and [s['tick'] for s in shots]==list(TICKS[:len(shots)])
              and [(r['i'],r['j']) for r in rec['pairs']]==[(i,j) for i,j in reader.PAIRS if j<len(shots)],
              'unearned physical credit')
        order = trial.ORDERS[SLOTS.index(k)]
        for p in rec['pairs']:
            audit_pair(p)
            targets = np.zeros((5,2))
            targets[2,order[0]] = .3
            targets[3:] = .3
            check(np.allclose(p['tcp_mm'],targets[p['j']]-targets[p['i']],rtol=0.,atol=.02),
                  'changed unilateral label')
    shots = [s for row in rows.values() for s in row['field']['shots']]
    pairs = [p for row in rows.values() for p in row['field']['pairs']]
    stats = {m:statistics(pairs,m) for m in eye.METHODS}
    physical = all(row['verified'] for row in rows.values())
    eligible = [m for m,v in stats.items() if physical and v['joint']==24 and
                not v['opposite_alarms'] and v['static']==v['single']==v['both']==[8,8]]
    return dict(slots=len(rows),verified=sum(r['verified'] for r in rows.values()),
        matched=sum(r['field']['confirmed'] for r in rows.values()),closures=[r['closures'] for r in rows.values()],
        off_axis=sum(len(r['damage']['off_centre']) for r in rows.values()),
        observations=len(shots),right_possible=sum(screen.possible(s['psm3']) for s in shots),
        exposure_200_ms=sum(s['clock']['timely_200_ms'] for s in shots),
        components_200_ms=sum(s['detect']['timely_200_ms'] for s in shots),
        comparisons_200_ms=sum(camera.assess(True,p['read_ms'])['timely_200_ms'] for p in pairs),
        refused={k:r['error'] for k,r in rows.items() if not r['verified']},
        methods=stats,comparisons=len(pairs),negative_checks=sum(p['missing'] for p in pairs),
        directions_only=eligible,physical_passed=physical,active_recovery=0,
        complete_cuts=0,authority=False,qualification=False)


def score(exp,pin):
    batch,first,second,pairs,repeat = verify(exp,pin)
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
            stats,nodes,tcp,axes = support.trace(folder,d,r,batch)
            with patch.object(old.stage,'receipts',entry_receipts):
                history = chain.initial(exp,folder,batch,d,r,first[n],runtime,nodes,axes)
            held,_ = chain.continuation(exp,batch,d,r,second[n],{},nodes)
            visits = chain.paired_decisions(exp,batch,d,second[n],pairs[n])
            rec = field(exp,d,r,repeat[n],files,folder,nodes,tcp,axes[0])
            item = rows[n] = dict(outcome=r['outcome'],error=r.get('error'),support=stats,
                closures=d['closures'],damage=chain.damage(exp,folder,d,r,nodes,axes),
                entry=history,hold=held,visits=visits,field=rec)
            item['verified'] = verified(item)
    report = summarize(rows,batch)
    verify(exp,pin)
    out = exp.OUT/'field'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print({k:v for k,v in report.items() if k!="methods"},flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
