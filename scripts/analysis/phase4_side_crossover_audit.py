"""Sealed crossover assessment. Pair and grade physical evidence after freezing visual results."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_side_crossover as trial
import phase4_shaft_crossover as reader
import phase4_side_return_audit as last
from phase4_side_return_audit import (source,replay,camera,live,read,sha,emit,check,SLOTS,chain,old,
    entry_receipts,current,session,ARMS,support,screen,eye,audit_pair,statistics,material,STATES)
from phase4_side_probe_audit import fixture,prior

KEYS,TICKS = trial.KEYS,trial.TICKS
FINAL = 383


def setup(exp,pin):
    with patch.object(source,'reader',reader):
        return dict(source.setup(exp,pin),scorer=sha(Path(__file__)),base=sha(Path(source.__file__)),
                    progress=sha(Path(reader.progress.__file__)),original=sha(Path(reader.baseline.__file__)),
                    width=sha(Path(last.geometry.__file__)),material=sha(Path(last.__file__)),
                    methods=list(reader.METHODS))


def predict(exp,pin):
    with patch.object(source,'optical',trial.optical),patch.multiple(replay,one=source.one,setup=setup):
        replay.predict(exp,pin)


def verify(exp,pin):
    with patch.object(replay,'setup',setup):
        return replay.verify(exp,pin)


def matched(exp,folder,files,r,nodes,tcp):
    prefix = folder.name+'/'
    base = exp.previous.OUT
    check(all(sha(root/key)==value for root,items in ((base,read(base/'lock.json')),(folder.parent,files))
              for key,value in items.items() if key.startswith(prefix) and key.endswith('.npz')),
          'changed paired files')
    return source.matched(exp,folder,files,r,nodes,tcp)


def movement(rec,tcp,u,order):
    check(np.array_equal(rec['initial'],tcp[352]) and np.array_equal(rec['axis'],u)
          and rec['steps']==len(tcp) and rec['order']==list(order),'changed fixture start')
    initial = tcp[352]
    plan = list(trial.trajectory(order))
    checked = 0
    residual = []
    held = []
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
        no_change = i>0 and plan[i-1][1]==target
        if no_change:
            held.append(i+1)
        for j in (start,start+1):
            check(not no_change or np.array_equal(tcp[j],tcp[start-1]),'uncommanded motion on hold')
            proof = trial.feedback(initial,u,target,tcp[j])
            current_tcp = tcp[j,:,:,3]
            stationary = 1-index
            residual.append(float(1000.*np.linalg.norm(current_tcp[stationary]-tcp[start-1,stationary,:,3])))
        check(all(np.allclose(v,e['proof'][k],rtol=0.,atol=1.e-8) for k,v in proof.items()),
              'unconfirmed position')
        checked += 1
    if rec['complete']:
        check(checked==rec['epoch']==14 and len(tcp)==FINAL and np.array_equal(tcp[-1],tcp[-2]),
              'incomplete fixture or uncommanded final motion')
    return dict(verified=checked,holds=held,stationary_max_mm=max(residual,default=0.),order=list(order),
                final_mm=(1000.*((tcp[-1,:,:,3]-initial[:,:,3])@u)*[1.,-1.]).tolist())


def shutters(exp,d,r,observed,files,folder,nodes,tcp,u):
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
    check(len(field['lens'])==len(frames)==5 and motion['verified']==14 and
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
        row['field']['motion']['verified']==14 and row['field']['motion']['stationary_max_mm']<=.01)


def compare_prefixes(logs,ids,pairs,anchor,replayed,complete):
    """Keep the live results. Do not substitute replays for refusals or disagreements."""
    check(len(replayed)==max(0,len(ids)-2) and len(logs)<=len(replayed)
          and (not complete or len(logs)==len(replayed)==3),'missing checkpoint')
    for i,row in enumerate(replayed):
        n = i+3
        base = reader.baseline.classify(ids[:n],[v for v in pairs if v['j']<n])
        check(row['original']==base and list(row['labels'])==list(reader.progress.METHODS),
              'unbound optical label')
        if n==3 or base['side'] is None:
            check(row['progress']=={} and all(v==base['state'] for v in row['labels'].values()),
                  'lost original veto')
        else:
            table = {(p['i'],p['j']):p['result'][base['side']] for p in pairs if p['j']<n}
            a,b = table[1,n-1],table[2,n-1]
            check(reader.progress.distances(a,b)==row['progress']['distances'] and
                  all(len(row['progress'][m])==2 and row['labels'][m]==reader.progress.label(
                      row['progress'][m],a,b) for m in reader.progress.METHODS),'changed fraction')
    for i,log in enumerate(logs):
        check(log['anchor']==anchor and log['digests']==ids[:i+3] and log['tick']==TICKS[i+2]
              and len(log['assessments'])==i+1 and np.isfinite(log['process_ms'])
              and log['process_ms']>0,'invalid passive record')
    return [v['assessments']==replayed[:i+1] for i,v in enumerate(logs)]


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    result = shutters(exp,d,r,observed,files,folder,nodes,tcp,u)
    logs = d.get('field',{}).get('passive',[])
    ids = [v['digest'] for v in observed['images']]
    anchor = d['observations']['arrival']['digest'] if ids else None
    replayed = observed.get('assessments',[])
    same = compare_prefixes(logs,ids,result['pairs'],anchor,replayed,result['complete'])
    result.update(passive=logs,replayed=replayed,reproduced=same,ids=ids,anchor=anchor,
                  material=[material(r,nodes,tcp,u,t) for t in (*TICKS[1:],FINAL)
                            if t<=len(r['tracking'])])
    return result


def actual(rec,order):
    """Obtain stages from measured motion, then check the requested schedule independently."""
    index,mid,end = order
    targets = np.zeros((5,2))
    targets[2:,index] = [.30,.05*(6-mid),.05*(6-end)]
    for p in rec['pairs']:
        audit_pair(p)
        check(np.allclose(p['tcp_mm'],targets[p['j']]-targets[p['i']],rtol=0.,atol=.02),
              'changed stimulus')
    count = len(rec['passive'])
    if not count:
        return []
    positions = np.asarray([p['tcp_mm'] for p in rec['pairs'] if p['i']==1])
    check(positions.shape[0]>=count and positions[0,index]>.12 and np.all(abs(positions[:,1-index])<=.02),
          'wrong active side')
    progress = 1.-positions[:count,index]/positions[0,index]
    expected = [0.,mid/6.,end/6.][:count]
    output = []
    for fraction,planned in zip(progress,expected,strict=True):
        labels = [v for v,centre in zip(STATES,(0.,.5,1.),strict=True)
                  if abs(fraction-centre)<.25 and abs(planned-centre)<.25]
        check(len(labels)==1,'ambiguous physical return state')
        output.append(dict(side=eye.SIDES[index],state=labels[0],fraction=float(fraction)))
    return output


def decision(record,method):
    return record['original']['state'] if method=='original' else record['labels'][method]


def grade(records,method,eligible):
    result = dict(n=len(records),side=0,states={key:0 for key in STATES},correct=0,refused=0,
                  wrong=0,false_returns=0,problems=[])
    for key,step,truth,record in records:
        state = decision(record,method)
        same_side = record['original']['side']==truth['side']
        result['side'] += int(same_side)
        if same_side and state==truth['state']:
            result['correct'] += 1
            result['states'][state] += 1
        else:
            result['false_returns'] += int(state=='returned')
            result['refused' if state==reader.baseline.UNKNOWN else 'wrong'] += 1
            result['problems'].append(dict(slot=key,tick=step,actual=truth['state'],predicted=state,
                                           side=record['original']['side']))
    result['retained'] = eligible and result['correct']==12 and result['states']==dict(
        displaced=5,partial=5,returned=2) and not result['false_returns']
    return result


def summarize(rows,batch):
    check(list(rows)==list(SLOTS)==list(batch['cases']),'wrong cohort')
    records,costs = [],[]
    reproduced = 0
    for key,row in rows.items():
        rec = row['field']
        order = trial.ORDERS[SLOTS.index(key)]
        n = len(rec['shots'])
        check(row['verified']==verified(row) and rec['complete']==(row['outcome']=='completed')
              and rec['confirmed']==(rec['complete'] and rec['prefix']['matched'])
              and [s['tick'] for s in rec['shots']]==list(TICKS[:n]) and len(rec['ids'])==n
              and [(p['i'],p['j']) for p in rec['pairs']]==[(i,j) for i,j in reader.PAIRS if j<n],
              'unbound record')
        if rec['complete']:
            plan = list(trial.trajectory(order))
            held = [i+1 for i in range(1,len(plan)) if plan[i-1]==plan[i]]
            check(rec['motion']['order']==list(order) and rec['motion']['holds']==held and
                  [v['tick'] for v in rec['material']]==[*TICKS[1:],FINAL] and
                  rec['confirmed']==(rec['prefix']==dict(images=28,identical=28,physical=True,matched=True)),
                  'changed crossover')
        same = compare_prefixes(rec['passive'],rec['ids'],rec['pairs'],rec['anchor'],
                                rec['replayed'],rec['complete'])
        check(same==rec['reproduced'] and rec['actual']==actual(rec,order),'changed labels')
        reproduced += sum(same)
        for log,truth in zip(rec['passive'],rec['actual'],strict=True):
            records.append((key,log['tick'],truth,log['assessments'][-1]))
            costs.append(log['process_ms'])
    shots = [s for row in rows.values() for s in row['field']['shots']]
    pairs = [p for row in rows.values() for p in row['field']['pairs']]
    stats = {m:statistics(pairs,m) for m in eye.METHODS}
    physical = all(row['verified'] for row in rows.values())
    eligible = physical and len(pairs)==28 and reproduced==12
    causal = {m:grade(records,m,eligible) for m in reader.METHODS}
    return dict(slots=len(rows),verified=sum(r['verified'] for r in rows.values()),
        matched=sum(r['field']['confirmed'] for r in rows.values()),closures=[r['closures'] for r in rows.values()],
        off_axis=sum(len(r['damage']['off_centre']) for r in rows.values()),reproduced=reproduced,
        observations=len(shots),right_possible=sum(screen.possible(s['psm3']) for s in shots),
        exposure_200_ms=sum(s['clock']['timely_200_ms'] for s in shots),
        components_200_ms=sum(s['detect']['timely_200_ms'] for s in shots),
        comparisons_200_ms=sum(camera.assess(True,p['read_ms'])['timely_200_ms'] for p in pairs),
        online_200_ms=sum(t<=200 for t in costs),median_ms=float(np.median(costs)) if costs else None,
        refused={k:r['error'] for k,r in rows.items() if not r['verified']},
        causal=causal,methods=stats,comparisons=len(pairs),negative_checks=sum(p['missing'] for p in pairs),
        physical_passed=physical,active_recovery=0,complete_cuts=0,authority=False,qualification=False)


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
            rec['actual'] = actual(rec,trial.ORDERS[SLOTS.index(n)])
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
