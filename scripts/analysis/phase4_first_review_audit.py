"""Independently replay both optical histories before accessing damage or contact scores."""
from unittest.mock import patch

import numpy as np

import phase4_first_advance_audit as prior
from phase4_first_advance_audit import (check,read,sha,emit,stage,audit,host,bind,window,shutter,guard,
                                       pairs,grip,SLOTS,geo,reach,gate,Locked,opening,path)
import phase4_open_arrival as optical
import phase4_first_bite as bite


from phase4_first_advance_audit import archive,frame,optics
from phase4_first_bite_audit import damage,stroke
import phase4_first_review as review


def predict(exp,pin):
    batch = audit.closed.verify(exp,pin)
    lock = read(exp.OUT/'lock.json')
    out = exp.REPORT
    out.mkdir(exist_ok=False)
    emit(out/'start.json',dict(lock=sha(exp.OUT/'lock.json'),registration=lock['registration.json'],
                               protocol=batch['binding'],sources=batch['acquisition_sources']))
    sensor = exp.sensor
    models,selection = bind.host.parameters()
    predictions = {}
    with (patch.object(sensor,'OUT',exp.OUT),patch.dict(sensor.packet.VIEWS,exp.camera.VIEWS),
          sensor.ADAPTER.run.__globals__['channel']() as pipe,
          exp.entry.roi.channel(models,selection) as narrow):
        for name in SLOTS:
            folder = exp.OUT/name
            log = read(folder/'run.json')
            entry = log.get('pair')
            predictions[name] = None
            if not entry:
                continue
            bind.reset(pipe,narrow)
            def pixels(kind):
                return sensor.load(folder,'arrival',1,kind,entry['frames'],lock)
            wide = pixels('wide')
            rgb,z = bind.response.mapped(wide[0]),wide[1]
            R,t = sensor.validate_camera(entry)
            row = bind.host.wide_read(pipe,(rgb,z),(0,4),True,dict(R=R,t=t))
            row.update(post_bite_mm=None)
            commit = entry['committed']
            check(pipe.request(dict(commit=commit,tick=4,state='READ'))==dict(committed=commit),'replay commitment')
            detail = pixels('narrow')
            predictions[name] = dict(wide=row,wide_hash=bind.host.optics.fingerprint((rgb,z)),
                                     narrow=narrow.read(detail),narrow_hash=bind.host.optics.fingerprint(detail))
            if 'second' in log:
                check(commit,'second review without intact history')
                second = log['second']
                wide,detail = [sensor.load(folder,'park',1,k,second['frames'],lock) for k in exp.KINDS]
                rgb,z = bind.response.mapped(wide[0]),wide[1]
                R,t = sensor.validate_camera(second)
                row = bind.host.wide_read(pipe,(rgb,z),(1,13),False,dict(R=R,t=t))
                predictions[name]['second'] = dict(wide=row,wide_hash=bind.host.optics.fingerprint((rgb,z)),
                    narrow=narrow.read(detail),narrow_hash=bind.host.optics.fingerprint(detail))
    with (review.gauge.channel(*archive.constants(),True) as gauge,
          patch.dict(host.packet.VIEWS,work=window.VIEW),exp.entry.wall.channel(archive.constants()) as closed,
          optical.channel(archive.constants()) as opened):
        for name in SLOTS:
            folder = exp.OUT/name
            log = read(folder/'run.json')
            bundle = predictions[name] = dict(pair=predictions[name],work={},open=None,advanced=None)
            gauge.reset()
            closed.reset()
            for tag in log['captures']:
                arrays = frame(folder,tag,lock[name+'/'+tag+'.npz'])
                bundle['work'][tag] = closed.read(arrays)
                if tag=='arrival':
                    bundle['anchor'] = gauge.read(arrays)
            for key in review.EYES:
                if key in log:
                    bundle[key] = gauge.read(frame(folder,key,lock[name+'/'+key+'.npz']))
            if 'open' in log:
                opened.reset()
                arrays = frame(folder,'open',lock[name+'/open.npz'])
                bundle['open'] = opened.read(arrays)
                if 'advanced' in log:
                    arrays = frame(folder,'advanced',lock[name+'/advanced.npz'])
                    bundle['advanced'] = opened.read(arrays)
    audit.closed.verify(exp,pin)
    emit(out/'predictions.json',predictions)
    emit(out/'lock.json',{k:sha(out/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(out/'lock.json'),flush=True)


def support(result,nodes,frame):
    policy = grip.fixture.parent.joint.pilot.parent.policy
    track,monitor = result['tracking'],result['monitor']
    check(len(track)==len(monitor)==len(nodes)>128 and all(
        i['phase']=='preload' for i in track[:128]),'incomplete support history')
    stats = dict(steps=len(track))
    minimum_deep = {k:[] for k in grip.ARMS}
    for i,(row,sample,xyz) in enumerate(zip(track,monitor,nodes,strict=True)):
        check(sample['time_s']==row['time_s'] and (i==0 or sample['time_s']>track[i-1]['time_s'])
              and sample['closures']==row['closures']==int(i>=195)
              and (i<195 or row['phase']==('first_bite' if i<203 else 'closed_retrace' if i<248 else 'post_work')),'unsynchronized support or closure')
        contacts = sample['contacts']
        found = policy.supports(xyz,contacts,*frame[:2],result['effective_grip']['layer_m'])
        for arm in grip.ARMS:
            check(sorted(x['node'] for x in contacts[arm])==sorted(row[arm]['ids'])
                  and len(found[arm])>=2,'unmatched or shallow contact')
            minimum_deep[arm].append(len(found[arm]))
    for arm in grip.ARMS:
        common = set.intersection(*(set(x[arm]['ids']) for x in track))
        minimum = min(x[arm]['deepest_mm'] for x in track)
        check(len(common)>=3 and minimum>=2.5,'lost grasp')
        stats[arm] = dict(retained=len(common),deepest_mm=minimum,min_deep_nodes=min(minimum_deep[arm]))
    return stats


def mechanics(folder,log,r,batch):
    check(r['batch_sha256']==sha(folder.parent/'registration.json')==log['registration_sha256']
          and r['run_sha256']==sha(folder/'run.json') and r['dedicated']['exited']
          and r['dedicated']['ports_free'] and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and log['slot']==folder.name and log['authorized'] is False and log['closures'] in (0,1)
          and log['mode']=='closed_first_review_only' and not log['returned'] and not log['confirmed']
          and log['spent'] is bool(log.get('opening',{}).get('issued'))
          and bool(log['closures']) is bool(log.get('bite',{}).get('issued'))
          and log['closed'] is bool(log['closures'] or not log['spent'])
          and log['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and len(r['moves'])<=7,'invalid live fixture')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        frame = geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])>=128
          and pairs.joint.digest(nodes,tcp,*frame[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name],'changed preload')
    stats = support(r,nodes,frame) if len(nodes)>128 else dict(steps=len(nodes))
    unchanged = read(folder/'uncut.json')==read(folder/'final.json')
    alarms = [a for a in r['rcm'] if a['failures'] or a['collision_blocks'] or a['max_drift_m']>.0005]
    healthy = all(all(h['state']=='stable' for h in m['health'].values()) for m in r['monitor'])
    if not log['closures']:
        check(unchanged and not r['tissue']['cut'] and not r['tissue']['seam_releases']
              and not r['tissue']['cut_events'] and len(nodes)<=195,'damage before closure')
    check(not r['tissue']['torn'] and not alarms and healthy,'mechanical violation')
    return stats,nodes,frame


def closure(exp,folder,log,r,stroke):
    row = log['advanced']
    item = log['bite']
    before,after = item['before'],item['after']
    token = bite.Permit(row).spend(row,row['stamp'],195,10,log['pair']['sensor'],
                                   before['psm2']['q'],before['psm2']['joints'])
    check(item['issued'] and item['ticket']==token and item['value']==0. and log['closed']
          and log['closures']==1 and before==log['stroke']['after'] and not log['ready']
          and item['steps']==203<=len(r['monitor'])<=249 and item['stamp']==r['monitor'][202]['time_s']
          and abs(item['stamp']-row['stamp']-.4)<1.e-7 and before['psm2']['q']==after['psm2']['q']
          and all(before[k]==after[k] for k in ('psm1','psm3'))
          and np.allclose(after['psm2']['joints'],0.,rtol=0.,atol=1.e-6),'unbound native closure')
    before_edges,after_edges = read(folder/'uncut.json'),read(folder/'final.json')
    observed = damage(before_edges,after_edges)
    stats = r['tissue']
    events = stats['cut_events']
    checkpoint = r['checkpoints'].get('visual_bite')
    check(sha(folder/'uncut.json')==read(folder.parent/'lock.json')[folder.name+'/uncut.json'],
          'unlocked network')
    state = exp.first.cut.inspect_edges(exp.first.cut.DamageBaseline(before_edges),after_edges,stats,
                                         1,9)
    verified = bool(checkpoint and checkpoint['t']==item['stamp'] and checkpoint['edges']==state
                    and checkpoint['closures']==1 and len(events)==1 and events[0]['t']==row['stamp']
                    and observed['exact_three'] and observed['lost']==stroke['actual']['lost']
                    and state['prefix_rows']==state['farthest_row_end']==3
                    and state['farthest_partial_row_end']==3 and state['newly_dead_edges']==6
                    and not stats['torn'] and stats['cut']+stats['seam_releases']==6)
    return dict(observed,passed=verified,edges=state,events=events,stamp=item['stamp'],
                native_cut=stats['cut'],seam=stats['seam_releases'])


def reverse(log,r,bite):
    commands = review.reverse(log['observations'],r['moves'][:4])
    trail = log['reverse']
    check(len(trail)==len(r['moves'])-4==3,'missing retrace')
    arm = log['bite']['after']
    start = log['bite']['stamp']
    for i,(q,item,move) in enumerate(zip(commands,trail,r['moves'][4:],strict=True)):
        end = item['end']
        step = 218+15*i
        record = r['checkpoints']['visual_retrace_'+str(i)]
        check(move['accepted'] and move['closed'] and move['q']==q.tolist()==item['q']
              and item['before']==arm and item['steps']==step and item['start']==start
              and abs(end-start-.75)<1.e-7 and record['t']==end==r['monitor'][step-1]['time_s']
              and record['edges']==bite['edges'] and record['closures']==1
              and all(item['after'][k]==arm[k] for k in ('psm1','psm3'))
              and np.allclose(item['after']['psm2']['q'],q,rtol=0.,atol=1.e-6)
              and item['after']['psm2']['joints']==[0.,0.],'changed trail or damage during reverse')
        arm,start = item['after'],end
    return len(trail)


def work(exp,folder,log,r,pred):
    arrival = log['observations']['arrival']
    anchor = log['anchor']
    check(anchor['result']==pred['anchor']['result'] and not pred['anchor']['late']
          and 0.<anchor['ms']<=arrival['parts_ns'][3]*1.e-6,'changed anchor')
    gauge = review.reference(arrival,pred['anchor'])
    review.after_open(gauge,dict(log['advanced'],call=pred['advanced']))
    results = {}
    tokens = {row['digest'] for row in log['observations'].values()}
    tokens.update(log[key]['digest'] for key in ('open','advanced'))
    tokens.update(log['pair'][k] for k in ('wide_digest','narrow_hash','wide_hash'))
    for i,key in enumerate(review.EYES):
        check((key in log)==(key in pred),'missing post-bite replay')
        if key not in log:
            break
        row = log[key]
        shot = row['shutter']
        stamp = row['stamp']
        shutter.validate(shot,log['pair']['sensor'],stamp,11+i,'work')
        exp.single_session(row['lens'],11+i)
        guard(exp,log[key+'_guard'],row)
        token = optics.fingerprint(frame(folder,key,row['sha256']))
        check(token==row['digest'] and token not in tokens and row['steps']==248+i
              and stamp==r['monitor'][247+i]['time_s'] and row['q']==log['reverse'][-1]['after']['psm2']['q']
              and row['jaws']==[0.,0.] and all(shutter.matches(shot[k],exp.lens.WORK)
                                              for k in ('before','during','after'))
              and len(row['parts_ns'])==6 and min(row['parts_ns'])>0
              and row['ms']==sum(row['parts_ns'])*1.e-6 and 0.<row['call']['ms']<=row['parts_ns'][3]*1.e-6,
              'changed post-bite image, pose or time')
        tokens.add(token)
        matched = pred[key]['result']==row['call']['result'] and not pred[key]['late']
        mm = None
        try:
            mm = review.reading(gauge,dict(row,call=pred[key]),i)
        except (ValueError,bind.fsm.Stop):
            check(not row['consumed'],'post-bite replay refusal')
        check(row['consumed'] is (row['mm'] is not None and row['ms']<=200.),'changed WORK acceptance')
        results[key] = dict(mm=mm,ms=row['ms'],matched=matched,accepted=row['consumed'],
                            passed=matched and row['consumed'] and mm==row['mm'] and abs(mm-3.)<=.8,
                            refusal=row.get('refusal'))
        if not row['consumed']:
            check('second' not in log and len(r['monitor'])==248+i and (i==1 or 'park' not in log),
                  'continued after refused post-bite WORK')
            break
    return results


def pair_grade(exp,pair,log,batch,pred,models,selection):
    witness = review.witness(log)
    accepted = pair['accepted']
    check(pair['pose']==batch['binding']['review'] and pair['work']==witness
          and pair['returned']==log['station_audit'] and list(pair['frames'])==list(exp.KINDS)
          and pair['sensor']==witness['sensor'] and pair['stamp']==witness['stamp'],
          'missing second pair or final camera')
    exp.at(exp.sensor.validate_camera(pair),batch['review'])
    guards = pair['guards']
    check(len(guards)==5+int(accepted) and guards[0]['actual']==log['before_review']
          and guards[-1]['actual']==pair['returned'],'missing review guards')
    for i,g in enumerate(guards):
        home = i in (0,len(guards)-1)
        check(g['arms']==log['reverse'][-1]['after'],'unverified closed station')
        exp.at(exp.sensor.validate_camera(g['actual']),batch['station'] if home else pair)
        exp.sync.review.validate(g['sample'],True,pair['stamp'])
        check(g['pose']==(batch['binding']['camera'] if home else pair['pose']),'wrong station')
        if not home:
            check(g['actual']=={k:pair[k] for k in ('cam_R','cam_t')}
                  and g['sample']['digest']==guards[1]['sample']['digest'],'mismatched stationary guard')
    for i,kind in enumerate(exp.KINDS):
        image = pair['frames'][kind]
        exp.post_receipt(image['shutter'],witness['sensor'],witness['stamp'],i+3)
        parts = image['parts_ns']
        check(len(parts)==4 and all(type(t) is int and t>0 for t in parts)
              and sum(parts)*1.e-6==image['acquisition_ms']==pair['acquisition_ms'][i]
              and pair[kind]['ready_to_reply_ms' if not i else 'ready_ms']>=sum(parts[2:])*1.e-6,
              'unaccounted image time')
    check(pair['elapsed_ms']>=sum(pair['acquisition_ms'])+sum(g['sample']['ns'] for g in guards)*1.e-6,
          'incomplete visit time')
    def core(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms') and k!='post_bite_mm'}
    row,obs = pair['wide'],pair['narrow']['result']
    matched = (core(row)==core(pred['wide']) and obs==pred['narrow']['result'] and not pred['narrow']['late']
               and pred['wide']['ready_to_reply_ms']<=200.
               and all(pair[k]==pred[k] for k in ('wide_hash','narrow_hash')))
    # Recreate the initial commit and actual conservative advance, never reset the gate after a veto.
    veto = bind.host.Veto(models,selection)
    bind.checked(veto,log['pair'])
    model,limits,_ = reach.constants()
    decision = exp.inspect(log['open'],log['observations']['settled'],log['opening']['ticket'],
                           batch['station'],model,limits,veto)
    check(decision==log['open']['decision'] and veto.phase=='review','changed first advance')
    try:
        verdict = review.reconcile(veto,pair,witness)
    except bind.fsm.Stop:
        check(not accepted,'different review refusal')
    else:
        check(accepted and pair['verdict']==dict(vars(verdict),token=list(verdict.token)),
              'different second verdict')
    interval = row.get('interval_mm')
    primary,secondary = row.get('s_hat_mm'),obs.get('mm')
    accurate = bool(accepted and matched and obs['prefix']==3 and interval[0]<=3.<=interval[1]
                    and all(abs(v-3.)<=.80 for v in (primary,secondary)))
    return dict(accepted=accepted,matched=matched,wide=row['action'],narrow=obs.get('decision'),
                prefix=obs.get('prefix'),wide_mm=primary,narrow_mm=secondary,interval_mm=interval,
                bounds_mm=obs.get('bounds_mm'),passed=accurate,refusal=pair.get('refusal'),
                acquisition_ms=pair['acquisition_ms'],processing_ms=pair['processing_ms'],
                elapsed_ms=pair['elapsed_ms'],guards=len(guards))


def grade_slot(exp,name,batch,pred,models,selection,runtime):
    folder = exp.OUT/name
    log,r = read(folder/'run.json'),read(folder/'result.json')
    obs = log['observations']
    stage.receipts(log)
    exp.at(exp.sensor.validate_camera(log['station_audit']),batch['station'])
    check(list(log['guard_records'])==list(obs)==list(pred['work']) and obs and r['controller_sha256']==
          r['physics_sha256']==batch['controllers']['monitored'],'missing mechanical evidence')
    for tag,row in obs.items():
        event = log['guard_records'][tag]
        check(event['visits']==[],'unexpected secondary station')
        if 'parts_ns' in row:
            guard(exp,event,row)
        else:
            check(not row['consumed'] and len(event['work'])==1,'missing closed clock')
            exp.sync.review.validate(event['ordinary'],False,row['stamp'])
            exp.sync.review.validate(event['work'][0],True,row['stamp'])
            check(event['work'][0]['digest']==event['ordinary']['digest'],'guard mismatch')
    pair = log.get('pair')
    check(bool(pair)==bool(pred['pair'])==bool(obs.get('arrival',{}).get('consumed')),'missing first shot')
    original = stage.original.motions
    def prefix(moves,*args):
        check(len(moves)<=7 and (len(moves)<4 or not moves[3]['closed']),'unexpected fourth pose')
        return original(moves[:3],*args)
    with patch.object(stage.original,'motions',prefix):
        grade = stage.original.audit(folder,batch,Locked(pred['work']),runtime)
    first_log = dict(log,station_audit=log.get('before_review',log['station_audit']))
    grade['binding'] = audit.pair_grade(exp,pair,first_log,batch,pred['pair'],models,selection) if pair else None
    extra = sum(k in log for k in review.EYES)+len(log.get('second',{}).get('guards',[]))
    if not pair or not pair['accepted']:
        check(r['outcome']=='rejected' and len(r['moves'])<=1 and len(obs)<=3
              and not grade['approached'] and grade['support']['steps']<=144,'advanced after refusal')
    moved = 'advanced' in log
    check(bool(log.get('open'))==bool(pred['open'])==log['spent']
          and moved==bool(pred['advanced'])==(len(r['moves'])>=4)
          and r['truth']['contact_monitor']['snapshot']==len(obs)+int(log['spent'])+int(moved)+extra+
          (len(pair['guards']) if pair else 0),'missing safety transaction')
    grade.update(opening=None,arrival=None,stroke=None,bite=None,retraced=0,parked={},second=None)
    if log['spent']:
        grade['opening'] = opening(exp,folder,batch,log,r,pred['open'],False)
    else:
        check(r['outcome']=='rejected' and grade['support']['steps']<=177
              and not log.get('opening',{}).get('issued'),'invalid stop before opening')
    if moved:
        grade['arrival'] = opening(exp,folder,batch,log,r,pred['advanced'],True)
        grade['stroke'] = stroke(folder,log,r,runtime)
        if log['closures']:
            accepted = log.get('second',{}).get('accepted',False)
            check(log['advanced']['consumed'] and (('second' in log)==('second' in pred['pair']))
                  and (r['outcome']=='completed' and r['phase']=='complete' and r['passed']
                       and log['state']=='FIRST_REVIEW_HELD_FOR_SCORING' if accepted else
                       r['outcome']=='rejected' and not r['passed']),'incorrect outcome')
            grade['bite'] = closure(exp,folder,log,r,grade['stroke'])
            with np.load(folder/'support.npz',allow_pickle=False) as z:
                origin = z['nodes'][194,0,11:13].mean(0)
            front = path.distance(origin,grade['arrival']['decision']['front_m'])
            grade['bite']['front_mm'] = front
            grade['bite']['passed'] = grade['bite']['passed'] and front<=.4 and grade['arrival']['passed']
            grade['retraced'] = reverse(log,r,grade['bite'])
            grade['parked'] = work(exp,folder,log,r,pred)
            if 'second' in log:
                check(len(r['monitor'])==249,'unverified second station')
                grade['second'] = pair_grade(exp,log['second'],log,batch,pred['pair']['second'],models,selection)
        else:
            check(r['outcome']=='rejected' and len(r['monitor'])==195,'unexpected stop after arrival')
    else:
        check(r['outcome']=='rejected' and not log.get('stroke',{}).get('issued')
              and len(r['monitor'])<=180,'unexpected advance')
    return grade


def summarize(grades):
    check(list(grades)==SLOTS,'missing condition')
    prefix = stage.original.summarize(grades)
    pairs = [g['binding'] for g in grades.values() if g['binding']]
    opened = [g['opening'] for g in grades.values() if g['opening']]
    commits = sum(p['accepted'] and p['matched'] and p['negatives']==6 for p in pairs)
    timely = sum(p['elapsed_ms']<=200. for p in pairs)
    valid = sum(o['passed'] for o in opened)
    arrived = [g['arrival'] for g in grades.values() if g['arrival']]
    advances = [g['stroke'] for g in grades.values() if g['stroke']]
    verified = sum(o['passed'] for o in arrived)
    exact = sum(o['passed'] for o in advances)
    bites = [g['bite'] for g in grades.values() if g['bite']]
    confirmed = sum(b['passed'] for b in bites)
    ready = (confirmed==verified==exact==4 and commits==4 and prefix['shots']==prefix['replayed']==prefix['timely']==prefix['accurate']==32
             and prefix['support_steps']>=812 and prefix['closures']==4 and prefix['static_passed']==8
             and prefix['near']==prefix['near_accurate']==prefix['q5_directions']==prefix['optical']==16
             and prefix['projected']==prefix['exact']==prefix['intact']==8 and not prefix['off_centre']
             and prefix['min_room_mm']>0. and prefix['longest_mm']<=3. and valid==4)
    retraced = sum(g['retraced'] for g in grades.values())
    parked = [p for g in grades.values() for p in g['parked'].values()]
    second = [g['second'] for g in grades.values() if g['second']]
    on_time = sum(p['elapsed_ms']<=200. for p in second)
    reviewed = (ready and retraced==12 and prefix['support_steps']==996 and len(parked)==8
                and all(p['passed'] for p in parked) and len(second)==4 and all(p['passed'] for p in second))
    return dict(closed_prefix=prefix,pairs=len(pairs),commits=commits,matched=sum(p['matched'] for p in pairs),
                negatives=sum(p['negatives'] for p in pairs),excursion_timely=timely,
                opened=len(opened),replayed=sum(o['matched'] for o in opened),
                timely=sum(o['ms']<=200. for o in opened),verified=valid,
                advanced=len(advances),exact=exact,arrival_replayed=sum(a['matched'] for a in arrived),
                arrival_timely=sum(a['ms']<=200. for a in arrived),arrived=verified,
                native_bites=len(bites),verified_bites=confirmed,bite_passed=ready,
                retraced=retraced,parked=len(parked),parked_matched=sum(p['matched'] for p in parked),
                parked_verified=sum(p['passed'] for p in parked),second_pairs=len(second),
                second_matched=sum(p['matched'] for p in second),second_verified=sum(p['passed'] for p in second),
                second_accepted=sum(p['accepted'] for p in second),second_excursion_timely=on_time,
                review_passed=reviewed,passed=reviewed and timely==on_time==4,
                advance_authority=False,cut_authority=False,
                qualification=False,new_families=0)


def score(exp,pin):
    batch = audit.verify(exp,pin)
    out = exp.REPORT
    predictions = read(out/'predictions.json')
    check(list(predictions)==SLOTS,'changed replay coverage')
    models,selection = bind.host.parameters()
    runtime = stage.native.LuaRuntime()
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          patch.multiple(stage.original,mechanics=mechanics,Sequence=stage.control.Sequence)):
        grades = {n:grade_slot(exp,n,batch,predictions[n],models,selection,runtime) for n in SLOTS}
    report = summarize(grades)
    audit.verify(exp,pin)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(report,lock=pin,scores=sha(out/'scores.json'),physical=sha(exp.OUT/'lock.json')))
    print(report,flush=True)
