"""Independent score for the first closed reapproach. Structural data only after the optical lock."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_second_replay as replay
from phase4_second_replay import old,read,emit,check,sha,SLOTS,live,predict
import phase4_first_review_surface as surface
import phase4_second_landmark as landmark


def mechanics(exp,folder,log,r,batch):
    shots = log['closures']
    track,monitor = r['tracking'],r['monitor']
    completed = bool(log['continuation'].get('confirmed'))
    check(log['slot']==folder.name and r['batch_sha256']==sha(folder.parent/'registration.json')
          and log['registration_sha256']==r['batch_sha256'] and sha(folder/'run.json')==r['run_sha256']
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and log['restored'] is True
          and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and r['outcome']==('completed' if completed else 'rejected') and r['passed'] is completed
          and log['mode']==(exp.MODE if completed else 'closed_first_review_only')
          and (not completed or (r['phase']=='complete' and log['state']=='SECOND_APPROACH_HELD_FOR_SCORING'))
          and log['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and not (log['authorized'] or log['returned'] or log['confirmed']) and shots in (0,1)
          and log['spent'] is bool(log.get('opening',{}).get('issued'))
          and bool(shots) is bool(log.get('bite',{}).get('issued'))
          and log['closed'] is bool(shots or not log['spent'])
          and r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored']
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and len(r['moves'])<=8 and not r['tissue']['torn'],'invalid session or marker state')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<len(track)==len(monitor)==len(nodes)==len(tcp)<=265
          and old.pairs.joint.digest(nodes,tcp,*axes[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name]
          and all(not a['failures'] and not a['collision_blocks'] and a['max_drift_m']<=.0005 for a in r['rcm'])
          and all(all(h['state']=='stable' for h in m['health'].values()) for m in monitor),
          'invalid support archive, RCM or contacts')
    if not shots:
        check(len(nodes)<=195 and not r['tissue']['cut'] and not r['tissue']['cut_events']
              and not r['tissue']['seam_releases'] and read(folder/'uncut.json')==read(folder/'final.json'),
              'uncommanded damage')
    # Keep the exact first-stroke mechanical audit and verify every additional step independently.
    prefix = min(249,len(nodes))
    stats = old.support(dict(r,tracking=track[:prefix],monitor=monitor[:prefix]),nodes[:prefix],axes)
    policy = old.grip.fixture.parent.joint.pilot.parent.policy
    for i in range(249,len(nodes)):
        sample,row = monitor[i],track[i]
        check(sample['time_s']==row['time_s']>track[i-1]['time_s'] and row['phase']=='closed_second_approach'
              and sample['closures']==row['closures']==shots==1,'wrong extended history')
        contacts = sample['contacts']
        deep = policy.supports(nodes[i],contacts,*axes[:2],r['effective_grip']['layer_m'])
        for arm in old.grip.ARMS:
            check(sorted(v['node'] for v in contacts[arm])==sorted(row[arm]['ids']) and len(deep[arm])>=2,
                  'support lost in motion')
            stats[arm]['min_deep_nodes'] = min(stats[arm]['min_deep_nodes'],len(deep[arm]))
    for arm in old.grip.ARMS:
        common = set.intersection(*(set(x[arm]['ids']) for x in track))
        depth = min(x[arm]['deepest_mm'] for x in track)
        check(len(common)>=3 and depth>=2.5,'lost grasp')
        stats[arm].update(retained=len(common),deepest_mm=depth)
    stats['steps'] = len(nodes)
    return stats,nodes,axes


def holds(exp,batch,log,r,pred,nodes):
    times = dict(live.source.STEPS,next_near=264,next_confirm=265)
    tags = list(log['hold'])
    check(tags==list(pred['hold'])==list(live.ORDER[:len(tags)])
          and list(log['landmarks'])==list(pred['landmarks']),'changed HOLD roster')
    results,targets = {},{}
    R,t = exp.sensor.validate_camera(batch['station'])
    for i,tag in enumerate(tags):
        step = times[tag]
        item,repeat = log['hold'][tag],pred['hold'][tag]
        row = log['observations'].get(tag) or log[tag]
        record = repeat['reply'] if i==0 else repeat['reply']['current']
        view = live.source.sensor.visibility.inspect(record)
        ok = bool(view['good'])
        check(item['reply']==repeat['reply'] and item['ids']==repeat['ids']
              and item['timing']==live.clock.assess(ok,item['timing']['ms'])
              and item['ids'][0]==log['hold']['arrival']['ids'][0]
              and row['steps']==step and row['stamp']==r['monitor'][step-1]['time_s']
              and row['shutter']['serial']==3+i and row['shutter']['sensor']==log['pair']['sensor']
              and (ok or (tag==tags[-1] and step==len(nodes) and not r['passed'])),'invalid HOLD chain')
        physical = live.source.review.grade(record['measurement'],nodes[143],nodes[step-1])
        verified = bool(ok and view['action']=='in_band' and physical and physical['agrees'])
        results[tag] = dict(item['timing'],verified=verified,physical=physical,rows=view['rows'],
                            action=view['action'],ids=item['ids'])
        if tag not in pred['landmarks']:
            continue
        call = log['landmarks'][tag]
        result = pred['landmarks'][tag]['result']
        check(call['result']==result and result['digest']==row['digest']
              and call['timely_200_ms'] is (live.clock.elapsed(call['ms'])<=200.),'changed target')
        point = landmark.target(result)
        truth = (nodes[step-1,4,11]+nodes[step-1,5,12])*.5
        error = live.path.distance(R@point+t,truth) if point is not None else None
        targets[tag] = dict(ms=call['ms'],error_mm=error,precise=error is not None and error<.05,
                            digest=result['digest'],prefix=result['landmark']['prefix'] if result['landmark'] else None)
    return results,targets


def first_history(exp,folder,batch,log,r,pred,models,selection,runtime,physical):
    old.stage.receipts(log)
    exp.at(exp.sensor.validate_camera(log['station_audit']),batch['station'])
    obs = log['observations']
    check(list(log['guard_records'])==list(obs)==list(pred['work']),'unpaired closed guard')
    for tag,row in obs.items():
        event = log['guard_records'][tag]
        check(not event['visits'],'unexpected camera')
        if 'parts_ns' in row:
            old.guard(exp,event,row)
        else:
            check(not row['consumed'] and not r['passed'],'missing timing')
    original = old.stage.original
    motions = original.motions
    def prefix(moves,*args):
        check(len(moves)<=8 and all(m['closed']==(i!=3) for i,m in enumerate(moves)),'wrong tool sequence')
        return motions(moves[:3],*args)
    with patch.multiple(original,motions=prefix,mechanics=lambda *args:physical,Sequence=old.stage.control.Sequence):
        grade = original.audit(folder,batch,old.Locked(pred['work']),runtime)
    grade.update(binding=None,opening=None,arrival=None,stroke=None,bite=None,parked={},second=None,retraced=0)
    if 'pair' in log:
        initial = dict(log,station_audit=log.get('before_review',log['station_audit']))
        grade['binding'] = old.audit.pair_grade(exp,log['pair'],initial,batch,pred['pair'],models,selection)
    else:
        check(not pred['pair'] and len(r['moves'])<=1 and not r['passed'],'missing entry')
    check(log['spent']==bool(pred['open'])==('open' in log) and
          (len(r['moves'])>=4)==bool(pred['advanced'])==('advanced' in log),'missing opening')
    for tag,key in (('open','opening'),('advanced','arrival')):
        if tag not in log:
            break
        row = log[tag]
        with patch.object(exp.gate,'valid',live.functional):
            grade[key] = old.opening(exp,folder,batch,log,r,pred[tag],tag=='advanced')
        if row['consumed']:
            arm = log['opening' if tag=='open' else 'stroke']['after']['psm2']
            checked = live.clock.observation(row,tag,log['opening']['ticket'],log['pair']['sensor'],
                arm['q'],arm['joints'],r['monitor'][row['steps']-1]['time_s'],row['steps'],log[tag+'_guard'])
            check(checked==log['functional_clocks'][tag] and checked['functional'],'unverified stationary clock')
    if 'advanced' in log:
        grade['stroke'] = old.stroke(folder,log,r,runtime)
    if log['closures']:
        # Retain the original 249-step scope for the first stroke. Compare its edges to the final network.
        with patch.object(old.bite,'Permit',live.Permit):
            bite = old.closure(exp,folder,log,dict(r,monitor=r['monitor'][:249]),grade['stroke'])
        surface.static(r['plain'],r['post_plain'])
        check(r['post_plain']['skins']==surface.skin_counts(bite['lost']),'unverified cut surface')
        bite['front_mm'] = live.path.distance(physical[1][194,0,11:13].mean(0),
                                              grade['arrival']['decision']['front_m'])
        bite['passed'] = bool(bite['passed'] and bite['front_mm']<=.4 and grade['arrival']['passed'])
        grade['bite'] = bite
        grade['retraced'] = old.reverse(log,dict(r,moves=r['moves'][:7]),bite)
        grade['parked'] = old.work(exp,folder,log,r,pred)
        if 'second' in log:
            grade['second'] = old.pair_grade(exp,log['second'],log,batch,pred['pair']['second'],models,selection)
    for role,key in exp.grade.ROLES:
        if grade[key]:
            grade[key]['timing'] = exp.timing(log[role],role)
    return grade


def continuation(exp,batch,log,r,pred,edges):
    item = log['continuation']
    moves = r['moves']
    issued,confirmed = bool(item.get('issued')),bool(item.get('confirmed'))
    tags = [k for k in live.EXTENSION if k in log]
    check(issued==(len(moves)==8) and tags==list(live.EXTENSION[:len(tags)]) and
          (not confirmed or (issued and len(tags)==2 and len(r['monitor'])==265)),'changed continuation')
    if not issued:
        check(not tags and len(r['monitor'])<=249 and not r['passed'],'unbound approach')
        if r.get('error')=='inconsistent second target':
            model,limits,_ = old.reach.constants()
            frames = [pred['landmarks'][k] for k in ('post','park')]
            try:
                live.path.plan(frames,[log[k] for k in ('post','park')],batch['station'],model,limits)
            except ValueError as exc:
                check(str(exc)==r['error'],'different approach refusal')
            else:
                raise ValueError('unexpected rejection')
        return dict(issued=False,confirmed=False)
    live.corroborate(dict(log,hold={k:log['hold'][k] for k in live.source.STEPS}))
    model,limits,_ = old.reach.constants()
    def frames(keys):
        return [pred['landmarks'][k] for k in keys],[log[k] for k in keys]
    plan = live.path.plan(*frames(('post','park')),batch['station'],model,limits)
    before,after = item['before'],item['after']
    move = moves[7]
    check(item['plan']==plan and move['accepted'] and move['closed'] and move['q']==plan['goal_q']
          and item['start']==log['park']['stamp'] and item['end']==r['monitor'][263]['time_s']
          and item['steps']==264 and abs(item['end']-item['start']-.75)<1.e-7
          and before==log['reverse'][-1]['after'] and before['psm2']['q']==plan['start_q']
          and all(before[k]==after[k] for k in ('psm1','psm3')) and after['psm2']['joints']==[0.,0.]
          and np.allclose(after['psm2']['q'],plan['goal_q'],atol=1.e-6,rtol=0.),'changed closed move')
    for i,tag in enumerate(tags):
        row = log[tag]
        old.shutter.validate(row['shutter'],log['pair']['sensor'],row['stamp'],13+i,'work')
        live.session(row['lens'],13+i)
        check(row['steps']==264+i and row['stamp']==r['monitor'][263+i]['time_s']
              and row['q']==after['psm2']['q'] and row['jaws']==[0.,0.] and live.clock.elapsed(row['elapsed_ms'])
              and all(old.shutter.matches(row['shutter'][k],exp.lens.WORK) for k in ('before','during','after')),
              'unbound confirmation')
        if row['consumed']:
            sample = r['checkpoints']['visual_'+tag]
            check(sample['t']==row['stamp'] and sample['closures']==1 and sample['edges']==edges,
                  'post-bite damage')
        else:
            check(not confirmed and tag==tags[-1],'continued after refusal')
    if confirmed:
        evidence = live.path.confirm(plan,*frames(tags),batch['station'],model)
        check(item['evidence']==evidence,'changed confirmation')
    return dict(issued=True,confirmed=confirmed,plan=plan,evidence=item.get('evidence'),
                elapsed_ms=[log[k]['elapsed_ms'] for k in tags])


def grade_slot(exp,name,batch,first,second,models,selection,runtime):
    folder = exp.OUT/name
    log,r = read(folder/'run.json'),read(folder/'result.json')
    physical = mechanics(exp,folder,log,r,batch)
    data = first_history(exp,folder,batch,log,r,first,models,selection,runtime,physical)
    data['hold'],data['targets'] = holds(exp,batch,log,r,second,physical[1])
    data['continuation'] = continuation(exp,batch,log,r,second,data['bite'] and data['bite']['edges'])
    data['repeat_mm'] = {}
    for key,pair in (('parked',('post','park')),('near',live.EXTENSION)):
        if all(k in second['landmarks'] for k in pair):
            points = [landmark.target(second['landmarks'][k]['result']) for k in pair]
            if all(p is not None for p in points):
                data['repeat_mm'][key] = live.path.distance(*points)
    data['stationary'] = log['functional_clocks']
    data['functional'] = bool(data['continuation']['confirmed'] and data['closures']==1
        and data['confirmed'] and data['support']['steps']==265 and len(data['observations'])==8
        and all(v['replay'] and v['accepted'] and v['accurate'] for v in data['observations'].values())
        and all(data['observations'][k]['prediction']['passed'] for k in old.stage.original.ADJUSTED)
        and all(data['observations'][k]['fixture']['tool'] and data['observations'][k]['angles']['admissible']
                for k in old.stage.original.CLOSE)
        and data['binding']['accepted'] and data['binding']['matched'] and data['binding']['negatives']==6
        and all(data[k]['passed'] for k in ('opening','arrival','stroke','bite','second'))
        and data['retraced']==3 and len(data['parked'])==2 and all(v['passed'] for v in data['parked'].values())
        and list(data['hold'])==list(live.ORDER) and all(v['verified'] for v in data['hold'].values()))
    return data


def clocks(samples):
    times = [live.clock.elapsed(t) for t in samples]
    return dict(n=len(times),timely_200_ms=sum(t<=200. for t in times),
                min_ms=min(times,default=None),max_ms=max(times,default=None))


def summarize(rows):
    check(list(rows)==SLOTS,'incomplete coverage')
    items = list(rows.values())
    def count(key):
        return sum(bool(v.get(key) and v[key]['passed']) for v in items)
    for v in items:
        steps = v['support']['steps']
        check(v['closures'] in (0,1) and bool(v['closures'])==bool(v['bite'])
              and list(v['hold'])==list(live.ORDER[:len(v['hold'])])
              and (not v['continuation']['confirmed'] or (
                  steps==265 and len(v['hold'])==12 and len(v['targets'])==4 and v['closures']==1
                  and v['continuation']['issued'] and v['continuation']['plan']['min_clearance_mm']>=.4))
              and (not v['functional'] or (v['continuation']['confirmed']
                  and all(k['verified'] for k in v['hold'].values())))
              and all(v['support'][arm]['retained']>=3 and v['support'][arm]['deepest_mm']>=2.5
                      and v['support'][arm]['min_deep_nodes']>=2 for arm in old.grip.ARMS),
              'unsafe history')
    holds = [event for v in items for event in v['hold'].values()]
    targets = [event for v in items for event in v['targets'].values()]
    near = [v['targets'][tag] for v in items for tag in live.EXTENSION if tag in v['targets']]
    visits = clocks(v[tag]['elapsed_ms'] for v in items for tag in ('binding','second') if v[tag])
    opened = clocks(v[tag]['ms'] for v in items for tag in ('opening','arrival') if v[tag])
    closed = clocks(x['ms'] for v in items for x in [*v['observations'].values(),*v['parked'].values()])
    additional = clocks(t for v in items for t in v['continuation'].get('elapsed_ms',[]))
    functional = sum(v['functional'] for v in items)
    cuts = sum(v['closures'] for v in items)
    for v in items:
        check(all(x['timely_200_ms']==(x['ms']<=200.) and x['strict']==(x['functional'] and x['timely_200_ms'])
                  for x in [*v['stationary'].values(),*v['hold'].values()]),'changed comparison clock')
    check(all(x['precise']==(x['error_mm'] is not None and 0.<=x['error_mm']<.05) for x in targets),
          'changed precision verdict')
    return dict(slots=len(rows),closed_arrivals=sum(v['continuation']['issued'] for v in items),
        confirmed=sum(v['continuation']['confirmed'] for v in items),native_bites=cuts,verified_bites=count('bite'),
        verified_reviews=count('second'),verified_open=count('opening'),verified_advance=count('arrival'),
        hold_verified=sum(x['verified'] for x in holds),hold=clocks(x['ms'] for x in holds),
        targets=clocks(x['ms'] for x in targets),near=len(near),near_precise=sum(x['precise'] for x in near),
        near_error_mm=[x['error_mm'] for x in near],visits=visits,closed=closed,opened=opened,extra=additional,
        support_steps=sum(v['support']['steps'] for v in items),
        minimum_deepest_mm=min(v['support'][arm]['deepest_mm'] for v in items for arm in old.grip.ARMS),
        stops={name:v['error'] for name,v in rows.items() if v['outcome']!='completed'},
        functional=functional,passed=functional==4,second_bites=0,authority=False,qualification=False,new_families=0)


def score(exp,pin):
    batch,first,second = replay.verify(exp,pin)
    root = exp.OUT/'continuation'
    models,selection = old.bind.host.parameters()
    runtime = old.stage.native.LuaRuntime()
    with patch.dict(old.shutter.VIEWS,work=old.window.VIEW),patch.dict(old.host.packet.VIEWS,work=old.window.VIEW):
        rows = {n:grade_slot(exp,n,batch,first[n],second[n],models,selection,runtime) for n in SLOTS}
    report = summarize(rows)
    replay.verify(exp,pin)
    emit(root/'scores.json',rows)
    emit(root/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(root/'scores.json'),
                                  scorer=sha(Path(__file__))))
    print(report,flush=True)
    print('seal',sha(root/'summary.json'),flush=True)
