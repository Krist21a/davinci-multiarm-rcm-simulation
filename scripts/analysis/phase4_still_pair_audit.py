"""Replay two native shutters and the deployed wall reader, then audit both grasp histories."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_still_pair_v2 as run
from run_phase4_still_pair_v2 import (trial,parent,ROOT,SLOTS,OUT,ID,read,sha,emit,check)
import phase4_recovered_stage_audit as previous
from phase4_recovered_stage_audit import (stage,base,dual,flow,exp,ARMS,
                                          spans,lock,detector,comparison,confirmed_report)
from phase4_still_pair import eye,KEYS,TIMES,chain
import phase4_wall_live as wall
import phase4_second_channel as early
import phase4_post_hold as material
import phase4_exchange_error as attribution

REPORT = OUT/'review'
INSTALL = 'a4deade9c8dc243640c2660a958e12fdfc66ffbf8c469b52c06e65dc532d810f'


def plan(pin):
    batch = run.registration()
    receipt = run.INSTALL/'check.json'
    check(read(run.INSTALL/'registration.json')==batch==read(OUT/'registration.json')
          and sha(receipt)==INSTALL and read(receipt)['start']==sha(run.INSTALL/'registration.json')
          and read(receipt)['exited'] and parent.seal()==read(parent.OUT/'lock.json')
          and sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==run.seal(),'changed source')
    paths = [Path(__file__),flow.CALIBRATED,*(Path(q.__file__) for q in (run,trial,eye,previous,
             stage,base,dual,flow,exp,previous.stationary,previous.stationary.eye,eye.peak,
             detector,stage.lab.policy,wall,wall.eye,early,wall.live,chain,trial.repeat,run.bridge,material,
             attribution,attribution.decomposition,attribution.depth,attribution.source))]
    return dict(id=ID,physical=pin,installation=INSTALL,config=read(run.SPEC),
                radii=batch['binding']['dual_confirmation']['radii'],
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False,comparison='Require a full V2 rerun with pixel, controller, pose and optical identity '
                'to both V1 incomplete runs. Rebuild both chart paths, keep both refusals. '
                'Compute matched material rows for loaded and adjacent reference after sealing. '
                'Decompose each usable loaded left span into its two rays and two depths with the '
                'previous fixed four-factor method. No attribution is used to correct any observations.')


def core(event):
    return {k:v for k,v in event.items() if k not in ('timing','original','prior_timing')}


def read_chart(camera,images,keys):
    out = {}
    for tag in keys:
        camera.reset()
        frame = trial.s.live.eyes.capture(camera,images[tag])
        check(frame['result']['bound'],'unbound image')
        out[tag] = frame
    return out


def geometry(d,charts,station):
    cycle = dict(d['cycles']['2'],images=charts)
    data = dict(d,cycles={'2':cycle})
    model,limits,_ = trial.first.reach.constants()
    errors = {}
    for tag in KEYS:
        errors[tag] = None
        try:
            chain.path.observe(charts[tag],d[tag],station,model,'near')
        except ValueError as exc:
            errors[tag] = str(exc)
    with run.bridge.timeline(data):
        try:
            return dict(errors=errors,proof=wall.live.prepare(data,2,station,model,limits),reason=None)
        except ValueError as exc:
            return dict(errors=errors,proof=None,reason=str(exc))


def item_equal(a,b):
    return core(a['transfer'])==core(b['transfer']) and all(
        previous.without_ms(a[k])==previous.without_ms(b[k]) for k in
        ('summary','report','direct','peaks','arms'))


def assess_width(event,repeated):
    measurements = {}
    for name,q in [('original',event),('transfer',repeated)]:
        item = dict(selected=q['reply']['current']['measurement'])
        if 'adjacent' in q:
            item['relative'] = q['adjacent']['reply']['current']['measurement']
            item['loaded'] = q['adjacent']['anchored']['measurement']
        if 'supplement' in q:
            item.update(surface=q['supplement']['independent'],
                        tracked=q['supplement']['spans']['initial']['measurement'])
        measurements[name] = item
    return measurements


def observe(ask,n,radii,station):
    files = read(OUT/'lock.json')
    folder = OUT/n
    d = read(dual.evidence(folder,files,'run.json'))
    log = d.get('still',{})
    if not log.get('complete'):
        return None
    interrupted = read(dual.evidence(run.failed.OUT/n,read(run.failed.OUT/'lock.json'),'run.json'))
    orig = read(dual.evidence(parent.OUT/n,read(parent.OUT/'lock.json'),'run.json'))
    a = d['observations']['arrival']
    axes = a['call']['result']
    tags = chain.tags(2)[:4]
    cycle = d['cycles']['2']
    check(a['steps']==144 and a['digest']==axes['digest'] and list(log['views'])==list(KEYS)
          and list(cycle['images'])==list(cycle['hold'])==list(tags),'changed visual history')
    keys = ('arrival','second_park','split_wide_0','recovery_4','split_wide_5',*tags,*('dual_'+k for k in KEYS))
    frames = {k:dual.image(folder,files,k,(a if k=='arrival' else d[k])['digest']) for k in keys}
    origin,loaded = exp.adjacent.PRIMARY(ask,None,frames['arrival'])
    check(loaded['reply']==d['hold']['arrival']['reply'] and loaded['ids']==d['hold']['arrival']['ids']
          and 'flow_receipt' in loaded['reply'],'changed reference')
    origins = trial.origin_frames(d,frames)
    def select(k):
        return detector.source.select(frames[k][:2],detector.source.axes(detector.CHOICE))
    rows = {}
    for i,tag in enumerate(KEYS):
        aux = 'dual_'+tag
        stored = log['views'][tag]
        prev = select(chain.adjacent(2,2+i))
        _,_,event = trial.repeat.READ(ask,origin,prev,frames[tag],True)
        live = cycle['hold'][tag]
        prior_view = interrupted['still']['views'][tag]
        check(core(event)==core(live)==core(interrupted['cycles']['2']['hold'][tag])
              and item_equal(stored,prior_view) and eye.original(event)==eye.original(live),'different original HD')
        if i==0:
            old = orig['cycles']['2']['hold'][tag]
            check(not old['timing']['functional'] and core(old)==core(event),'different first refusal')
        item = trial.optical(ask,origin,select('third_confirm'),frames['arrival'],axes,loaded['reply'],
                             origins,[frames[tag],frames[aux]],radii,event)
        check(core(item['transfer'])==core(stored['transfer']) and
              all(previous.without_ms(item[k])==previous.without_ms(stored[k]) for k in
                  ('report','summary','peaks','direct')) and stored['ms']>0.
              and confirmed_report(item['report'],radii)==confirmed_report(stored['report'],radii),
              'different support replay')
        rows[tag] = dict(tick=TIMES[i],measurements=assess_width(event,item['transfer']),live_ms=stored['ms'],
                         summary=item['summary'],peaks=item['peaks'],
                         report=item['report'],ids=[d[tag]['digest'],d[aux]['digest']])
    pair = trial.double(rows)
    check(pair==log['pair']==interrupted['still']['pair'] and not log['authority'],'different pair')
    with early.channel(*trial.first.archive.constants()) as camera:
        original = read_chart(camera,frames,KEYS)
    with wall.eye.channel(*trial.first.archive.constants()) as camera:
        deployed = read_chart(camera,frames,tags)
    charts = dict(deployed,**original)
    check(all(charts[k]['result']==interrupted['cycles']['2']['images'][k]['result'] and
              deployed[k]['result']==cycle['images'][k]['result'] and
              deployed[k]['result']['digest']==d[k]['digest'] for k in tags),'different chart replay')
    recorded = geometry(d,charts,station)
    late = geometry(d,deployed,station)
    for entry,replay in ((interrupted['still'],recorded),(log,late)):
        check(replay['proof']==entry.get('preparation') and replay['reason']==entry.get('geometry_error')
              and all(replay['errors'][k]==entry['views'][k]['chart_error'] for k in KEYS),
          'different preparation')
    return dict(rows=rows,pair=pair,interrupted=recorded,deployed=late,
                same_chart={t:charts[t]['result']==deployed[t]['result'] for t in tags},
                direction_wall=[t for t in tags if 'direction_wall' in deployed[t]['result']])


def predict(pin):
    params = plan(pin)
    REPORT.mkdir(exist_ok=False)
    emit(REPORT/'start.json',params)
    hd = exp.hd
    results = {}
    station = read(OUT/'registration.json')['station']
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED and wall.live.BASE is wall.prepare
              and trial.s.live.eyes.channel is early.channel,'changed reader')
        for n in SLOTS:
            results[n] = observe(ask,n,params['radii'],station)
            print('replayed',n,results[n] is not None,flush=True)
    check(params==plan(pin),'changed inputs')
    emit(REPORT/'predictions.json',results)
    emit(REPORT/'lock.json',lock(REPORT))
    print('seal',sha(REPORT/'lock.json'),flush=True)


def prefix(name,d,r,a,images):
    old,b,arrays,old_images = base.read_case(parent.OUT,name)
    trial.active.confirmed(d)
    restart = run.bridge.confirmation(d)
    rec = d['recovery']
    tags = chain.tags(2)
    c,y = d['cycles']['2'],old['cycles']['2']
    check(b['error']=='support refused at third_stage' and not old[KEYS[0]]['consumed']
          and len(b['tracking'])==len(b['monitor'])==515 and rec['steps']==484 and rec['requests']==3
          and rec['travel_m']==.0015 and rec['epoch']==63 and len(rec['events'])==32
          and len(rec['increments'])==126 and len(c['actions'])==2 and list(c['hold'])==list(tags[:4])
          and list(y['hold'])==list(tags[:3]) and set(images)-set(old_images)==
          {'third_settled.npz','dual_third_settled.npz'},'wrong prefix')
    flags = dict(seed=d['seed']==old['seed'],images=all(images.get(k)==v for k,v in old_images.items()),
        controller=r['physics_sha256']==r['controller_sha256']==b['physics_sha256']==b['controller_sha256'],
        arrays=all(np.array_equal(v,a[k][:515]) for k,v in arrays.items()),
        support=r['monitor'][:515]==b['monitor'],tracking=r['tracking'][:515]==b['tracking'],
        commands=bool(r['moves']) and r['moves']==b['moves'],
        recovery=all(rec[k]==old['recovery'][k] for k in ('events','increments','observed','requests','travel_m')),
        actions=c['actions']==y['actions'],restart=restart==d['resume']['arms']==old['resume']['arms'],
        pairs=d['pair']['accepted'] and d['pair']['token']==old['pair']['token']==[0,4] and
              all(d[k]['accepted'] and old[k]['verdict']==d[k]['verdict'] for k in ('second','third')),
        observations=list(old['hold'])==list(d['hold']) and
              all(core(v[k])==core(w[k]) for v,w in ((d['hold'],old['hold']),(c['hold'],y['hold'])) for k in w))
    return dict(flags=flags,matched=all(flags.values()),seed=d['seed'],images=len(old_images),steps=515,
                confirmations=[d[k]['steps'] for k in rec['observed'][-2:]])


def repeat_check(name,d,r,a,images):
    old,b,arrays,shots = base.read_case(run.failed.OUT,name)
    flags = dict(arrays=all(np.array_equal(a[k],v) for k,v in arrays.items()),images=shots==images,
        support=r['monitor']==b['monitor'],tracking=r['tracking']==b['tracking'],commands=r['moves']==b['moves'],
        recovery=d['recovery']['increments']==old['recovery']['increments'],
        stage=d['cycles']['2']['actions']==old['cycles']['2']['actions'],
        source=d['seed']==old['seed'] and r['physics_sha256']==b['physics_sha256'])
    return dict(flags=flags,matched=all(flags.values()),images=len(shots),steps=len(b['monitor']))


def correspondences(row,nodes):
    t = row['tick']-1
    result = {}
    for key,items in row['measurements'].items():
        start = (t-1 if key=='original' and row['tick']==516 else 499)
        result[key] = {}
        for tag,m in items.items():
            j = start if tag=='relative' else 143
            ref = material.grade(m,nodes[j],nodes[t])
            if ref is None:
                result[key][tag] = None
                continue
            x,y = m['pair']
            def widths(frame):
                return 1000.*np.linalg.norm(frame[m['rows'],x]-frame[m['rows'],y],axis=1)
            a,b = widths(nodes[j]),widths(nodes[t])
            result[key][tag] = dict(ref,origin=j+1,reference_mm=a.tolist(),current_mm=b.tolist(),
                reference_error_mm=(np.asarray(m['ref_mm'])-a).tolist(),
                current_error_mm=(np.asarray(m['cur_mm'])-b).tolist())
    return result


def explain(row,d,tag,nodes,station):
    # This is strictly post-seal. Use the same loaded widths and exact rows as each optical branch.
    rotation,centre = attribution.depth.prior.previous.work.sensor.validate_camera(station)
    frames = nodes[[143,row['tick']-1]]
    actual = (frames[:,4:8][:,:,[1,14]]-centre)@rotation
    views = {'original':d['cycles']['2']['hold'][tag],'transfer':d['still']['views'][tag]['transfer']}
    check(assess_width(*views.values())==row['measurements'],'different optical identification')
    result = {}
    for key,event in views.items():
        origin = event['reply']
        check(origin['facts']==d['hold']['arrival']['reply']['facts'],'changed reference')
        points = dict(selected=origin['current'])
        if 'supplement' in event:
            extra = event['supplement']
            points.update(surface=extra['direct'],tracked=extra['spans']['initial'])
        group = result[key] = {}
        for label,point in points.items():
            m = row['measurements'][key][label]
            if m['usable'] and m['pair']==[1,14]:
                group[label] = attribution.analyze(attribution.landmarks(origin),
                    attribution.landmarks(point),m,actual)
    return result


def history(d,r,a):
    # Verify even intermediate steps. A return to the same endpoint is not a stationary interval.
    nodes,tcp,u,v = (a[k] for k in ('nodes','tcp','u','v'))
    rec = d['recovery']
    rest = d['resume']['arms']
    actions = d['cycles']['2']['actions']
    views = d['still']['views']
    poses = [d[k]['arms'] for k in rec['observed'][-2:]]
    poses.extend(item[k] for item in actions for k in ('before','after'))
    poses.extend(views[k]['arms'] for k in KEYS)
    check(rec['epoch']==d['still']['epoch']==63 and max(x['end'] for x in rec['increments'])==482 and
          all(p[k]==rest[k] for p in poses for k in ARMS) and actions[0]['before']==rest and
          actions[0]['after']==actions[1]['before'] and poses[-1]==poses[-2]==actions[1]['after']
          and [x['position'] for x in actions]==[15,16] and [x['steps'] for x in actions]==[499,515]
          and np.all(tcp[482:]==tcp[482]),'intermediate motion')
    recorded = r['checkpoints']['closed']['contacts']
    ids = {k:[c['node'] for c in recorded[k]] for k in ARMS}
    origins = {k:np.array([c['local_xyz'] for c in recorded[k]]) for k in ARMS}
    kept = {k:set(r['monitor'][481]['health'][k]['retained']) for k in ARMS}
    samples = []
    for t in range(482,516):
        m = r['monitor'][t]
        check(m['step_before']==t and m['closures']==r['tracking'][t]['closures']==2,'wrong step')
        deep = stage.lab.policy.supports(nodes[t],m['contacts'],u,v,.000575)
        for i,k in enumerate(ARMS):
            pose = tcp[t,i]
            mapped = (nodes[t].reshape(-1,3)-pose[:,3])@pose[:,:3]
            contacts = m['contacts'][k]
            kept[k].intersection_update(c['node'] for c in contacts)
            delta = mapped[ids[k]]-origins[k]
            slip = float(1000.*np.median(np.linalg.norm(delta[:,[0,2]],axis=1)))
            h = m['health'][k]
            check(all(np.linalg.norm(mapped[c['node']]-c['local_xyz'])<1.e-7 for c in contacts)
                  and h['state']=='stable' and sorted(kept[k])==sorted(h['retained']) and len(kept[k])>=3
                  and len(deep[k])>=2 and h['deepest_mm']>=2.5 and abs(slip-h['drift_mm'])<1.e-6
                  and slip<.15,'unverified hold')
            samples.append(dict(tick=t+1,arm=k,kept=len(kept[k]),deep=len(deep[k]),
                                slip_mm=slip,deepest_mm=h['deepest_mm']))
    return dict(samples=samples,pose_path=sha256(tcp[482:].tobytes()).hexdigest(),
                support_history=sha256(nodes.tobytes()+tcp.tobytes()).hexdigest())


def grade(name,pred):
    files = read(OUT/'lock.json')
    folder = OUT/name
    if pred is None:
        result = read(base.source(folder,files,'result.json'))
        check(result['outcome']!='completed','missing observations')
        return dict(complete=False,reason=result.get('error',result['outcome']),steps=len(result.get('monitor',[])))
    d,r,a,images = base.read_case(OUT,name)
    c = d['cycles']['2']
    check(d['state']=='CLOSED_REVIEW_COMPLETE' and d['closures']==2 and d['closed'] and
          not (d['released'] or d['returned'] or d['ready'] or d['still']['authority'])
          and 'withdrawal' not in d and 'third_open' not in d and list(d['cycles'])==['2']
          and 'reserve' not in c and 'proof' not in c and d['third']['verdict']['prefix']==5
          and r['outcome']=='completed' and r['dedicated']['exited'] and r['dedicated']['ports_free']
          and len(r['rcm'])==4 and all(q['failures']==q['collision_blocks']==0 and q['max_drift_m']<=.0005
              for q in r['rcm']) and len(r['monitor'])==len(r['tracking'])==len(a['tcp'])==len(a['nodes'])==516
          and r['effective_grip']['layer_m']==.000575,'unexpected state or movement')
    matched = prefix(name,d,r,a,images)
    # Use the unchanged two-bite audit with this trial's own end checkpoint.
    cps = r['checkpoints']
    end = dict(r,checkpoints=dict(cps,stage_fixture_closed=cps['visual_third_settled']))
    edges = stage.edge_audit(*(read(base.source(folder,files,k+'.json')) for k in ('uncut','final')),end)
    physical = history(d,r,a)
    repeat = repeat_check(name,d,r,a,images)
    rows = {}
    station = read(OUT/'registration.json')['station']
    for i,tag in enumerate(KEYS):
        tick = TIMES[i]
        aux = 'dual_'+tag
        hd = d[tag]
        shot = hd['shutter']
        dual.shutter(d,r,files,name,tag,aux,22+i)
        check(hd['steps']==tick and hd['consumed'] and hd['passive'] and hd['jaws']==[0.,0.]
              and hd['q']==d[KEYS[0]]['q'] and hd['stamp']==shot['stamp'] and shot['serial']==23+i
              and shot['sensor']==d['third']['sensor'] and shot['before']==shot['during']==shot['after']
              and shot['during']==d['third_confirm']['shutter']['during']
              and hd['sha256']==files[name+'/'+tag+'.npz'] and pred['rows'][tag]['ids']==
              [hd['digest'],d[aux]['digest']],'wrong image provenance')
        loaded = spans(a['nodes'][143],a['nodes'][tick-1])
        refs = {k:comparison(a,tick,origin,loaded) for k,origin in previous.ORIGINS.items()}
        rows[tag] = dict(pred['rows'][tag],loaded=loaded,**refs,
                         widths=correspondences(pred['rows'][tag],a['nodes']),
                         contributions=explain(pred['rows'][tag],d,tag,a['nodes'],station))
    return dict(pred,complete=True,steps=516,rows=rows,prefix=matched,edges=edges,repeat=repeat,**physical)


def validate(row,radii):
    decision = row['summary']
    original,alternate = decision['current'],decision['transfer']
    verified = eye.evidence(row['report'],row['peaks'],alternate,radii)
    confirmed_report(row['report'],radii)
    def capable(v):
        if not v['accepted']:
            return eye.eligible(v)
        return (v['branches']['selected']['action']=='in_band' and
                all(x['action'] in ('missing','in_band') for x in v['branches'].values()) and
                v.get('previous',{}).get('action') in (None,'missing','in_band'))
    check(not decision['authority'] and not original['authority'] and not alternate['authority'] and
          row['live_ms']>0. and row['ids']==[verified['hd'],verified['wide']]
          and original['ids']==alternate['ids'] and verified==decision['reading']
          and decision['within_band']==verified['joint'] and decision['stationary']==row['peaks']['bracket']
          and decision['eligible']==(capable(original) and capable(alternate) and verified['joint']
                                    and row['peaks']['bracket']),'changed screening')
    for k in previous.ORIGINS:
        c = row[k]
        check(len(c['arms'])==2 and np.isfinite(c['arms']).all(),'invalid displacement')
        for m in (*row['loaded'].values(),*c['relative'].values()):
            check(np.isfinite([m['mm'],m['mad']]).all() and m['mad']>=0. and
                  m['action']==('dispersion' if m['mad']>.15 else 'would_pull' if m['mm']>.12
                  else 'overstretch_veto' if m['mm']<-.12 else 'in_band'),'different displacement')
        req = dict(full_change=c['relative']['full']['action']=='in_band',
                   arms=all(abs(a)<=.12 for a in c['arms']),
                   **{p:v['action']=='in_band' for p,v in row['loaded'].items()})
        check(c['required']==req and c['reference']==all(req.values()),'wrong reference')
    check(row['restart']['arms']==[0.,0.],'support endpoint changed')
    for method,terms in row['measurements'].items():
        group = row['contributions'][method]
        check(set(group)=={k for k,m in terms.items() if k in ('selected','tracked','surface')
                           and m['usable'] and m['pair']==[1,14]},'unexplained loaded span')
        for f,m in terms.items():
            q = row['widths'][method][f]
            if f in group:
                z = group[f]
                check(z['error']==attribution.difference(z['estimated'],z['actual'])['error']
                      and z['dominant']==max(attribution.LABELS,key=lambda k:abs(z['error'][k]))
                      and m['rows']==z['rows'] and abs(z['actual']['mm']-q['width_deficit_mm'])<1.e-8
                      and abs(z['estimated']['mm']-m['e_out_mm'])<1.e-8,'altered decomposition')
            if q is None:
                check(m['action']=='missing' and m['pair'] is None,'unscored measurement')
                continue
            ref,cur = (np.asarray(q[k]) for k in ('reference_mm','current_mm'))
            deficit = float(np.median(ref-cur))
            mad = float(np.median(abs(ref-cur-deficit)))
            check(q['width_deficit_mm']==deficit and q['mad_mm']==mad
                  and material.action(deficit,mad)==q['action'] and q['agrees']==(q['action']==m['action'])
                  and q['error_mm']==m['e_out_mm']-deficit and len(ref)==len(cur)==len(m['rows'])
                  and (np.asarray(m['ref_mm'])-ref).tolist()==q['reference_error_mm']
                  and (np.asarray(m['cur_mm'])-cur).tolist()==q['current_error_mm'],'changed row comparison')


def ready(x,key):
    proof = x[key]
    check((proof['reason'] is None)==(proof['proof'] is not None)
          and list(proof['errors'])==list(KEYS),'bad proof')
    if proof['reason'] is not None:
        return False
    marks = proof['proof']
    ids = [x['rows'][k]['ids'][0] for k in KEYS]
    check(marks['ids'][2:4]==[q['digest'] for q in marks['facts']]==ids and
          len(set(marks['ids']))==7 and .2<=marks['travel_mm']<=2. and
          all(v is None for v in proof['errors'].values()),'wrong preparation')
    return True


def summarize(cases,radii):
    check(list(cases)==list(SLOTS),'missing run')
    done = [x for x in cases.values() if x['complete']]
    samples = []
    for x in done:
        p = x['prefix']
        second = x['repeat']
        check(second['matched']==all(second['flags'].values()) and second['steps']==516 and
              second['images']==46,'incomplete second attempt')
        check(p['matched']==all(p['flags'].values()) and p['steps']==515 and p['images']==44
              and p['confirmations']==[483,484] and x['steps']==516 and len(x['edges'])==10
              and [r['tick'] for r in x['rows'].values()]==list(TIMES)
              and [(m['tick'],m['arm']) for m in x['samples']]==[(t,k) for t in range(483,517) for k in ARMS]
              and x['pair']==trial.double(x['rows']),'changed cohort')
        for row in x['rows'].values():
            validate(row,radii)
        samples.extend(x['samples'])
    check(all(s['kept']>=3 and s['deep']>=2 and s['deepest_mm']>=2.5 and
              0.<=s['slip_mm']<.15 for s in samples),'loss of support')
    paired = [x for x in done if x['prefix']['matched'] and x['repeat']['matched']]
    rows = [r for x in paired for r in x['rows'].values()]
    def ok(x):
        return all(v['reference'] for r in x['rows'].values() for v in (r['park'],r['restart']))
    hit = [x for x in paired if x['pair'] and ok(x)]
    actual = sum(ready(x,'interrupted') for x in paired)
    deployed = sum(ready(x,'deployed') for x in paired)
    return dict(attempts=len(cases),complete=len(done),matched=len(paired),
                steps=sum(q['steps'] for q in cases.values()),verified_bites=2*len(done),
                distinct_histories=len({x['support_history'] for x in paired}),
                positions=len(rows),original_accepted=sum(r['summary']['current']['accepted'] for r in rows),
                within_band=sum(r['summary']['within_band'] for r in rows),
                stationary=sum(r['summary']['stationary'] for r in rows),
                eligible=sum(r['summary']['eligible'] for r in rows),pairs=sum(x['pair'] for x in paired),
                supported_pairs=sum(ok(x) for x in paired),false_pairs=sum(x['pair'] and not ok(x) for x in paired),
                interrupted_preparation=actual,deployed_preparation=deployed,
                screen_passed=len(hit)==2 and deployed==2,
                within_200_ms=sum(r['live_ms']<=200. for r in rows),
                minimum_deep=min((m['deep'] for m in samples),default=None),
                worst_slip_mm=max((m['slip_mm'] for m in samples),default=None),
                authority=False,qualification=False,independent_trials=0,autonomous_completions=0)


def score(pin):
    params = read(REPORT/'start.json')
    check(pin==sha(REPORT/'lock.json') and read(REPORT/'lock.json')==lock(REPORT)
          and params==plan(params['physical']) and not (REPORT/'scores.json').exists(),'unverified replay')
    pred = read(REPORT/'predictions.json')
    check(list(pred)==list(SLOTS),'missing case')
    cases = {n:grade(n,pred[n]) for n in SLOTS}
    result = summarize(cases,params['radii'])
    check(params==plan(params['physical']) and read(REPORT/'lock.json')==lock(REPORT),'changed inputs')
    emit(REPORT/'scores.json',cases)
    emit(REPORT/'summary.json',dict(result,lock=pin,scores=sha(REPORT/'scores.json'),physical=params['physical']))
    print('seal',sha(REPORT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    predict(args.predict) if args.predict else score(args.score)
