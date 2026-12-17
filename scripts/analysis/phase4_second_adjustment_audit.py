"""Retain the complete appending history and grade the second closed adjustment independently."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_adjustment_replay as replay
from phase4_adjustment_replay import predict,live
import phase4_second_approach_audit as base
from phase4_second_approach_audit import read,sha,emit,check,SLOTS,old,clocks
import phase4_second_restage as previous


def mechanics(exp,folder,log,r,batch):
    shots = log['closures']
    track,monitor = r['tracking'],r['monitor']
    completed = bool(log['adjustment'].get('confirmed'))
    check(log['slot']==folder.name and r['batch_sha256']==sha(folder.parent/'registration.json')
          and log['registration_sha256']==r['batch_sha256'] and sha(folder/'run.json')==r['run_sha256']
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and log['restored'] is True
          and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and r['outcome']==('completed' if completed else 'rejected') and r['passed'] is completed
          and log['mode']==(exp.MODE if completed else 'closed_first_review_only')
          and (not completed or (r['phase']=='complete' and log['state']=='ADJUSTMENT_HELD_FOR_SCORING'))
          and log['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and not (log['authorized'] or log['returned'] or log['confirmed']) and shots in (0,1)
          and log['spent'] is bool(log.get('opening',{}).get('issued'))
          and bool(shots) is bool(log.get('bite',{}).get('issued'))
          and log['closed'] is bool(shots or not log['spent'])
          and r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored']
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and len(r['moves'])<=9 and not r['tissue']['torn'],'invalid session or marker state')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<len(track)==len(monitor)==len(nodes)==len(tcp)<=281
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
        check(sample['time_s']==row['time_s']>track[i-1]['time_s'] and row['phase']==(
            'closed_second_approach' if i<265 else 'closed_second_adjustment')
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


def first_history(exp,folder,batch,log,r,pred,models,selection,runtime,physical):
    # Audit the first eight motion records with their original reader. The sole optional
    # ninth record is independently linked to both optical decisions and checked below.
    original = old.stage.original
    audit = original.audit

    def scope(*args):
        prior = original.motions
        def motions(records,*params):
            check(records==r['moves'] and len(records)==min(8,len(records))+int(log['adjustment']['issued']),
                  'unexpected adjustment command')
            return prior(records[:8],*params)
        with patch.object(original,'motions',motions):
            return audit(*args)

    with patch.object(original,'audit',scope):
        return base.first_history(exp,folder,batch,log,r,pred,models,selection,runtime,physical)


def preflight(exp,folder,batch,log,r,second,physical,runtime):
    item = log['adjustment']
    steps = len(r['monitor'])
    seen = [k for k in live.TAGS if k in log]
    check(seen==list(live.TAGS[:len(seen)]) and item['issued'] is (len(r['moves'])==9)
          and (not item['confirmed'] or (item['issued'] and steps==281 and len(seen)==2)),
          'unbound adjustment')
    result = dict(issued=item['issued'],confirmed=item['confirmed'],eligible=False,projected=[],times=[])
    if not log['continuation'].get('confirmed'):
        check('proposal' not in item and not item['issued'] and not seen and steps<=265,
              'continued after approach veto')
        return result
    near = dict(log,landmarks=second['landmarks'],hold={k:log['hold'][k] for k in live.live.ORDER})
    station = batch['station']
    models = old.reach.constants()
    try:
        candidate = live.propose(near,station,*models,batch['binding']['settings'])
    except ValueError as exc:
        check('proposal' not in item and not item['issued'] and not seen and steps==265
              and str(exc)==r['error'],'changed geometry refusal')
        return result
    check(item['proposal']==candidate and item['issued'] is candidate['accepted'],'changed eligibility')
    result['eligible'] = candidate['accepted']
    model = models[0]
    baseline = previous.native.base.DamageBaseline(read(folder/'uncut.json'))
    edges = read(folder/'final.json')
    for i,plan in enumerate(candidate['projections']):
        result['projected'].append(previous.assess(runtime,model,physical[2],physical[1][263+i],
                                                   edges,baseline,plan))
    if not item['issued']:
        check(not seen and steps==265 and r['error']=='closed adjustment refused','command after refusal')
        return result
    q = live.gate.command(candidate)
    before,after = item['before'],item['after']
    move = r['moves'][-1]
    check(move['accepted'] and move['closed'] and move['q']==q.tolist()
          and item['steps']==280 and item['start']==log['next_confirm']['stamp']==r['monitor'][264]['time_s']
          and item['end']==r['monitor'][279]['time_s'] and abs(item['end']-item['start']-.75)<1.e-7
          and before==log['continuation']['after'] and before['psm2']['q']==log['next_confirm']['q']
          and all(before[k]==after[k] for k in ('psm1','psm3')) and after['psm2']['joints']==[0.,0.]
          and np.allclose(after['psm2']['q'],q,rtol=0.,atol=1.e-6),'wrong ninth command')
    result['closed_mm'] = live.path.distance(model.pose(q)[:,3],model.pose(np.asarray(before['psm2']['q']))[:,3])
    check(result['closed_mm']==candidate['projections'][1]['closed_mm']<=.4,'unexpected displacement')
    result['poses'] = []
    for i,key in enumerate(seen):
        row = log[key]
        old.shutter.validate(row['shutter'],log['pair']['sensor'],row['stamp'],15+i,'work')
        live.session(row['lens'],15+i)
        check(row['steps']==280+i and row['stamp']==r['monitor'][279+i]['time_s']
              and row['q']==after['psm2']['q'] and row['jaws']==[0.,0.] and
              all(old.shutter.matches(row['shutter'][k],exp.lens.WORK) for k in ('before','during','after')),
              'unbound adjusted image')
        result['times'].append(live.live.clock.elapsed(row['elapsed_ms']))
        if row['consumed']:
            meta = r['checkpoints']['visual_'+key]
            check(meta['t']==row['stamp'] and meta['closures']==1
                  and meta['edges']==r['checkpoints']['visual_bite']['edges'],'damage during adjustment')
            centre = physical[1][279+i,3,11:13].mean(0)
            pose = model.pose(np.asarray(row['q']))
            u,v = physical[2][:2]
            result['poses'].append(bool(live.path.stage.geometry(model,pose,centre,u,v)['ok'] and
                live.path.stage.alignment(model,pose,centre,u,v)['admissible'] and
                old.stage.original.old.fixture.directions(model,pose,u,v)['tool']))
        else:
            check(key==seen[-1] and not item['confirmed'],'continued after failed read')
    if len(seen)==2 and all(log[k]['consumed'] for k in seen):
        try:
            confirmed = live.confirm(dict(log,landmarks=second['landmarks']),station,model)
        except ValueError as exc:
            check(not item['confirmed'] and str(exc)==r['error'],'confirmation changed')
        else:
            check(item['confirmed'] and item['evidence']==confirmed,'inconsistent adjusted result')
            result['evidence'] = confirmed
    return result


def grade_slot(exp,name,batch,first,second,models,selection,runtime):
    folder = exp.OUT/name
    log,r = read(folder/'run.json'),read(folder/'result.json')
    physical = mechanics(exp,folder,log,r,batch)
    data = first_history(exp,folder,batch,log,r,first,models,selection,runtime,physical)
    with patch.object(base.live,'ORDER',live.ORDER),patch.dict(base.live.source.STEPS,staged=280,staged_confirm=281):
        data['hold'],data['targets'] = base.holds(exp,batch,log,r,second,physical[1])
    earlier = dict(r,moves=r['moves'][:8],monitor=r['monitor'][:265])
    data['continuation'] = base.continuation(exp,batch,log,earlier,second,data['bite'] and data['bite']['edges'])
    data['stationary'] = log['functional_clocks']
    data['adjustment'] = preflight(exp,folder,batch,log,r,second,physical,runtime)
    data['verified'] = verified(data)
    return data


def verified(data):
    record = data['adjustment']
    return bool(record['confirmed'] and record['issued'] and record['eligible'] and data['closures']==1
        and data['aligned'] and len(data['observations'])==8 and data['support']['steps']==281
        and data['continuation']['confirmed'] and data['retraced']==3 and len(data['parked'])==2
        and all(v['replay'] and v['accepted'] and v['accurate'] for v in data['observations'].values())
        and all(data['observations'][k]['prediction']['passed'] for k in old.stage.original.ADJUSTED)
        and all(data['observations'][k]['fixture']['tool'] and data['observations'][k]['angles']['admissible']
                for k in old.stage.original.CLOSE)
        and data['binding']['accepted'] and data['binding']['matched'] and data['binding']['negatives']==6
        and all(data[k]['passed'] for k in ('opening','arrival','stroke','bite','second'))
        and all(v['passed'] for v in data['parked'].values())
        and list(data['hold'])==list(live.ORDER) and all(v['verified'] for v in data['hold'].values())
        and len(record['projected'])==2 and all(v['passed'] for v in record['projected'])
        and record['poses']==[True,True] and all(data['targets'][k]['precise'] for k in live.TAGS))


def summarize(rows):
    check(list(rows)==SLOTS,'incomplete batch')
    values = list(rows.values())
    for v in values:
        check(v['verified'] is verified(v) and v['closures'] in (0,1) and bool(v['closures'])==bool(v['bite'])
              and list(v['hold'])==list(live.ORDER[:len(v['hold'])])
              and (not v['adjustment']['issued'] or (v['continuation']['confirmed']
                   and v['adjustment']['eligible'] and len(v['adjustment']['projected'])==2
                   and v['adjustment']['closed_mm']<=.40))
              and all(e['precise']==(e['error_mm'] is not None and 0.<=e['error_mm']<.05)
                      for e in v['targets'].values())
              and all(v['support'][a]['retained']>=3 and v['support'][a]['deepest_mm']>=2.5
                      and v['support'][a]['min_deep_nodes']>=2 for a in old.grip.ARMS),'unverified history')
        check(all(t['timely_200_ms']==(t['ms']<=200.) and t['strict']==(t['functional'] and t['timely_200_ms'])
                  for t in [*v['stationary'].values(),*v['hold'].values()]),'unverified clock')
    def count(key):
        return sum(bool(v.get(key) and v[key]['passed']) for v in values)
    holds = [event for v in values for event in v['hold'].values()]
    readings = [v['targets'][key] for v in values for key in live.TAGS if key in v['targets']]
    passed = sum(v['verified'] for v in values)
    return dict(slots=len(rows),native_bites=sum(v['closures'] for v in values),verified_bites=count('bite'),
        reviews=count('second'),approached=sum(bool(v['continuation']['confirmed']) for v in values),
        adjusted=sum(v['adjustment']['issued'] for v in values),
        confirmed=sum(v['adjustment']['confirmed'] for v in values),verified=passed,passed=passed==4,
        adjusted_readings=len(readings),precise=sum(v['precise'] for v in readings),
        errors_mm=[v['error_mm'] for v in readings],steps=sum(v['support']['steps'] for v in values),
        minimum_deepest_mm=min(v['support'][arm]['deepest_mm'] for v in values for arm in old.grip.ARMS),
        verified_hold=sum(v['verified'] for v in holds),hold=clocks(v['ms'] for v in holds),
        visits=clocks(v[k]['elapsed_ms'] for v in values for k in ('binding','second') if v[k]),
        opened=clocks(v[k]['ms'] for v in values for k in ('opening','arrival') if v[k]),
        near=clocks(t for v in values for t in v['continuation'].get('elapsed_ms',[])),
        staged=clocks(t for v in values for t in v['adjustment']['times']),
        stops={name:v['error'] for name,v in rows.items() if v['outcome']!='completed'},
        actual_second_bites=0,authority=False,qualification=False,new_families=0)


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
