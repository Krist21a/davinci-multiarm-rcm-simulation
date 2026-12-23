"""Physical audit of a single, interlocked third stroke and all preceding measured states."""
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from phase4_field_stage_audit import (SLOTS,ARMS,old,chain,parked,audit,base,check,sha,read,replay)
from phase4_field_bite import STEPS
from phase4_field_temporal import verified_file

AT = (*chain.AT[:2],STEPS[1])


def predict(exp,pin):
    # The legacy post gauge only accepts WORK. The new post/park names hold native
    # images, with separate WORK witnesses. Both are replayed by the stroke reader.
    tags = chain.chain.tags
    with patch.object(chain.chain,'tags',lambda n:tags(n)[:6]):
        parked.predict(exp,pin)


def second_review(d):
    """The two-stroke verifier ends at the measured station return on step 353."""
    pair = d['third']
    check(pair['verdict']['closures']==pair['work']['closures']==2 and pair['stamp']==d['second_park']['stamp']
          and pair['verdict']['token']==[2,21] and pair['accepted'] and not d['cycles'],'wrong last review')
    return dict(d,closures=pair['verdict']['closures'],station_audit=pair['returned'])


def trace(folder,d,r,batch):
    """Count every physics step. A monitor rejection may leave one last untracked sample."""
    n = len(r['tracking'])
    check(r['batch_sha256']==sha(folder.parent/'registration.json')==d['registration_sha256']
          and d['slot']==folder.name and r['run_sha256']==sha(folder/'run.json')
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and d['restored'] is True
          and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and d['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored']
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and not d['released'] and not d['returned'] and not d['authorized'] and not d['cycles']
          and d['closures'] in range(4) and r['passed']==(r['outcome']=='completed')
          and (not r['passed'] or d['state']=='THIRD_CAMERA_REVIEWED' and d['field']['complete']
               and d['closed'] and not d['ready'] and r['phase']=='complete'),'wrong episode identity')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        axes = old.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(128<n<=len(nodes)==len(r['monitor'])==len(tcp)<=461 and len(nodes)-n<=int(not r['passed'])
          and old.pairs.joint.digest(nodes,tcp,*axes[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name],'unmatched sensor history')
    end = min(249,n)
    stats = old.support(dict(r,tracking=r['tracking'][:end],monitor=r['monitor'][:end]),nodes[:end],axes)
    policy = old.grip.fixture.parent.joint.pilot.parent.policy
    valid = (n==len(nodes) and not r['tissue']['torn'] and len(r['rcm'])==4 and
             all(not a['failures'] and not a['collision_blocks'] and a['max_drift_m']<=.0005 for a in r['rcm']))
    for i in range(249,n):
        row,sample = r['tracking'][i],r['monitor'][i]
        check(row['time_s']==sample['time_s']>r['tracking'][i-1]['time_s']
              and row['closures']==sample['closures']==sum(i>=t for t in AT),
              'changed time or unplanned cut')
        found = policy.supports(nodes[i],sample['contacts'],*axes[:2],r['effective_grip']['layer_m'])
        for arm in ARMS:
            check(sorted(x['node'] for x in sample['contacts'][arm])==sorted(row[arm]['ids']),
                  'changed contact evidence')
            stats[arm]['min_deep_nodes'] = min(stats[arm]['min_deep_nodes'],len(found[arm]))
    for arm in ARMS:
        retained = set.intersection(*(set(x[arm]['ids']) for x in r['tracking']))
        depth = min(x[arm]['deepest_mm'] for x in r['tracking'])
        valid &= (len(retained)>=3 and depth>=2.5 and stats[arm]['min_deep_nodes']>=2
                  and all(m['health'][arm]['state']=='stable' for m in r['monitor']))
        stats[arm].update(retained=len(retained),deepest_mm=depth)
    stats.update(steps=len(nodes),tracked=n,safe=bool(valid),torn=r['tissue']['torn'],
                 max_drift_mm=1000.*max(a['max_drift_m'] for a in r['rcm']))
    if not valid:
        stats['last_health'] = r['monitor'][-1]['health']
        stats['last_step'] = r['monitor'][-1]['time_s']
    return stats,nodes,tcp,axes


def pairing(exp,n,d,r,nodes,tcp,axes):
    """Only compare the common history. The preceding pilot restored its camera before opening."""
    previous = exp.previous
    root = previous.OUT
    files = read(root/'lock.json')
    last = read(verified_file(root,n,files,'run.json'))
    result = read(verified_file(root,n,files,'result.json'))
    old_score = read(root/'field/scores.json')[n]
    check(old_score['verified'] and old_score['support']['safe'] and old_score['closures']==2,
          'unsupported comparison')
    placed = bool(last.get('placement'))
    tick = (388 if 'camera_stroke' in d else 371) if placed else 357
    with np.load(verified_file(root,n,files,'support.npz'),allow_pickle=False) as z:
        same = np.array_equal(z['nodes'][:tick],nodes[:tick]) and np.array_equal(z['tcp'][:tick],tcp[:tick])
        check(len(nodes)>=tick and np.allclose(axes[:2],[z['u'],z['v']],atol=1.e-7,rtol=0.),
              'different comparison axes')
    def shared(x):
        action = x['approach']
        fields = ('decision','action','staged') if tick==388 else ()
        return [x['seed'],x['third']['verdict'],action['choice'],action['action'],
                action['trace'][:max(0,tick-356)],x['field']['moves'],*[x['placement'][k] for k in fields]]
    count = 13+int(placed)+int(tick==388)
    motor = shared(last)==shared(d) and result['moves'][:count]==r['moves'][:count]
    current = read(exp.OUT/'lock.json')
    source = current if tick==371 else files
    keys = sorted(k for k in source if k.startswith(n+'/') and k.endswith('.npz') and not k.endswith('/support.npz')
                  and not (placed and k.endswith('_visual_approach_end.npz')))
    # Byte-identical saved arrays also bind the images not used to fit the final plan.
    identical = [k for k in keys if files.get(k)==current.get(k)]
    check(keys and all(k in current and k in files for k in keys) and len(result['moves'])==13+2*placed,
          'lost pre-action history')
    return dict(tick=tick,states=same,commands=motor,images=len(keys),identical=len(identical),
                matched=bool(same and motor and len(keys)==len(identical)),
                nodes=sha256(np.ascontiguousarray(nodes[:tick]).tobytes()).hexdigest(),
                tcp=sha256(np.ascontiguousarray(tcp[:tick]).tobytes()).hexdigest())


def prefix(exp,folder,batch,d,r,nodes,axes,first,second,pairs,runtime):
    begin = second_review(d)
    with (patch.object(chain,'station',base.station),chain.entry.development(),base.current.development(),
          base.session.native.development(),audit.paused.development(),patch.object(exp.gate,'valid',base.live.functional),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        with patch.object(old.stage,'receipts',base.entry_receipts):
            entry = chain.initial(exp,folder,batch,begin,r,first,runtime,nodes,axes)
        held,_ = chain.continuation(exp,batch,begin,dict(r,moves=r['moves'][:13]),second,{},nodes)
        visits = audit.decisions(exp,batch,begin,second,pairs)
    check(len(entry)==8 and all(v['accurate'] and v['functional'] for v in entry.values())
          and len(held)==18 and all(v['verified'] for v in held.values())
          and len(visits)==3 and all(v['matched'] for v in visits.values()),'unverified two-stroke prefix')
    return dict(entry=entry,hold=held,visits=visits)
