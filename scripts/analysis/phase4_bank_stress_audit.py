"""Independent audit of the signed fixture, apparent directional motion and missed widening."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_bank_stress as trial
import phase4_split_view_audit as prior
from phase4_split_view_audit import check,read,sha,HOME,SLOTS,HD_TICKS,fusion
import phase4_split_span as span
import bilateral_continuous_policy as policy

PREVIOUS = span.CURRENT
START = prior.setup
FIELD = prior.field
SUM = prior.summarize
HISTORY = prior.history_with_parent
METHODS = ('recorded',fusion.WIDTH,'chord_corner_midpoint')
STATES = ('in_band','would_pull','overstretch_veto')


def setup(exp,pin):
    return dict(START(exp,pin),stress=sha(Path(__file__)),fixture=sha(Path(trial.__file__)),
                geometry=sha(Path(span.span.__file__)),columns=span.PAIRS,rows=span.ROWS,
                methods=list(METHODS),protocol=read(exp.SPEC),policy=sha(Path(policy.__file__)),
                depth=sha(Path(policy.geometry.__file__)))


def predict(exp,pin):
    with patch.multiple(prior,setup=setup,trial=trial):
        prior.predict(exp,pin)


def previous():
    found = HISTORY()
    p = HOME/PREVIOUS/'field'
    check(sha(p/'summary.json')==span.PINS[PREVIOUS] and read(p/'summary.json')['scores']==sha(p/'scores.json'),
          'incorrect preceding comparison')
    for r in read(p/'scores.json').values():
        found.update(v['history'] for v in r['field']['bank'])
    return found


def verify_path(rec,order):
    # Derive signed increments from protocol tokens, independently of the live trajectory generator.
    events = rec.get('events',[])
    check(len(order)==14 and len(events)<=14 and (not rec['complete'] or len(events)==14),
          'invalid fixture length')
    total = np.zeros(2,dtype=int)
    spend = np.zeros(2,dtype=int)
    for i,x in enumerate(events):
        token = order[i]
        j = max(0,abs(token)-1)
        total[j] += int(np.sign(token))
        spend[j] += int(token!=0)
        check(x['index']==j and x['start']==354+2*i and max(abs(total))<=5 and max(spend)<=12
              and np.allclose(x['target_m'],-total*.00005,rtol=0.,atol=1.e-15),
              'changed displacement, side or total path')
    return dict(steps=spend.tolist(),last_inward_mm=(total*.05).tolist())


def actual_contacts(r,nodes,tcp,u,v):
    """Keep the last rejected physics sample distinct from completed, tracked motion."""
    path = []
    for j in range(353,len(nodes)):
        sample = r['monitor'][j]
        both = sample['contacts']
        points = nodes[j]
        layer = r['effective_grip']['layer_m']
        deep = policy.supports(points,both,u,v,layer)
        width = {k:span.span.measure(nodes[143],points,span.ROWS,cols) for k,cols in span.PAIRS.items()}
        event = dict(tick=j+1,tracked=j<len(r['tracking']),spans=width,
                     outward_mm=(1000.*((tcp[j,:,:,3]-tcp[352,:,:,3])@u)*[-1.,1.]).tolist())
        for arm,sign,col in [('psm1',1,0),('psm3',-1,-1)]:
            ids = [c['node'] for c in both[arm]]
            depths = policy.geometry.edge_depths(points[:,col],points.reshape(-1,3)[ids],sign*u,v)
            hits = {str(k):float(d) for k,d in zip(ids,depths,strict=True)}
            check(sorted(int(k) for k,d in hits.items() if d>=2.5)==[c['node'] for c in deep[arm]],
                  'mismatched deep support count')
            health = sample['health'][arm]
            event[arm] = dict(depths=hits,deep=deep[arm],second_mm=sorted(hits.values())[-2],
                              drift_mm=health['drift_mm'],state=health['state'])
        path.append(event)
    return path


def check_contacts(path,reason,tracked,total):
    check([p['tick'] for p in path]==list(range(354,total+1)) and
          all(p['tracked']==(p['tick']<=tracked) for p in path),'missing final contact evidence')
    for p in path:
        for arm in prior.ARMS:
            a = p[arm]
            check(a['second_mm']==sorted(a['depths'].values())[-2] and
                  sorted(int(k) for k,d in a['depths'].items() if d>=2.5)==[c['node'] for c in a['deep']]
                  and (not p['tracked'] or len(a['deep'])>=2),'unproved contact')
    if reason=='lost second deep contact':
        check(tracked==total-1 and path and all(path[-1][a]['state']=='stable' for a in prior.ARMS)
              and min(len(path[-1][a]['deep']) for a in prior.ARMS)<2,'unverified deep loss')
    return dict(tracked=tracked,steps=total,weak=[a for a in prior.ARMS if path and
                len(path[-1][a]['deep'])<2],reason=reason)


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    # The legacy proof traces every actual actuator readback, including intermediate solver steps.
    with patch.object(trial.stage,'feedback',trial.feedback):
        rec = FIELD(exp,d,r,observed,files,folder,nodes,tcp,u)
    if 'recovery' in d:
        rec['path'] = verify_path(d['recovery'],trial.ORDERS[SLOTS.index(folder.name)])
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        rec['deep_trace'] = actual_contacts(r,nodes,tcp,u,raw['v'])
    for item in rec['bank']:
        now = nodes[item['tick']-1]
        def spans(origin):
            return {name:span.span.measure(origin,now,span.ROWS,cols) for name,cols in span.PAIRS.items()}
        item['loaded_spans'] = spans(nodes[143])
        item['park_spans'] = spans(nodes[353])
        check(dict(item['loaded_spans']['left'],rows=span.ROWS)==item['reference']
              and item['loaded_spans']['outer']==item['outer'],'incorrect reference')
    return rec


def compare(items,method,same=False):
    observed = []
    for f in items:
        ref = f['same'][method] if same else f['reference']
        obs = f['methods'][method]
        check(obs['action'] in fusion.STATES and ref['action'] in fusion.STATES,'unregistered decision')
        observed.append((ref['action'],obs['action']))
    result = {}
    for expected in STATES:
        related = [b for a,b in observed if a==expected]
        result[expected] = dict(n=len(related),correct=related.count(expected),
            missing=sum(b not in STATES for b in related),
            false_normal=sum(b=='in_band' and b!=expected for b in related),
            false_pull=sum(b=='would_pull' and b!=expected for b in related),
            false_veto=sum(b=='overstretch_veto' and b!=expected for b in related))
    return dict(n=len(items),unscored=sum(a not in STATES for a,b in observed),
                correct=sum(a==b and a in STATES for a,b in observed),states=result)


def group(items):
    states = {k:[f['loaded_spans'][k]['action'] for f in items] for k in span.PAIRS}
    for f in items:
        check(dict(f['loaded_spans']['left'],rows=span.ROWS)==f['reference']
              and f['loaded_spans']['outer']==f['outer'] and all(
              v['action']==span.span.policy.expected_action(v['mm'],v['mad'])
              for source in ('loaded_spans','park_spans') for v in f[source].values()),
              'inconsistent material widths')
    disagree = {k:sum(x!=y for x,y in zip(states['left'],states[k],strict=True)) for k in ('right','outer')}
    return dict(n=len(items),disagree=disagree,
                truth={k:{s:values.count(s) for s in STATES} for k,values in states.items()},
                fixed={k:compare(items,k) for k in METHODS},visible={k:compare(items,k,True) for k in METHODS})


def summarize(rows):
    with patch.multiple(prior,trial=trial,history_with_parent=previous):
        out = SUM(rows)
    archive = previous()
    after,contact = [],{}
    for name,r in rows.items():
        f = r['field']
        contact[name] = check_contacts(f['deep_trace'],r['error'],r['support']['tracked'],r['support']['steps'])
        if r['verified']:
            order = trial.ORDERS[SLOTS.index(name)]
            check(f['path']['steps']==[sum(abs(x)==j for x in order) for j in (1,2)] and
                  np.allclose(f['motion']['final_mm'],f['path']['last_inward_mm'],rtol=0.,atol=.02)
                  and [x['tick'] for x in f['bank']]==list(HD_TICKS),'changed path or missing observation')
        after.extend(x for x in f['bank'] if x['tick']>354)
    novel = {}
    for x in after:
        if x['history'] not in archive:
            novel.setdefault(x['history'],x)
    tests = dict(after=group(after),new=group(list(novel.values())))
    check(tests['new']['n']==out['unseen']['n'],'different novelty assessment')
    full = out['reproduced'] and len(after)==16 and all(tests['new']['truth']['left'].values())
    passed = {k:bool(full and all(g[j][k]['correct']==g['n'] for g in tests.values()
                                for j in ('fixed','visible'))) for k in METHODS}
    return dict(out,stress=tests,stress_pass=passed,contact=contact,stress_scorer=sha(Path(__file__)))


def score(exp,pin):
    with patch.multiple(prior,trial=trial,setup=setup,field=field,summarize=summarize):
        prior.score(exp,pin)
