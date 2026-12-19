"""Prospective evaluation of paired view motion and non-actuating support suggestions."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_bank_challenge_audit as base
from phase4_bank_challenge_audit import (source,replay,live,read,sha,emit,check,SLOTS,chain,old,
    entry_receipts,current,session,support,verified,prior,HD_KEYS,HD_TICKS,HOME)
import phase4_split_view as trial
import phase4_cross_view_directions as exploratory
from phase4_split_view import fusion

OLDER = exploratory.DOUBLE
ARMS = ('psm1','psm3')


def setup(exp,pin):
    plan = base.setup(exp,pin)
    # Retain the inherited endpoint counterfactual strictly as a secondary diagnostic.
    original = plan.pop('primary')
    return dict(plan,secondary_width=original,primary=fusion.PRIMARY,width=fusion.WIDTH,
                split=sha(Path(fusion.__file__)),analysis=sha(Path(__file__)),
                retrospective=sha(Path(exploratory.__file__)))


def prefixes(wide,hd,actions):
    """Recreate each prefix from the independent full-sequence replay, without a future image."""
    check(len(hd)==len(actions)<=5 and len(wide['images'])<=5,'incomplete optical replay')
    result = []
    for j in range(2,min(len(wide['images']),len(hd)+1)):
        subset = dict(images=wide['images'][:j+1],pairs=[p for p in wide['pairs'] if p['j']<=j])
        result.append(fusion.assess(subset,hd[:j],actions[j-1]))
    return result


def one(folder,files):
    record = base.one(folder,files)
    bank = record['bank']
    measures,actions = [],[]
    if bank:
        for digest,step,entry in zip(bank['images'][2:],bank['steps'],record['hd'].values(),strict=True):
            measures.append(fusion.sample(digest,step))
            actions.append(entry['reply']['current']['measurement']['action'])
    return dict(record,split=prefixes(record['wide'],measures,actions))


def predict(exp,pin):
    with patch.object(source,'optical',trial.optical),patch.multiple(replay,one=one,setup=setup):
        replay.predict(exp,pin)


def verify(exp,pin):
    with patch.object(replay,'setup',setup):
        return replay.verify(exp,pin)


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    with patch.object(base,'trial',trial):
        rec = base.field(exp,d,r,observed,files,folder,nodes,tcp,u)
    # Require independent replay of all causal observations, preserving the live record.
    rec['split'] = [d[k]['split'] for k in HD_KEYS if 'split' in d.get(k,{})]
    check(rec['split']==observed['split'] and all(('split' in d[k])==(1<=i<=3)
          for i,k in enumerate(d.get('recovery',{}).get('observed',[]))) and
          len(rec['split'])==len(rec['passive']),'unreproduced side estimates')
    return rec


original_histories = base.previous_histories


def history_with_parent():
    result = original_histories()
    p = HOME/OLDER/'field'
    check(sha(p/'summary.json')==exploratory.PINS[OLDER] and
          sha(p/'scores.json')==read(p/'summary.json')['scores'],'different preceding challenges')
    for row in read(p/'scores.json').values():
        result.update(v['history'] for v in row['field']['bank'])
    return result


def arm_sets(labels,action):
    return [s for s,v in zip(fusion.SIDES,labels,strict=True) if v=='inward' and action=='would_pull']


def assess(rec):
    """Validate optical-only outputs separately from tool and peripheral motion labels."""
    pairs = {(p['i'],p['j']):p for p in rec['pairs']}
    check(len(rec['split'])==len(rec['passive'])<=3 and
          (not rec['complete'] or len(rec['split'])==3),'missing paired decisions')
    samples = []
    for j,v in enumerate(rec['split'],2):
        i = j-1
        width = rec['bank'][i]
        check(v['wide']==rec['ids'][:j+1] and v['hd']==[h['digest'] for h in rec['hd'][:j]]
              and len(set(v['hd']+v['wide']))==len(v['wide'])+len(v['hd'])
              and width['tick']==rec['shots'][j]['tick']==rec['passive'][j-2]['tick']==HD_TICKS[i],
              'noncausal exposure')
        def measurement(k):
            f = rec['bank'][k-1]
            return dict(jaw=f['jaw'],corner=f['change']['corner_mm'])
        sample = dict(tick=width['tick'],reference=width['reference']['action'],preview=v['preview'])
        for label,k in (('fixed',1),('recent',i)):
            p = pairs[k,j]
            start,end = measurement(k),measurement(j)
            pred = exploratory.directions(p['result'],start,end)
            check(v[label]['split']==pred[fusion.PRIMARY] and v[label]['wide']==pred['texture_texture']
                  and v[label]==fusion.estimate(p['result'],start['jaw'],end['jaw']),'changed direction')
            def values(key):
                check(len(p[key])==2 and np.isfinite(p[key]).all(),'unknown motion')
                return [exploratory.eye.direction(x) for x in p[key]]
            sample[label] = dict(v[label],tcp=values('tcp_mm'),outer=values('outer_mm'),
                                 tcp_mm=p['tcp_mm'],outer_mm=p['outer_mm'])
        actions = width['methods']
        check(v['preview']==fusion.suggestion(v['fixed']['split'],actions[fusion.WIDTH]['action'],
              actions['recorded']['action']),'altered preview')
        sample['expected'] = arm_sets(sample['fixed']['tcp'],sample['reference'])
        samples.append(sample)
    return samples


def direction_score(samples,label,method,ref):
    rows = [s[label] for s in samples]
    sides = [(a,b) for r in rows for a,b in zip(r[ref],r[method],strict=True)]
    correct = sum(r[method]==r[ref] for r in rows)
    errors = [abs(x-y) for r in rows for x,y in zip(r[ref+'_mm'],r[method+'_mm'],strict=True)
              if y is not None]
    still = [r for r in rows if max(abs(x) for x in r[ref+'_mm'])<=.01]
    return dict(n=len(rows),joint=correct,missing=sum(b==fusion.UNKNOWN for a,b in sides),
        stationary=len(still),correct_stationary=sum(r[method]==['quiet','quiet'] for r in still),
        missed=sum(a!='quiet' and a!=b for a,b in sides),
        false_motion=sum(a=='quiet' and b in ('inward','outward') for a,b in sides),
        left=sum(r[ref][0]==r[method][0] for r in rows),right=sum(r[ref][1]==r[method][1] for r in rows),
        inward=sum(a=='inward' for a,b in sides),outward=sum(a=='outward' for a,b in sides),
        correct_outward=sum(a==b=='outward' for a,b in sides),
        measured=len(errors),mae_mm=float(np.mean(errors)) if errors else None)


def preview_score(samples,key):
    pairs = [(set(v['expected']),set(v['preview'][key])) for v in samples]
    return dict(n=len(pairs),exact=sum(a==b for a,b in pairs),expected=sum(bool(a) for a,b in pairs),
        suggested=sum(bool(b) for a,b in pairs),missed=sum(len(a-b) for a,b in pairs),
        false_arms=sum(len(b-a) for a,b in pairs),fully_missed=sum(bool(a and not b) for a,b in pairs),
        pull_without_inward=sum(v['reference']=='would_pull' and not v['expected'] for v in samples))


def summarize(rows):
    with patch.object(base,'trial',trial),patch.object(base,'previous_histories',history_with_parent):
        result = base.summarize(rows)
    result['secondary_width'] = result.pop('primary')
    result['secondary_diagnostic'] = result.pop('diagnostic')
    samples = [s for row in rows.values() for s in assess(row['field'])]
    estimates = {k:{ref:{m:direction_score(samples,k,m,ref) for m in ('split','wide')}
                    for ref in ('tcp','outer')} for k in ('fixed','recent')}
    previews = {k:preview_score(samples,k) for k in ('candidate','corroborated')}
    tools = [g['tcp'] for g in estimates.values()]
    directions_ok = bool(result['reproduced'] and len(samples)==12 and tools[1]['split']['outward']
        and all(g['split']['joint']==12 and g['split']['joint']>=g['wide']['joint']
                and not g['split']['missing'] and not g['split']['false_motion'] for g in tools))
    contacts = [v['contacts'] for r in rows.values() for v in r['field']['material'] if v['tick']>354]
    grip = {}
    for arm in ARMS:
        data = [v[arm] for v in contacts]
        grip[arm] = dict(n=len(data),changed=sum(bool(v['added'] or v['lost']) for v in data),
                         nonstable=sum(v['state']!='stable' for v in data),
                         maximum_drift_mm=max((v['drift_mm'] for v in data),default=None))
    checks = dict(directions=directions_ok,width=result['consider'][fusion.WIDTH],
                  both=bool(directions_ok and result['consider'][fusion.WIDTH]))
    before = [r['field']['bank'][0] for r in rows.values() if r['field']['bank']]
    history = history_with_parent()
    anchors = dict(count=len(before),distinct=len({v['history'] for v in before}),
                   seen=sum(v['history'] in history for v in before))
    return dict(result,primary=fusion.PRIMARY,width=fusion.WIDTH,estimates=estimates,preview=previews,
                checks=checks,grip=grip,anchors=anchors,split_replayed=len(samples),executed=0)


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
    report = summarize(rows)
    verify(exp,pin)
    out = exp.OUT/'field'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print('physical',report['verified'],'replayed',report['reproduced'],'checks',report['checks'],flush=True)
    for which in ('fixed','recent'):
        print(which,report['estimates'][which]['tcp'],flush=True)
    print('proposals',report['preview'],'unseen',report['unseen']['n'],flush=True)
    print('width',report['after']['scores'][fusion.WIDTH],flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
