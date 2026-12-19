"""Paired support study. Freeze optical assessments before loading any mechanical labels."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_side_crossover_audit as prior
import phase4_support_crossover as trial
import phase4_side_span as span
import phase4_transverse_audit as independent
from phase4_side_crossover_audit import (source,replay,camera,live,read,sha,emit,check,SLOTS,chain,old,
    entry_receipts,current,session,ARMS,support,actual,verified,KEYS,TICKS,FINAL)
from phase4_support_crossover import HD_KEYS,HD_TICKS,bridge,route

READERS = ('hd','transverse','combined')
REFERENCES = ('original','outer')


def setup(exp,pin):
    return dict(prior.setup(exp,pin),scorer=sha(Path(__file__)),paired=sha(Path(prior.__file__)),
                transverse=sha(Path(independent.__file__)),support_replay=sha(Path(independent.audit.replay.__file__)),
                width_diagnostic=sha(Path(span.__file__)),ticks=list(HD_TICKS))


def one(folder,files):
    wide = source.one(folder,files)
    # The previous optical stage has independently regenerated the loaded image axes.
    channel = independent.audit.replay
    with patch.dict(channel.old.host.packet.VIEWS,work=channel.old.window.VIEW),channel.live.instruments() as (ask,_):
        hd = independent.one(folder,files,ask)
    return dict(wide=wide,hd=hd)


def predict(exp,pin):
    with patch.object(source,'optical',trial.optical),patch.multiple(replay,one=one,setup=setup):
        replay.predict(exp,pin)


def verify(exp,pin):
    with patch.object(replay,'setup',setup):
        return replay.verify(exp,pin)


def compare_history(exp,folder,files,r,nodes,tcp,rec):
    """Check complete histories after checking the original pre-movement prefix separately."""
    parent = exp.previous.OUT
    name = folder.name
    older = read(parent/'lock.json')
    def images(items):
        return {k:v for k,v in items.items() if k.startswith(name+'/') and k.endswith('.npz')
                and not k.startswith(name+'/psm') and Path(k).stem not in ('setup','support',*HD_KEYS)}
    before,after = images(older),images(files)
    check(len(before)==31 and all(name+'/'+k+'.npz' in before for k in KEYS)
          and all(sha(parent/k)==v for k,v in before.items()) and
          all(sha(folder.parent/k)==v for k,v in after.items()),'invalid paired views')
    for tag in ('support.npz','result.json','run.json'):
        check(sha(parent/name/tag)==older[name+'/'+tag],'altered paired history')
    with np.load(parent/name/'support.npz',allow_pickle=False) as z:
        material = np.array_equal(z['nodes'],nodes)
        tools = np.array_equal(z['tcp'],tcp)
    ref = read(parent/name/'result.json')
    last = read(parent/name/'run.json')['field']['passive']
    def untimed(v):
        return [{k:value for k,value in record.items() if k!='process_ms'} for record in v]
    return dict(images=len(before),identical=sum(after.get(k)==v for k,v in before.items()),
                material=material,tools=tools,monitor=r['monitor']==ref['monitor'],
                tracking=r['tracking']==ref['tracking'],wide=untimed(last)==untimed(rec['passive']))


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    # Preserve the original validator. Auxiliary images have their own independent verification.
    filtered = {k:v for k,v in files.items() if Path(k).stem not in HD_KEYS}
    rec = prior.field(exp,d,r,observed,filtered,folder,nodes,tcp,u)
    rec['crossover'] = compare_history(exp,folder,files,r,nodes,tcp,rec)
    return rec


def identical(proof):
    return proof==dict(images=31,identical=31,material=True,tools=True,monitor=True,tracking=True,wide=True)


def dual(d,r,rec,repeated,files,folder,nodes):
    keys = d.get('recovery',{}).get('observed',[])
    check(keys==list(repeated)==list(HD_KEYS[:len(keys)]) and
          len(keys)<=5 and (not rec['complete'] or len(keys)==5),'wrong HD set')
    if not keys:
        return []
    reference = d['hold']['second_park']['reply']['current']['measurement']
    check(reference['pair']==[1,14] and reference['rows']==span.physical.ROWS,'different original span')
    previous = d['third']['guards'][-1]['arms']
    anchor = d['observations']['arrival']['digest']
    ages = (0,6,10,14,14)
    serial = d['third']['sensor']
    seen = {anchor,d['second_park']['digest']}
    result = []
    for i,key in enumerate(keys):
        t = HD_TICKS[i]
        stamp = r['monitor'][t-1]['time_s']
        row,other = d[key],repeated[key]
        expected = bridge.optical.Instant(ages[i],t,stamp,serial,True,True,2)
        check(row['before']==row['after']==asdict(expected) and row['steps']==t and row['stamp']==stamp
              and row['main_serial']==20 and row['digest'] not in seen and
              row['sha256']==files[folder.name+'/'+key+'.npz'] and row['shutter']==dict(
                  sensor=serial,stamp=stamp,serial=i+1,role='support',entropy=[d['seed'],353,i+1]),
              'unbound HD exposure')
        seen.add(row['digest'])
        if i<4:
            check(d[KEYS[i+1]]['instant']['stamp']==stamp and rec['shots'][i+1]['tick']==t,
                  'different optical times')
        bridge.lens.validate(row['lens'],stamp)
        check(row['arms']['psm2']==previous['psm2'] and all(row['arms'][arm][k]==previous[arm][k]
              for arm in ARMS for k in ('jaw','joints')),'changed grip during observation')
        if ages[i]:
            command = d['recovery']['events'][ages[i]-1]['q']
            check(np.allclose([row['arms'][arm]['q'] for arm in ARMS],command,atol=1.e-6,rtol=0.),
                  'changed support after readback')
        event = row['event']
        current = event['reply']['current']
        receipt = current['transverse']
        check(receipt['ids']==[anchor,row['digest']] and event['ids']==other['ids']
              and event['reply']==other['reply'] and current==route.select(current['baseline'],receipt)
              and all(event[k]==route.live.clock.assess(other[k]['functional'],event[k]['ms'])
                      for k in ('timing','hd_clock'))
              and row['process_ms']>=event['timing']['ms']>=event['hd_clock']['ms']>=0.,
              'different optical results')
        view = None
        if 1<=i<=3 and len(rec['passive'])>=i:
            log = rec['passive'][i-1]
            view = log['assessments'][-1]
            check(log['tick']==t and row['proposal']==trial.propose(view,other),'changed visual suggestion')
        else:
            check('proposal' not in row,'reused wide image')
        measures = dict(hd=current['baseline']['measurement'],transverse=receipt['result']['guarded'],
                        combined=current['measurement'])
        x,y = nodes[143],nodes[t-1]
        grades = {k:span.physical.grade(v,x,y) for k,v in measures.items()}
        reference_width = {k:span.measure(x,y,span.physical.ROWS,pair)
                           for k,pair in zip(REFERENCES,([1,14],[1,22]),strict=True)}
        result.append(dict(tick=t,digest=row['digest'],mode=current['mode'],measures=measures,grades=grades,
            observed_pairs=current['facts']['pairs'],
            reference=reference_width,proposal=row.get('proposal'),process_ms=row['process_ms'],
            timing=event['timing'],hd_clock=event['hd_clock']))
    return result


def normal(v):
    return v['mode']=='baseline' and all(m['action']=='in_band' and m['usable'] for m in v['measures'].values())


def confirmation(shots):
    if len(shots)!=5:
        return dict(double=False,combined=False)
    a,b = shots[-2:]
    check(a['tick']==382 and b['tick']==383 and a['digest']!=b['digest'] and b['proposal'] is None,
          'invalid fresh confirmation')
    positive = normal(a) and normal(b)
    return dict(double=positive,combined=bool(positive and a['proposal'] and
                                             a['proposal']['suggestion']=='check_again'))


def performance(events,k):
    agreement = sum(bool(v['grades'][k] and v['grades'][k]['agrees']) for v in events)
    actions = [v['measures'][k]['action'] for v in events]
    return dict(n=len(events),counts=dict(Counter(actions)),same_rows=agreement,
        compared={key:dict(correct=sum(a==v['reference'][key]['action']
                         for a,v in zip(actions,events,strict=True)),
                         pulls=span.contingency([v['reference'][key]['action'] for v in events],
                                                [a=='would_pull' for a in actions])) for key in REFERENCES})


def summarize(rows,batch):
    prior_result = prior.summarize(rows,batch)
    events,decisions,pairs = [],[],[]
    matched = wrong_side = 0
    for key,r in rows.items():
        f = r['field']
        shots = f['hd']
        matched += int(identical(f['crossover']))
        check([v['tick'] for v in shots]==list(HD_TICKS[:len(shots)]) and
              len({v['digest'] for v in shots})==len(shots) and (not r['verified'] or len(shots)==5)
              and f['confirmation']==confirmation(shots),'incomplete optical evidence')
        for i,v in enumerate(shots):
            measures = v['measures']
            check(list(measures)==list(READERS) and all(g['action']==span.policy.expected_action(
                  g['mm'],g['mad']) for g in v['reference'].values()),'changed material action')
            events.append(v)
            p = v['proposal']
            if p is None:
                check(not r['verified'] or i in (0,4),'missing suggestion')
                continue
            log = f['passive'][i-1]
            vision = log['assessments'][-1]
            current = dict(measurement=measures['combined'],mode=v['mode'],facts=dict(pairs=v['observed_pairs']))
            check(log['tick']==v['tick'] and p==trial.propose(vision,dict(reply=dict(current=current))),
                  'changed proposed action')
            decisions.append(v)
            wrong_side += int(p['suggestion']=='consider_pull' and p['side']!=f['actual'][i-1]['side'])
        if r['verified']:
            returned = f['actual'][-1]['state']=='returned'
            clear = all(v['reference'][ref]['action']=='in_band' for v in shots[-2:] for ref in REFERENCES)
            pairs.append(dict(slot=key,returned=returned,clear=clear,**f['confirmation']))
    checks = {ref:span.contingency([v['reference'][ref]['action'] for v in decisions],
              [v['proposal']['suggestion']=='consider_pull' for v in decisions]) for ref in REFERENCES}
    complete = sum(p['combined'] and p['returned'] and p['clear'] for p in pairs)
    premature = {k:sum(p[k] and not (p['returned'] and p['clear']) for p in pairs) for k in ('double','combined')}
    unresolved = sum(v['measures']['combined']['action'] in ('missing','dispersion') for v in events)
    eligible = bool(prior_result['causal']['appearance']['retained'] and matched==4 and
        len(events)==20 and len(decisions)==12 and not unresolved and not wrong_side and
        all(not v['false_pull'] and not v['missed_pull'] for v in checks.values()) and
        complete==2 and not any(premature.values()))
    result = dict(matched=matched,hd=len(events),paired=sum(v['tick']!=FINAL for v in events),
        reproduced=len(events),disturbed=len(decisions),modes=dict(Counter(v['mode'] for v in events)),
        unresolved=unresolved,suggestions=dict(Counter(v['proposal']['suggestion'] for v in decisions)),
        request=checks,wrong_side=wrong_side,confirmed=complete,premature=premature,final_pairs=pairs,
        timed_200_ms=sum(v['process_ms']<=200 for v in events),retain_for_live_test=eligible,authority=False)
    return dict(prior_result,support_pair=result,widths={k:performance(events,k) for k in READERS})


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
            rec = field(exp,d,r,repeat[n]['wide'],files,folder,nodes,tcp,axes[0])
            rec['actual'] = actual(rec,trial.ORDERS[SLOTS.index(n)])
            rec['hd'] = dual(d,r,rec,repeat[n]['hd'],files,folder,nodes)
            rec['confirmation'] = confirmation(rec['hd'])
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
    print(report["support_pair"],flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
