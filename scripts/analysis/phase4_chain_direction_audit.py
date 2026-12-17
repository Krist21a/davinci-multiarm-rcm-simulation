"""Score local direction estimates and any genuinely executed strokes on the sealed P1 histories."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import phase4_chain_direction as local
from phase4_chain_audit import AT,PHYSICAL,control,old,native
import phase4_chain_consensus_audit as parent
from phase4_chain_consensus_audit import (predict,replay,read,sha,check,emit,SLOTS,live,chain,current,
                                           previous,continuation)


def damage(exp,folder,d,r,nodes,axes):
    original,final = read(folder/'uncut.json'),read(folder/'final.json')
    events = r['tissue']['cut_events']
    check(len(events)==d['closures']==r['tracking'][-1]['closures'],'unmatched closure')
    trace = []
    base = exp.first.cut.DamageBaseline(original)
    actual = native.describe(final,base)
    model = exp.first.reach.constants()[0]
    u,v = axes[:2]
    for i,event in enumerate(events):
        cp = r['checkpoints'].get(PHYSICAL[i])
        opening,arrival = (('open','advanced'),control.OPEN,chain.tags(2)[4:6],chain.tags(3)[4:6])[i]
        step = AT[i]
        check(event['arm']=='psm2' and event['constraints']>0 and event['t']==d[arrival]['stamp']
              and d[arrival]['steps']==step and d[arrival]['consumed'] and d[opening]['consumed']
              and step+8<=len(nodes),'unbound scissor event')
        if cp is not None:
            check(cp['closures']==i+1 and cp['stats']['cut_events']==events[:i+1]
                  and cp['t']==r['monitor'][step+7]['time_s'] and not cp['stats']['torn'],
                  'changed blade checkpoint')
            edges = cp['edges']
        else:
            # The native guard throws before emitting a checkpoint on forbidden losses.
            # Only the stopped network and actual jaw receipts attest this failed event.
            check(i>=2 and i==len(events)-1 and len(nodes)==step+8 and not r['passed']
                  and r['error'].startswith('off-centre loss ') and actual['off_centre']
                  and len(d['cycles'][str(i)]['actions'])==5
                  and d['cycles'][str(i)]['actions'][-1]['end']==r['monitor'][-1]['time_s'],
                  'missing final checkpoint without a recorded mechanical veto')
            final_state = base.score(final)
            edges = {k:final_state[k] for k in ('prefix_rows','farthest_row_end','farthest_partial_row_end',
                                                 'newly_dead_edges')}
        target = 3+2*i
        pose,end = [model.pose(np.asarray(d[k]['q'])) for k in (opening,arrival)]
        xyz = nodes[step-1]
        front = xyz[0 if i==0 else target-2,11:13].mean(0)
        travel = chain.distance(pose[:,3],end[:,3])
        room = min(chain.clearance(model,end,x,v) for x in xyz[target,11:13])-.30
        aligned = all(control.stage.alignment(model,p,front,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (pose,end))
        exact = cp is not None and edges==dict(prefix_rows=target,farthest_row_end=target,farthest_partial_row_end=target,
                                  newly_dead_edges=2*target)
        trace.append(dict(target=target,edges=edges,checkpoint=cp is not None,exact=exact,travel_mm=travel,room_mm=room,
                          aligned=bool(aligned),passed=bool(exact and room>0. and aligned and
                          .2<=travel<=(2. if i else 3.) and (end[:,3]-pose[:,3])@v>0.)))
    check(actual['lost']==r['tissue']['cut']+r['tissue']['seam_releases']
          and (trace or original==final),'unexplained damage')
    exact = native.exact(final,trace[-1]['target']) if trace else original==final
    return dict(actual,exact=bool(exact),events=trace)


def summarize(rows):
    report = parent.summarize(rows)
    for row in rows.values():
        for name,item in row['directions'].items():
            check(name in ('third_near','third_stage','fourth_near','fourth_stage')
                  and len(item['residual_deg'])==len(item['raw_deg'])==(2 if name.endswith('_near') else 4)
                  and max(item['drift_deg'],item['spread_deg'],*item['residual_deg'])<=2.,
                  'unverified multi-frame estimate')
        for n in (2,3):
            key = chain.VISITS[n]
            if row['closures']>n:
                check(all(key+'_'+part in row['directions'] for part in ('near','stage')),
                      'missing confirmed direction')
    return dict(report,off_axis=sum(bool(r['damage']['off_centre']) for r in rows.values()),
                estimates=sum(len(r['directions']) for r in rows.values()),
                third_openings=sum('third_open' in r['hold'] for r in rows.values()),
                fourth_openings=sum('fourth_open' in r['hold'] for r in rows.values()))


def score(exp,pin):
    batch,first,second,extra = replay.verify(exp,pin)
    old = previous.old
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (previous.entry.development(),current.development(),local.development(),
          patch.object(exp.gate,'valid',live.functional),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),
          patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        for name in SLOTS:
            folder = exp.OUT/name
            d,r = read(folder/'run.json'),read(folder/'result.json')
            stats,nodes,axes = previous.support(exp,folder,d,r,batch)
            history = previous.initial(exp,folder,batch,d,r,first[name],runtime,nodes,axes)
            held,path = continuation(exp,batch,d,r,second[name],extra[name].get('cycles',{}),nodes)
            visits = previous.paired_decisions(exp,batch,d,second[name],extra[name])
            frames = list(d['observations'].values())+[d[k] for k in held if k not in d['observations']]
            clocks = [f.get('ms',f.get('elapsed_ms',f.get('clock',{}).get('ms'))) for f in frames]
            item = rows[name] = dict(outcome=r['outcome'],error=r.get('error'),support=stats,closures=d['closures'],
                    damage=damage(exp,folder,d,r,nodes,axes),entry=history,hold=held,visits=visits,
                    withdrawn=bool('withdrawal' in d and d['ready']),released=previous.terminal(d,r,len(nodes)),
                    clocks=[t for t in clocks if t is not None])
            item['directions'] = {}
            for key,record in d['cycles'].items():
                label = chain.VISITS[int(key)]
                for source,stage in (('near','near'),('proof','stage')):
                    if source in record:
                        item['directions'][label+'_'+stage] = record[source]['direction']
            item['verified'] = previous.verified(item)
    report = summarize(rows)
    replay.verify(exp,pin)
    out = exp.OUT/'chain'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(parent.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
