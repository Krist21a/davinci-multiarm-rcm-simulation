"""Score shared blade directions and the extra depth measurements against sealed simulator data."""
from pathlib import Path
from unittest.mock import patch

import phase4_chain_audit as previous
import phase4_chain_consensus_replay as replay
from phase4_chain_consensus_replay import predict,current
from phase4_chain_audit import read,sha,emit,check,SLOTS,live,chain

core = previous.continuation


def continuation(exp,batch,d,r,second,extended,nodes):
    held,path = core(exp,batch,d,r,second,extended,nodes)
    for key,measured in extended.items():
        n = int(key)
        for i,(tag,event) in enumerate(d['cycles'][key]['hold'].items()):
            fresh = measured['hold'][tag]
            extra = event.get('supplement')
            check(extra==fresh.get('supplement'),'different supplementary measurement')
            if not extra:
                continue
            initial = dict(event,timing=event['prior_timing'])
            check(current.supplement.verify(initial,extra['direct'])==extra
                  and extra['accepted']==event['timing']['functional']
                  and event['prior_timing']==live.clock.assess(False,event['prior_timing']['ms'])
                  and 0.<event['prior_timing']['ms']<event['timing']['ms'],'unverified width decision')
            prior = chain.adjacent(n,i)
            check(event['adjacent']['ids']==[held[prior]['ids'][1],event['ids'][1]]
                  and held[prior]['functional'],'unbound adjacent comparison')
            j = d[tag]['steps']-1
            checks = {}
            for name,metric in (('initial',extra['spans']['initial']['measurement']),
                                ('previous',extra['spans']['previous']['measurement']),
                                ('cross',extra['cross']),('independent',extra['independent'])):
                a = d[prior]['steps']-1 if name=='previous' else 143
                checks[name] = live.source.review.grade(metric,nodes[a],nodes[j])
            correct = bool(extra['accepted'] and all(x and x['agrees'] for x in checks.values()))
            held[tag].update(extra=dict(previous=prior,checks=checks,accepted=extra['accepted'],verified=correct),
                             verified=bool(held[tag]['verified'] and correct))
    return held,path


def summarize(rows):
    report = previous.summarize(rows)
    extra = [v['extra'] for x in rows.values() for v in x['hold'].values() if 'extra' in v]
    for item in extra:
        check(len(item['checks'])==4 and item['verified']==bool(item['accepted'] and
              all(v and v['agrees'] for v in item['checks'].values())),'wrong physical width credit')
    return dict(report,additional=len(extra),accepted_extra=sum(v['accepted'] for v in extra),
                verified_extra=sum(v['verified'] for v in extra))


def score(exp,pin):
    batch,first,second,extra = replay.verify(exp,pin)
    old = previous.old
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (previous.entry.development(),current.development(),patch.dict(old.shutter.VIEWS,work=old.window.VIEW),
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
                    damage=previous.damage(exp,folder,d,r,nodes,axes),entry=history,hold=held,visits=visits,
                    withdrawn=bool('withdrawal' in d and d['ready']),released=previous.terminal(d,r,len(nodes)),
                    clocks=[t for t in clocks if t is not None])
            item['verified'] = previous.verified(item)
    report = summarize(rows)
    replay.verify(exp,pin)
    out = exp.OUT/'chain'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(previous.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
