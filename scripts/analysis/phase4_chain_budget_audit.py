"""Check every late optical estimate and its physical effect against the sealed replay."""
from pathlib import Path
from unittest.mock import patch

import phase4_chain_budget as local
import phase4_chain_budget_replay as replay
from phase4_chain_budget_replay import predict
import phase4_chain_visible_audit as visible
from phase4_chain_direction_audit import damage
from phase4_chain_consensus_audit import (read,sha,check,emit,SLOTS,live,chain,current,
                                           previous,continuation)


def summarize(rows):
    report = visible.summarize(rows)
    cases = [r for r in rows.values() if 'final_plan' in r]
    for row in cases:
        plan = row['final_plan']
        check(plan['budget']['mode']=='split' and row['visits']['fourth']['accepted']
              and plan['clearance_mm']>=.40 and .20<=plan['travel_mm']<plan['budget']['limit_mm']<=2.
              and abs(plan['budget']['approach_mm']-plan['budget']['setback_mm'])<.02,
              'unverified remaining travel')
    check(all('final_plan' in r for r in rows.values() if r['closures']==4),'missing terminal plan')
    return dict(report,final_plans=len(cases))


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
            if 'near' in d['cycles'].get('3',{}):
                plan = d['cycles']['3']['near']
                item['final_plan'] = dict(budget=plan['budget'],clearance_mm=plan['min_clearance_mm'],
                    travel_mm=plan['candidates'][-1]['travel_mm'])
            item['verified'] = previous.verified(item)
    report = summarize(rows)
    replay.verify(exp,pin)
    out = exp.OUT/'chain'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(visible.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
