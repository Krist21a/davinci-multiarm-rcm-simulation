"""Check every late optical estimate and its physical effect against the sealed replay."""
from pathlib import Path
from unittest.mock import patch

import phase4_bank_review as local
import phase4_chain_bank_replay as replay
from phase4_chain_bank_replay import predict
import phase4_chain_budget_audit as budget
from phase4_chain_direction_audit import damage
from phase4_chain_consensus_audit import (read,sha,check,emit,SLOTS,live,chain,current,
                                           previous,continuation)


def summarize(rows):
    report = budget.summarize(rows)
    seen,confirmed,covered = 0,0,0
    for row in rows.values():
        for key,item in row['visits'].items():
            if not item.get('calibrated'):
                continue
            seen += 1
            if not item['accepted']:
                continue
            proof = item['frontier']
            raw,fresh = proof['original'],proof['projected']
            check(key=='fourth' and raw['status']==fresh['status']==item['wide']=='BELOW_CERT'
                  and raw['interval'][0]<=raw['mm']<=raw['interval'][1]<9.
                  and fresh['mm']==item['measurements'][2] and fresh['interval']==item['interval']
                  and fresh['interval'][0]<=fresh['mm']<=fresh['interval'][1]<9.
                  and all(6.<v<8. for v in item['measurements'][:2]) and item['narrow']=='BELOW',
                  'unconfirmed below-target geometry')
            confirmed += 1
            covered += int(item['covers'])
    return dict(report,bank_attempts=seen,bank_confirmed=confirmed,bank_covered=covered)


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
            for index,(key,item) in enumerate(visits.items()):
                wide = d[key]['wide']
                item['calibrated'] = index>=2 and local.use(d[key]['work'])
                if item['calibrated']:
                    item['frontier'] = wide.get('frontier',{})
                else:
                    check('frontier' not in wide,'unregistered bank read')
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
                                scorer=sha(Path(__file__)),parent=sha(Path(budget.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
