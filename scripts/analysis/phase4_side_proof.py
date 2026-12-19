"""Independent paired prefix proof. Retain the original literal mismatch in every case."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_side_probe_v1 as exp
from run_phase4_side_probe_v1 import SLOTS,HOME,ROOT,DATA,read,check,sha,emit
import phase4_side_probe_audit as audit

ID = 'phase4_side_proof_v1'
OUT = DATA/ID
FIRST = 'c37f04de0d2c881562c930728170399539f822ebdb8580c9c342ccace2c191e9'
VISION = 'e03517f55f32bab956fb490ea4f7e5006ea52f779a9ae5d54a9a910b41081f7b'
PARENT = 'e40ee57fd504f9ae8f2cb4ab9d9969d21c54713ed9b571090723cd18e214f020'
PHASES = ('field_rehearsal','support_rehearsal')
ORIGINAL = audit.matched


def plan():
    p = HOME/exp.ID
    report = read(p/'field/summary.json')
    check(sha(p/'field/summary.json')==FIRST and report['verified']==report['matched']==0
          and not report['physical_passed'] and not report['directions_only']
          and sha(p/'field/scores.json')==report['scores'] and sha(p/'field/lock.json')==VISION
          and report['physical']==sha(p/'lock.json') and report['scorer']==sha(Path(audit.__file__))
          and sha(HOME/exp.previous.ID/'field/summary.json')==PARENT,'unbound comparison')
    return dict(id=ID,first=FIRST,previous=PARENT,vision=VISION,physical=report['physical'],
        scorer=sha(Path(__file__)),source=report['scorer'],slots=list(SLOTS),phases=list(PHASES),
        design='Post hoc after inspection of the literal tracking mismatch. Preserve V1 and all '
          'its outputs and statuses. Verify both exact phase names, only at tick 354. Every '
          'other field, tick, contact record, node, TCP pose and matched camera record must be '
          'identical. Check the original source seals, rerun the independent verifier with the '
          'same optical lock and the same gates, and reproduce all original scores modulo the '
          'specific paired status and its derived verdicts. The proof does not alter the original '
          'screen, award extra samples, establish slip, authorize action or count for qualification.')


def tracking(a,b):
    check(len(a)==len(b)==354 and a[:353]==b[:353] and (a[-1]['phase'],b[-1]['phase'])==PHASES
          and a[-1].keys()==b[-1].keys() and {k for k in a[-1] if a[-1][k]!=b[-1][k]}=={'phase'},
          'unexplained prefix difference')


def digest(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def paired(experiment,folder,files,r,nodes,tcp):
    result = ORIGINAL(experiment,folder,files,r,nodes,tcp)
    check(result==dict(images=28,identical=28,physical=True,matched=False),'different original receipt')
    name = folder.name
    base = experiment.previous.OUT/name
    old = read(base/'result.json')
    tracking(old['tracking'][:354],r['tracking'][:354])
    check(old['monitor'][:354]==r['monitor'][:354] and len(r['monitor'])>=354,'changed contact history')
    with np.load(base/'support.npz',allow_pickle=False) as z:
        check(digest(nodes[:354])==digest(z['nodes'][:354]) and digest(tcp[:354])==digest(z['tcp'][:354]),
              'different physical arrays')
    historical = read(base.parent/'lock.json')
    for f in files:
        if (f.startswith(name+'/') and f.endswith('.npz') and not f.startswith(name+'/psm')
            and Path(f).stem not in ('setup','support','field_2','field_3','field_4')):
            check(sha(base.parent/f)==historical[f]==files[f]==sha(folder.parent/f),'changed camera evidence')
    return dict(result,matched=True,original_matched=False,tick=354,phases=list(PHASES),
                nodes=digest(nodes[:354]),tcp=digest(tcp[:354]))


def summarize(rows,batch):
    original = read(HOME/exp.ID/'field/scores.json')
    for name,row in rows.items():
        old = original[name]
        prefix = row['field']['prefix']
        check(prefix['phases']==list(PHASES) and prefix['tick']==354 and prefix['matched']
              and not prefix['original_matched'] and len(prefix['nodes'])==len(prefix['tcp'])==64
              and all(prefix[key]==old['field']['prefix'][key] for key in ('images','identical','physical'))
              and dict(row,verified=False,field=dict(row['field'],confirmed=False,
                  prefix=old['field']['prefix']))==old,'changed primary evidence')
    result = audit.summarize(rows,batch)
    check(result['methods']==read(HOME/exp.ID/'field/summary.json')['methods'],'different direction results')
    return dict(result,original_verified=0,original=FIRST,post_hoc=True)


def run():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    src = exp.OUT
    check(sha(src/'field/summary.json')==FIRST and sha(src/'field/scores.json')==
          read(src/'field/summary.json')['scores'] and read(src/'lock.json')==exp.seal(),
          'changed acquisition or first pass')
    for module,pin in ((exp,FIRST),(exp.previous,PARENT)):
        root = HOME/module.ID
        check(sha(root/'field/summary.json')==pin and read(root/'field/summary.json')['physical']==
              sha(root/'lock.json')==sha(module.OUT/'lock.json'),'unexpected history')
    dest = src/'field'
    from phase4_side_probe_audit import (old,chain,current,session,live,support,entry_receipts,field,verified)
    batch,first,second,pairs,repeat = audit.verify(exp,VISION)
    files = read(exp.OUT/'lock.json')
    runtime = old.stage.native.LuaRuntime()
    rows = {}
    with (patch.object(audit,'matched',paired),chain.entry.development(),current.development(),session.native.development(),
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
    audit.verify(exp,VISION)
    emit(OUT/'scores.json',rows)
    report = summarize(rows,read(src/'registration.json'))
    check(info==plan() and sha(dest/'summary.json')==FIRST,'changed sealed record')
    emit(OUT/'summary.json',dict(report,protocol=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print('verified',report['verified'],'directions',report['directions_only'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    run()
