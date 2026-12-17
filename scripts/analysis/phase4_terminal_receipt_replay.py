"""Compare final stroke budgets at the last observed near pose, without issuing motion."""
from contextlib import chdir
from pathlib import Path
import sys

from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_visual_chain_v6 as exp
import phase4_chain_bank_audit as parent
import phase4_terminal_budget as local
import phase4_terminal_receipt as fixed
import phase4_terminal_budget_replay as study
from phase4_chain_replay import chain,old,lock
from run_phase4_visual_chain_v6 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS

ID = 'phase4_terminal_receipt_v1'
OUT = DATA/ID
PINS = ('f09502ec44dbd1cd6020e4c5e283bb7329325f7ab105623371b4d2e35647dfb0',)
SOURCES = (exp,)
native = parent.previous.native
OFFSETS = (0.,-.05,.05)


def registration():
    for module,pin in zip(SOURCES,PINS,strict=True):
        path = HOME/module.ID/'chain'
        report = read(path/'summary.json')
        check(sha(path/'summary.json')==pin and sha(path/'lock.json')==report['lock']
              and sha(path/'scores.json')==report['scores'] and sha(path.parent/'lock.json')==report['physical'],
              'wrong parent')
    files = [Path(__file__),*(Path(m.__file__) for m in (fixed,study,local,parent,parent.replay,native,local.live,
             chain,chain.control,chain.path,chain.progress))]
    return dict(id=ID,parents=list(PINS),slots=SLOTS,modes=list(local.MODES),offsets_mm=list(OFFSETS),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Require the live receipt and archived copy to produce identical plans. All stale receipts '
                 'must be rejected. Verify that the original live tuple failed in the prior implementation. '
                 'Every fourth approach with an accepted pair and two consumed near views. Use only those '
                 'observations for planning, before any change to the closed starting pose. The fourth '
                 'travel cap is the lesser of 2 mm and 9.5 mm less the reviewed upper, with a further '
                 '0.02 mm solver allowance. Compare moving the closed pose forward, splitting the excess '
                 'and shortening the endpoint, along the same nominal path. Lock all plans before using '
                 'the native frozen network at the second near view. Require intact start, tool alignment, '
                 'positive final clearance and exactly 18 lost central connections. Compare lateral shifts '
                 'of plus and minus 0.05 mm. Rank exact then displaced, then listed order. Selection requires '
                 'all applicable nominal cases. No inferred staged image, reservation, closure or authority.')


def predict():
    plan = registration()
    model,limits,protocol = exp.first.reach.constants()
    batch,_,_,frames = parent.replay.verify(exp,read(HOME/exp.ID/'chain/summary.json')['lock'])
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    for name in SLOTS:
        record = rows[exp.ID+'/'+name] = {}
        d = read(exp.OUT/name/'run.json')
        cycle = d['cycles'].get('3')
        keys = chain.tags(3)[:2]
        if not cycle or not all(d.get(k,{}).get('consumed') for k in keys):
            continue
        check(all(cycle['hold'][k]['timing']['functional'] and frames[name]['cycles']['3']['images'][k][
              'result']==cycle['images'][k]['result'] for k in keys) and d['fourth']['accepted'],
              'unverified near frames')
        pair = d['fourth']
        token = pair['verdict']['token']
        online = dict(d,fourth=dict(pair,verdict=dict(pair['verdict'],token=tuple(token))))
        args = 3,batch['station'],model,limits,protocol,batch['binding']['settings']
        try:
            fixed.ORIGINAL(online,*args)
        except ValueError as exc:
            check(str(exc)=='no terminal approach permission','unexpected prior refusal')
        else:
            raise ValueError('original live issue not reproduced')
        for stale in ((3,28),(4,37),[3,29.]):
            try:
                fixed.canonical(dict(pair,verdict=dict(pair['verdict'],token=stale)))
            except ValueError:
                continue
            raise ValueError('wrong identity accepted')
        for mode in local.MODES:
            try:
                value = local.plan(d,3,batch['station'],model,limits,protocol,batch['binding']['settings'],mode)
            except ValueError as exc:
                record[mode] = dict(error=str(exc))
            else:
                if mode=='split':
                    check(value==fixed.near(online,*args)==fixed.near(d,*args),'mismatched live and archived plans')
                record[mode] = dict(candidate=value['candidates'][-1],budget=value['budget'],
                                    digests=value['digests'],clearance_mm=value['min_clearance_mm'])
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==[exp.ID+'/'+n for n in SLOTS],'wrong parent or slots')
    with patch.object(study,'SOURCES',SOURCES):
        report = study.summarize(rows)
    return dict(report,stale_rejected=report['applicable']*3,
                consistent=sum(bool(c) and 'error' not in c['split'] for c in rows.values()))


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed prediction')
    for m in SOURCES:
        parent.replay.verify(m,read(HOME/m.ID/'chain/summary.json')['lock'])
    model,runtime = exp.first.reach.constants()[0],old.stage.native.LuaRuntime()
    with chdir(OUT):
        results = {k:study.assess(DATA/k,v,runtime,model) if v else {} for k,v in read(OUT/'predictions.json').items()}
    report = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
