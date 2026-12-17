"""Sealed optical fourth-stroke comparison at the actual measured pre-closure states."""
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_visual_chain_v9 as baseline
import run_phase4_visual_chain_v10 as short
import run_phase4_visual_resume_v2 as exp
import phase4_chain_distal_replay as retained
import phase4_resume_replay as resumed
import phase4_terminal_centre as local
from phase4_chain_audit import chain,old,native
from phase4_chain_replay import lock
from run_phase4_visual_resume_v2 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS

ID = 'phase4_terminal_centre_v1'
OUT = DATA/ID
SOURCES = (baseline,short,exp)
PINS = ('446792272789ffcb1eba664cdfcc55c091d55a8360616e40e4b27d6c2c192a39',
        '9f4b3f0c49b123122b4c2087a2d44b98018c80f8326e77a268ba5399907b8cc8',
        'df5df799dc5e3e5e0ea4a1e0c586ac844531c45aaf2ee43232abe0df52a257bb')
OFFSETS = (0.,-.05,.05)


def archive(m):
    return HOME/m.ID/('resume' if m is exp else 'chain')


def source(module):
    pin = read(archive(module)/'summary.json')['lock']
    batch,_,_,frames,*_ = (resumed if module is exp else retained).verify(module,pin)
    return batch,frames


def registration():
    for module,pin in zip(SOURCES,PINS,strict=True):
        path = archive(module)
        report = read(path/'summary.json')
        check(sha(path/'summary.json')==pin and sha(path/'lock.json')==report['lock']
              and sha(path/'scores.json')==report['scores'] and sha(path.parent/'lock.json')==report['physical'],
              'wrong parent')
    files = [Path(__file__),*(Path(m.__file__) for m in (local,local.visible,retained,resumed,native,
             chain,chain.control,chain.path,chain.progress))]
    return dict(id=ID,parents=list(PINS),slots=SLOTS,modes=list(local.MODES),offsets_mm=list(OFFSETS),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Use all twelve attempts in chain V9, V10 and optical resume V2, including the known '
                 'noncentral loss. Include every accepted seven-row return with four consumed positioning '
                 'images. Use only the original closed pose and four optical observations for the proposed '
                 'endpoints. Compare original lever, half and one quarter of the two-row measured span, '
                 'and zero lateral correction. Require the original visual, geometry and reservation checks. '
                 'Seal before scoring the frozen native network at the observed pre-closure state. Verify '
                 'the actual closure where present. Require intact start, positive margin, alignment and '
                 'exactly 18 central losses. Compare lateral displacements plus and minus 0.05 mm as '
                 'diagnostics. Rank by exact cases then exact displaced cases then listed order. Select '
                 'only if every applicable nominal case passes. No simulated motion or completion claim.')


def predict():
    plan = registration()
    model,limits,_ = exp.first.reach.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    for module in SOURCES:
        batch,frames = source(module)
        for name in SLOTS:
            record = rows[module.ID+'/'+name] = {}
            d = read(module.OUT/name/'run.json')
            cycle = d['cycles'].get('3')
            keys = chain.tags(3)[:4]
            if not cycle or 'near' not in cycle or not all(d.get(k,{}).get('consumed') for k in keys):
                continue
            check(all(cycle['hold'][k]['timing']['functional'] and frames[name]['cycles']['3']['images'][k][
                  'result']==cycle['images'][k]['result'] for k in keys),'different optical history')
            pair = d['fourth']
            check(pair['accepted'] and pair['verdict']['status']=='BELOW_CERT'
                  and pair['verdict']['prefix']==7,'missing initial closure checks')
            for mode in local.MODES:
                try:
                    proof = local.prepare(d,3,batch['station'],model,limits,mode)
                    veto = chain.paired.host.Veto(None,None)
                    veto.phase = 'advance'
                    veto.last = SimpleNamespace(**pair['verdict'])
                    cap = chain.progress.reserve(veto,proof,[cycle['images'][k] for k in keys[2:]],
                                                 [d[k] for k in keys[2:]],batch['station'],model)
                except (ValueError,chain.paired.fsm.Stop) as exc:
                    record[mode] = dict(error=str(exc))
                else:
                    record[mode] = dict(proof=proof,cap=cap)
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def network(folder,r,d):
    original = read(folder/'uncut.json')
    baseline = native.base.DamageBaseline(original)
    # Recover the exact measured row-seven state from the central-loss-only native checkpoint.
    before = r['checkpoints']['visual_step_4_1']
    check(before['closures']==3 and before['edges']==dict(prefix_rows=7,farthest_row_end=7,
          farthest_partial_row_end=7,newly_dead_edges=14),'invalid starting edges')
    edges = np.asarray(original,dtype=int).reshape(-1,3).copy()
    for item in edges:
        a,b = sorted(item[:2])
        if a%24==11 and a//24<7 and b-a in (1,25):
            item[2] = 0
    check(native.exact(edges,7),'unrecoverable prior topology')
    if d['closures']==3:
        check(native.exact(read(folder/'final.json'),7),'wrong stationary network')
    return baseline,edges


def assess(folder,record,runtime,model):
    r,d = read(folder/'result.json'),read(folder/'run.json')
    baseline,edges = network(folder,r,d)
    executed = d['closures']==4
    step = d['fourth_arrival' if executed else 'fourth_settled']['steps']
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'][step-1],z['u'],z['v']
    check(not executed or (step==(513 if folder.parent==exp.OUT else 507) and r['checkpoints']['visual_step_4_3']['edges']==
          r['checkpoints']['visual_step_4_1']['edges']),'damage before closure')
    result = {}
    for mode,item in record.items():
        if 'error' in item:
            result[mode] = dict(error=item['error'],passed=False,robust=0)
            continue
        proof = item['proof']
        start,end = [model.pose(np.asarray(proof[k])) for k in ('q','end_q')]
        travel = chain.distance(start[:,3],end[:,3])
        check(.2<=travel<=2. and abs(travel-proof['travel_mm'])<1.e-8,'changed motion bound')
        first = native.sweep(runtime,model,start,xyz,edges)
        intact = np.array_equal(np.asarray(edges).ravel(),first)
        room = min(chain.clearance(model,end,x,v) for x in xyz[9,11:13])-.30
        origin = xyz[7,11:13].mean(0)
        aligned = all(chain.control.stage.alignment(model,p,origin,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,end))
        trials = []
        for mm in OFFSETS:
            pose = end.copy()
            pose[:,3] += .001*mm*u
            cut = native.sweep(runtime,model,pose,xyz,edges)
            observed = native.describe(cut,baseline)
            if mode=='original' and executed and mm==0.:
                check(proof['end_q']==d['cycles']['3']['proof']['end_q'] and
                      np.allclose(d['fourth_arrival']['q'],proof['end_q'],atol=1.e-6,rtol=0.),'changed original action')
                check(np.array_equal(cut,np.asarray(read(folder/'final.json')).ravel()),'unreproduced last cut')
            trials.append(dict(observed,offset_mm=mm,exact=bool(native.exact(cut,9))))
        ok = bool(intact and trials[0]['exact'] and aligned and room>0.)
        result[mode] = dict(executed_reference=executed,step=step,travel_mm=travel,intact=bool(intact),
                            aligned=bool(aligned),room_mm=room,tests=trials,passed=ok,
                            reduction_mm=proof.get('centring',{}).get('reduction_mm',0.),
                            robust=sum(t['exact'] for t in trials[1:]) if ok else 0)
    return result


def summarize(rows):
    check(list(rows)==[m.ID+'/'+name for m in SOURCES for name in SLOTS],'missing earlier trial')
    cases = [item for item in rows.values() if item]
    check(cases and all(list(item)==list(local.MODES) for item in cases),'missing comparison')
    for item in cases:
        for mode,record in item.items():
            if 'error' in record:
                check(not record['passed'] and not record['robust'],'unearned credit')
                continue
            outcomes = record['tests']
            check([t['offset_mm'] for t in outcomes]==list(OFFSETS) and all(
                t['exact']==(t['lost']==18 and t['prefix']==t['farthest']==t['partial']==9 and not t['off_centre'])
                for t in outcomes) and .2<=record['travel_mm']<=2. and record['passed']==bool(record['intact']
                and record['aligned'] and record['room_mm']>0. and outcomes[0]['exact'])
                and record['robust']==(sum(t['exact'] for t in outcomes[1:]) if record['passed'] else 0),
                'unverified sweep')
    ranks = {k:[sum(c[k]['passed'] for c in cases),sum(c[k]['robust'] for c in cases)] for k in local.MODES}
    winner = max(ranks,key=ranks.get)
    return dict(slots=len(rows),applicable=len(cases),ranks=ranks,chosen=winner if ranks[winner][0]==len(cases)
                else None,passed=ranks[winner][0]==len(cases),new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed prediction')
    for m in SOURCES:
        source(m)
    model,runtime = exp.first.reach.constants()[0],old.stage.native.LuaRuntime()
    with chdir(OUT):
        results = {k:assess(DATA/k,v,runtime,model) if v else {} for k,v in read(OUT/'predictions.json').items()}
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
