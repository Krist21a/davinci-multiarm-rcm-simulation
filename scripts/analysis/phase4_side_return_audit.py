"""Compare passive optical assessments to actual tool and sheet motion after optical lock."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_side_return as trial
import phase4_shaft_return as reader
import phase4_side_probe_audit as source
import phase4_aperture_response as geometry
from phase4_side_probe_audit import (replay,camera,live,read,sha,emit,check,SLOTS,chain,old,entry_receipts,
                                    current,session,ARMS,support,screen,eye,audit_pair,statistics,verified)

KEYS,TICKS = trial.KEYS,trial.TICKS
STATES = ('displaced','partial','returned')
ROWS = [4,5,6,7]


def setup(exp,pin):
    with patch.object(source,'reader',reader):
        return dict(source.setup(exp,pin),scorer=sha(Path(__file__)),base=sha(Path(source.__file__)),
                    width=sha(Path(geometry.__file__)),reader_base=sha(Path(reader.original.__file__)))


def predict(exp,pin):
    with patch.object(source,'optical',trial.optical),patch.multiple(replay,one=source.one,setup=setup):
        replay.predict(exp,pin)


def verify(exp,pin):
    with patch.object(replay,'setup',setup):
        return replay.verify(exp,pin)


def matched(exp,folder,files,r,nodes,tcp):
    base = exp.previous.OUT
    prior_files = read(base/'lock.json')
    name = folder.name
    prefix = name+'/'
    def images(seq):
        return {k:v for k,v in seq.items() if k.startswith(prefix) and k.endswith('.npz')
                and not k.startswith(prefix+'psm') and Path(k).stem not in
                ('setup','support','field_3','field_4')}
    before,after = images(prior_files),images(files)
    check(sha(base/'lock.json')==sha(exp.HOME/base.name/'lock.json') and len(before)==29
          and all(prefix+k+'.npz' in before for k in KEYS[:3]),'incomplete historical control')
    check(all(v==sha(base/k) for k,v in before.items()) and
          all(v==sha(folder.parent/k) for k,v in after.items()),'changed historical image')
    for key in ('result.json','support.npz'):
        check(sha(base/name/key)==prior_files[prefix+key],'altered control')
    ref = read(base/name/'result.json')
    with np.load(base/name/'support.npz',allow_pickle=False) as z:
        same = np.array_equal(z['nodes'][:366],nodes[:366]) and np.array_equal(z['tcp'][:366],tcp[:366])
    return dict(images=len(before),identical=sum(after.get(k)==v for k,v in before.items()),
        physical=same,matched=same and before==after and
        all(ref[key][:366]==r[key][:366] for key in ('monitor','tracking')))


def material(r,nodes,tcp,u,tick):
    """Score only. Positive width differences mean narrowing from the last pre-motion shutter."""
    a,b = TICKS[1]-1,tick-1
    home,now = nodes[a],nodes[b]
    changes = {}
    for arm in ARMS:
        before,after = [set(r['tracking'][k][arm]['ids']) for k in (a,b)]
        health = r['monitor'][b]['health'][arm]
        changes[arm] = dict(lost=sorted(before-after),added=sorted(after-before),state=health['state'],
                            drift_mm=health['drift_mm'],depth_mm=r['tracking'][b][arm]['deepest_mm'])
    return dict(tick=tick,contacts=changes,gap=geometry.width(home,now,ROWS,11,12),
                span=geometry.width(home,now,ROWS,1,22),
                tcp_mm=(1000.*((tcp[b,:,:,3]-tcp[a,:,:,3])@u)*[1.,-1.]).tolist(),
                peripheral_mm=[float((1-2*k)*1000.*np.median((now[ROWS,c]-home[ROWS,c])@u))
                               for k,c in enumerate((1,22))])


def compare_prefixes(logs,ids,pairs,axis_digest,complete):
    expected = [reader.classify(ids[:n],[p for p in pairs if p['j']<n]) for n in range(3,len(ids)+1)]
    check(len(logs)<=len(expected) and (not complete or len(logs)==len(expected)==3),'missing passive record')
    for i,row in enumerate(logs):
        check(row['anchor']==axis_digest and row['tick']==TICKS[i+2] and row['digests']==ids[:i+3]
              and np.isfinite(row['process_ms']) and row['process_ms']>0,'unbound causal checkpoint')
    return expected,[row['assessments']==expected[:i+1] for i,row in enumerate(logs)]


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    with patch.multiple(source,trial=trial,reader=reader,TICKS=TICKS,matched=matched):
        result = source.field(exp,d,r,observed,files,folder,nodes,tcp,u)
    logs = d.get('field',{}).get('passive',[])
    ids = [v['digest'] for v in observed['images']]
    anchor = d['observations']['arrival']['digest'] if ids else None
    expected,same = compare_prefixes(logs,ids,result['pairs'],anchor,result['complete'])
    check(expected==observed.get('assessments',[]),'changed worker classification')
    result.update(passive=logs,replayed=expected,reproduced=same,ids=ids,anchor=anchor,
                  material=[material(r,nodes,tcp,u,t) for t in (*TICKS[1:],379)
                            if t<=len(r['tracking'])])
    return result


def summarize(rows,batch):
    check(list(rows)==list(SLOTS)==list(batch['cases']),'wrong paired histories')
    counts = {state:0 for state in STATES}
    replayed = false_returns = arm_correct = detected = 0
    costs = []
    for k,row in rows.items():
        rec = row['field']
        shots = rec['shots']
        check(row['verified']==verified(row) and rec['complete']==(row['outcome']=='completed')
              and rec['confirmed']==(rec['complete'] and rec['prefix']['matched'])
              and [s['tick'] for s in shots]==list(TICKS[:len(shots)])
              and [(r['i'],r['j']) for r in rec['pairs']]==[(i,j) for i,j in reader.PAIRS if j<len(shots)],
              'unearned physical credit')
        order = trial.ORDERS[SLOTS.index(k)]
        if rec['complete']:
            check(rec['motion']['order']==list(order) and len(rec['ids'])==5
                  and [v['tick'] for v in rec['material']]==[*TICKS[1:],379],'wrong paired series')
            check(rec['confirmed']==(rec['prefix']==dict(images=29,identical=29,physical=True,matched=True)),
                  'changed pairing proof')
        expected,same = compare_prefixes(rec['passive'],rec['ids'],rec['pairs'],rec['anchor'],rec['complete'])
        check(rec['replayed']==expected and rec['reproduced']==same,'unearned replay')
        replayed += sum(same)
        for idx,log in enumerate(rec['passive']):
            label = log['assessments'][-1]
            correct = label['side']==eye.SIDES[order[0]]
            actual = STATES[idx]
            detected += 1
            costs.append(log['process_ms'])
            arm_correct += int(correct)
            counts[actual] += int(correct and label['state']==actual)
            false_returns += int(label['state']=='returned' and (not correct or actual!='returned'))
        for p in rec['pairs']:
            audit_pair(p)
            targets = np.zeros((5,2))
            targets[2,order[0]] = .3
            targets[3,order[0]] = .15
            check(np.allclose(p['tcp_mm'],targets[p['j']]-targets[p['i']],rtol=0.,atol=.02),
                  'changed unilateral label')
    shots = [s for row in rows.values() for s in row['field']['shots']]
    pairs = [p for row in rows.values() for p in row['field']['pairs']]
    stats = {m:statistics(pairs,m) for m in eye.METHODS}
    physical = all(row['verified'] for row in rows.values())
    eligible = [m for m,v in stats.items() if physical and v['joint']==28 and
                not v['opposite_alarms'] and v['static']==[8,8] and v['single']==[20,20]]
    qualified = physical and replayed==12 and false_returns==0 and all(v==4 for v in counts.values())
    causal = dict(n=detected,side=arm_correct,states=counts,false_returns=false_returns,replayed=replayed,
                  retained=qualified,timely_200_ms=sum(v<=200 for v in costs),
                  median_ms=float(np.median(costs)) if costs else None)
    return dict(slots=len(rows),verified=sum(r['verified'] for r in rows.values()),
        matched=sum(r['field']['confirmed'] for r in rows.values()),closures=[r['closures'] for r in rows.values()],
        off_axis=sum(len(r['damage']['off_centre']) for r in rows.values()),
        observations=len(shots),right_possible=sum(screen.possible(s['psm3']) for s in shots),
        exposure_200_ms=sum(s['clock']['timely_200_ms'] for s in shots),
        components_200_ms=sum(s['detect']['timely_200_ms'] for s in shots),
        comparisons_200_ms=sum(camera.assess(True,p['read_ms'])['timely_200_ms'] for p in pairs),
        refused={k:r['error'] for k,r in rows.items() if not r['verified']},
        causal=causal,methods=stats,comparisons=len(pairs),negative_checks=sum(p['missing'] for p in pairs),
        directions_only=eligible,physical_passed=physical,active_recovery=0,
        complete_cuts=0,authority=False,qualification=False)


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
    report = summarize(rows,batch)
    verify(exp,pin)
    out = exp.OUT/'field'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print({k:v for k,v in report.items() if k!="methods"},flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
