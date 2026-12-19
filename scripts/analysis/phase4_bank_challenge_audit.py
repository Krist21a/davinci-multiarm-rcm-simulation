"""Independent image replay and post-lock assessment of alternating paired-arm motion."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_support_crossover_audit as paired
from phase4_support_crossover_audit import (source,replay,live,read,sha,emit,check,SLOTS,chain,old,
    entry_receipts,current,session,support,verified,prior,HD_KEYS,HD_TICKS)
import phase4_bank_challenge as trial
import phase4_bank_transfer_audit as transfer
import phase4_bank_transport_audit as banks
import phase4_material_transport_audit as material

HOME = material.HOME


def setup(exp,pin):
    return dict(paired.setup(exp,pin),challenge=sha(Path(__file__)),bank=sha(Path(trial.eye.__file__)),
                transport=sha(Path(banks.__file__)),transfer=sha(Path(transfer.__file__)),
                support=sha(Path(paired.__file__)),primary=transfer.PRIMARY,
                diagnostic='Post-lock error decomposition only. For the primary reader keep the same '
                    'loaded and parked optical rows. Replace either the optical offset through step 353 '
                    'or the later common shift by the corresponding per-row mechanical difference. '
                    'Compare both and their joint substitution with the same-row reference after 354. '
                    'Also reuse the original shaft direction scores for all seven comparisons per slot '
                    'and separately for the three post-motion views relative to 354. '
                    'No effect on the registered screen or visual suggestions.')


def one(folder,files):
    observed = paired.one(folder,files)
    check(sha(folder/'run.json')==files[folder.name+'/run.json'],'changed history')
    d = read(folder/'run.json')
    keys = d.get('recovery',{}).get('observed',[])
    check(keys==list(observed['hd'])==list(HD_KEYS[:len(keys)]),'missing archived observation')
    if not keys:
        return dict(observed,bank=None)
    check(d['observations']['arrival']['steps']==144 and d['second_park']['steps']==353
          and [k for k in d if k.startswith('recovery_')]==keys,'changed chronology')
    # The independent worker sees all images in one read, unlike the separate live calls.
    def history(batch,k):
        check(batch==folder.parent.name and k==folder.name,'wrong capture')
        return folder,d,files
    def tags(batch,k):
        return ['arrival','second_park',*keys]
    with patch.multiple(banks,history=history,tags=tags):
        result = banks.observe(folder.parent.name,folder.name)
    return dict(observed,bank=result)


def predict(exp,pin):
    with patch.object(source,'optical',trial.optical),patch.multiple(replay,one=one,setup=setup):
        replay.predict(exp,pin)


def verify(exp,pin):
    with patch.object(replay,'setup',setup):
        return replay.verify(exp,pin)


def targets(order):
    steps = list(trial.trajectory(order))
    return np.array([[0.,0.],[0.,0.],*[-1000.*np.array(steps[i-1][1]) for i in (6,10,14)]])


def movement(rec,order):
    expected = targets(order)
    check([(p['i'],p['j']) for p in rec['pairs']]==[(i,j) for i,j in prior.reader.PAIRS
          if j<len(rec['shots'])],'missing comparison')
    for p in rec['pairs']:
        prior.audit_pair(p)
        check(np.allclose(p['tcp_mm'],expected[p['j']]-expected[p['i']],atol=.02,rtol=0.),
              'different paired displacement')
    if rec['complete']:
        check(len(rec['pairs'])==len(prior.reader.PAIRS) and
              np.allclose(rec['motion']['final_mm'],expected[-1],atol=.02,rtol=0.),'different final position')
    return expected.tolist()


def compare(live_reading,repeated,i):
    check(live_reading['images']==[*repeated['images'][:2],repeated['images'][i+2]]
          and live_reading['initial']==repeated['initial'] and len(live_reading['steps'])==1,
          'different starting observations')
    step = live_reading['steps'][0]
    def untimed(v):
        return {k:value for k,value in v.items() if k!='ms'}
    check(untimed(step)==untimed(repeated['steps'][i]) and step['negatives']==2
          and 0.<step['ms']<=live_reading['process_ms']<1.e6,'different bank observations')
    return step


def decomposition(d,step,nodes,t):
    """For error attribution only. No material values are provided to visual workers."""
    hold = d['hold']['second_park']['reply']
    axis = d['observations']['arrival']['call']['result']['u']
    value = trial.eye.offsets(material.landmarks(hold),material.landmarks(hold['current']),axis)['chord']
    rows = np.isfinite(value)
    def actual(i):
        return material.width(nodes[i,4:8][:,[1,14]])
    loaded,park,now = (actual(i) for i in (143,352,t-1))
    check(np.isfinite([loaded,park,now]).all(),'invalid material stations')
    true_offset = np.where(rows,loaded-park,np.nan)
    estimate = step['widths'][transfer.PRIMARY]
    change = step['change']
    shift = (change['corner_mm']-.5*(change['left_mm']+change['right_mm'])
             if estimate['mm'] is not None else None)
    delta = shift if shift is not None else np.nan
    result = dict(park_observed=material.policy(value),park_actual=material.policy(true_offset),
                  increment_mm=shift,increment_actual=material.policy(np.where(rows,park-now,np.nan)),
                  ideal_offset=material.policy(true_offset+delta),ideal_increment=material.policy(value+park-now),
                  both_ideal=material.policy(true_offset+park-now))
    check(material.policy(value+delta)==estimate,'inconsistent observed increment')
    return result


def grade(d,rec,repeated,nodes):
    hd = rec['hd']
    if not hd:
        check(repeated is None,'invented observation')
        return []
    keys = HD_KEYS[:len(hd)]
    check(len(repeated['steps'])==len(hd) and
          repeated['images']==[rec['anchor'],d['second_park']['digest'],*[v['digest'] for v in hd]],
          'different optical inputs')
    observed = material.recorded(d,'second_park')
    check(observed['rows']==repeated['initial']['chord']['rows'] and
          abs(observed['mm']-repeated['initial']['chord']['mm'])<1.e-8,'changed reference span')
    frames = []
    for i,(key,h) in enumerate(zip(keys,hd,strict=True)):
        t = h['tick']
        b = d[key]['bank']
        step = compare(b,repeated,i)
        state = nodes[[143,t-1]]
        def reference(cols,which):
            p = state[:,4:8][:,:,cols]
            delta = material.width(p[0])-material.width(p[1])
            return material.policy(np.where(np.isin(np.arange(4,8),which),delta,np.nan))
        methods = dict(recorded=material.recorded(d,key),**step['widths'])
        same = {k:reference(v.get('pair') or [1,14],v['rows']) for k,v in methods.items()}
        ref = reference([1,14],[4,5,6,7])
        check(dict(h['reference']['original'],rows=[4,5,6,7])==ref,'material scorer mismatch')
        frames.append(dict(key=key,tick=t,history=sha256(state.tobytes()).hexdigest(),reference=ref,
            outer=h['reference']['outer'],same=same,methods=methods,agreement=step['agreement'],
            witness=step['witness'],change=step['change'],jaw=step['jaw'],ms=step['ms'],
            process_ms=b['process_ms'],negatives=step['negatives'],diagnostic=decomposition(d,step,nodes,t)))
    return frames


def previous_histories():
    result = set()
    for module in (banks,transfer):
        p = HOME/module.ID
        check(read(p/'summary.json')['scores']==sha(p/'scores.json'),'changed comparison')
        for paths in read(p/'scores.json').values():
            for path in paths.values():
                frames = path['frames'] if module is banks else path
                result.update(v['history'] for v in frames)
    return result


def group(frames):
    # The outer span has a different anatomical meaning. Never substitute it for the tested span.
    result = transfer.group(frames)
    result['outer'] = dict(pulls=sum(v['outer']['action']=='would_pull' for v in frames),
        over=sum(v['outer']['action']=='overstretch_veto' for v in frames),
        disagree=sum(v['outer']['action']!=v['reference']['action'] for v in frames),
        correct={m:sum(v['outer']['action']==v['methods'][m]['action'] for v in frames)
                 for m in transfer.METHODS})
    return result


def summarize(rows):
    check(list(rows)==list(SLOTS),'changed population')
    archive = previous_histories()
    seen,novel = {},[]
    frames = []
    wide = hd = matched = total = steps = 0
    for n,row in rows.items():
        r = row['field']
        complete = verified(row)
        check(r['reproduced']==prior.compare_prefixes(r['passive'],r['ids'],r['pairs'],r['anchor'],
              r['replayed'],r['complete']),'changed optical comparison')
        if complete:
            check(r['motion']['order']==list(trial.ORDERS[SLOTS.index(n)]) and
                  r['prefix']==dict(images=28,identical=28,physical=True,matched=True)
                  and [v['tick'] for v in r['material']]==list(HD_TICKS),'missing control')
        check(complete==row['verified'] and r['targets']==movement(r,trial.ORDERS[SLOTS.index(n)])
              and len(r['bank'])==len(r['hd'])<=5 and len(r['reproduced'])==len(r['passive'])
              and (not complete or (len(r['bank'])==5 and len(r['passive'])==3)),'incomplete verification')
        total += int(complete)
        steps += r.get('motion',{}).get('verified',0)
        matched += int(r['confirmed'] and r['matched_hd'])
        wide += sum(r['reproduced'])
        hd += len(r['hd'])
        for i,(v,h) in enumerate(zip(r['bank'],r['hd'],strict=True)):
            check(v['key']==HD_KEYS[i] and v['tick']==HD_TICKS[i]==h['tick']
                  and list(v['methods'])==list(v['same'])==list(transfer.METHODS)
                  and v['agreement']==trial.eye.agreement(v['methods'],v['witness'])
                  and v['negatives']==2 and len(v['history'])==64
                  and 0.<v['ms']<=v['process_ms']<1.e6 and h['reference']['outer']==v['outer']
                  and dict(h['reference']['original'],rows=[4,5,6,7])==v['reference'],'unbound result')
            frames.append(v)
            if v['history'] not in seen:
                seen[v['history']] = v
                if v['history'] not in archive:
                    novel.append(v)
    valid = total==matched==4 and hd==len(frames)==20 and wide==12 and steps==56
    all_frames = group(frames)
    consider = {m:bool(valid and all_frames['over'] and stats['pulls']
                      and stats['correct']==stats['same']==20)
                for m,stats in all_frames['scores'].items() if m!='recorded'}
    def timing(k):
        t = [v[k] for v in frames]
        return dict(median=float(np.median(t)) if t else None,within_200_ms=sum(v<=200. for v in t))
    after = [v for v in frames if v['tick']>354]
    pairs = [p for row in rows.values() for p in row['field']['pairs']]
    directions = {name:{m:prior.statistics(samples,m) for m in prior.eye.METHODS}
                  for name,samples in (('all',pairs),('from_home',[p for p in pairs if p['i']==1]))}
    diagnostic = {k:sum(v['diagnostic'][k]['action']==v['same'][transfer.PRIMARY]['action']
                         and v['diagnostic'][k]['action'] not in ('missing','dispersion') for v in after)
                  for k in ('ideal_offset','ideal_increment','both_ideal')}
    return dict(verified=total,matched=matched,steps=steps,wide=wide,hd=hd,bank=len(frames),
                reproduced=valid,overall=all_frames,after=group(after),diagnostic=diagnostic,directions=directions,
                distinct=group(list(seen.values())),overlap=len(set(seen)&archive),unseen=group(novel),
                negative_checks=sum(v['negatives'] for v in frames),reader_ms=timing('ms'),
                process_ms=timing('process_ms'),primary=transfer.PRIMARY,consider=consider,
                authority=False,qualification=False)


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    filtered = {k:v for k,v in files.items() if Path(k).stem not in HD_KEYS}
    with patch.multiple(prior.trial,ORDERS=trial.ORDERS,trajectory=trial.trajectory):
        rec = prior.field(exp,d,r,observed['wide'],filtered,folder,nodes,tcp,u)
    rec['targets'] = movement(rec,trial.ORDERS[SLOTS.index(folder.name)])
    rec['hd'] = paired.dual(d,r,rec,observed['hd'],files,folder,nodes)
    ref = HOME/exp.parent_run.ID/'field'
    check(sha(ref/'scores.json')==read(ref/'summary.json')['scores'],'changed HD control')
    other = read(ref/'scores.json')[folder.name]['field']['hd'][0]
    rec['matched_hd'] = bool(rec['hd'] and rec['hd'][0]['digest']==other['digest'])
    rec['bank'] = grade(d,rec,observed['bank'],nodes)
    return rec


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
    print('verified, matched, steps, wide, HD, bank',*[report[k] for k in
          ('verified','matched','steps','wide','hd','bank')],flush=True)
    for k in ('overall','after','distinct','unseen'):
        g = report[k]
        print(k,g['n'],g['over'],{m:[v['correct'],v['missed'],v['false_pull'],v['false_clear']]
                                 for m,v in g['scores'].items()},g['agreement'],flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
