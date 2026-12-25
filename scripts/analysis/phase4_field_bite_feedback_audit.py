"""Reconstruct real motion and damage. Separately pair with the preceding dynamic attempt."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_field_bite_retry_audit as earlier
from phase4_field_bite_retry_audit import (transfer,prior,history,SLOTS,ARMS,old,chain,parked,base,check,
    sha,read,replay,AT,predict,second_review,trace,pairing,NAMES,STEPS,HOME,lock,stroke)


def paired_attempt(exp,n,d,r,nodes,tcp):
    folder = exp.attempt.OUT
    files = read(folder/'lock.json')
    record = read(history.verified_file(folder,n,files,'run.json'))
    old_result = read(history.verified_file(folder,n,files,'result.json'))
    cycles = [q.get('camera_stroke') for q in (record,d)]
    old_frames = list(cycles[0]['images']) if cycles[0] else []
    stop = len(old_result['monitor'])
    check(stop in (357,391,460) and len(nodes)>=stop,'incomplete comparison')
    with np.load(history.verified_file(folder,n,files,'support.npz'),allow_pickle=False) as z:
        same = np.array_equal(z['nodes'],nodes[:stop]) and np.array_equal(z['tcp'],tcp[:stop])
    current = read(exp.OUT/'lock.json')
    keys = [n+'/'+k+suffix+'.npz' for k in old_frames for suffix in ('','_work')]
    matched = sum(files[k]==current[k] for k in keys)
    compare = d['seed']==record['seed'] and old_result['moves']==r['moves'][:len(old_result['moves'])]
    if old_frames:
        a,b = cycles
        compare &= a['trace']==b['trace'][:len(a['trace'])] and a['actions']==b['actions'][:len(a['actions'])]
        compare &= a['reserve']==b['reserve'] and a['proof']==b['proof']
    return dict(tick=stop,states=same,commands=compare,images=len(keys),identical=matched,
                matched=bool(same and compare and matched==len(keys)))


def summarize(rows,batch):
    result = earlier.summarize(rows,batch)
    attempts,images = 0,0
    for n,r in rows.items():
        item = r['attempt']
        check(item['tick']<=r['support']['steps'] and item['images']=={357:0,391:2,460:8}[item['tick']]
              and item['matched']==(item['states'] and item['commands'] and item['images']==item['identical']),
              'unpaired exposure')
        attempts += item['matched']
        images += item['identical']
    return dict(result,paired_attempts=attempts,matched_stroke_images=images)


def score(exp,pin):
    import phase4_field_feedback_replay as optical
    def verify():
        parent = exp.previous.OUT/'field'
        frozen = read(parent/'summary.json')
        spec = read(exp.SPEC)
        start = read(optical.OUT/'start.json')
        previous = exp.attempt.OUT/'field'
        check(sha(previous/'summary.json')==spec['previous_attempt']
              and sha(previous.parent/'lock.json')==read(previous/'summary.json')['physical']
              and start==optical.plan(pin) and read(optical.OUT/'lock.json')==lock(optical.OUT)
              and not (exp.OUT/'field/scores.json').exists() and sha(parent/'summary.json')==spec['previous']
              and sha(parent/'scores.json')==frozen['scores'] and sha(exp.previous.OUT/'lock.json')==frozen['physical']
              and all(sha(exp.ROOT/k)==v for k,v in read(exp.OUT/'registration.json')['acquisition_sources'].items()),
              'changed assessment or unsealed optics')
        return sha(optical.OUT/'lock.json')
    new_lock = verify()
    batch,first,second,pairs,repeat = replay.verify(exp,pin)
    files = read(exp.OUT/'lock.json')
    cases = base.session.conditions(batch)
    runtime = old.stage.native.LuaRuntime()
    model,limits,_ = exp.first.reach.constants()
    rows = {}
    for n in SLOTS:
        folder = exp.OUT/n
        d,r = read(folder/'run.json'),read(folder/'result.json')
        stats,nodes,tcp,axes = trace(folder,d,r,batch)
        paired = pairing(exp,n,d,r,nodes,tcp,axes)
        initial = history.prefix(exp,folder,batch,d,r,nodes,axes,first[n],second[n],pairs[n],runtime)
        if r['passed']:
            exp.at(exp.sensor.validate_camera(d['station_audit']),batch['station'])
        act = stroke(d,r,nodes,tcp,limits)
        if act:
            # Verify the parked observation solely up to step 356. It precedes any new stroke.
            with patch.object(parked,'moves',prior.moves):
                field = parked.field(d,dict(r,passed=d['field']['complete']),repeat[n],files,folder,model,
                                     cases[n],nodes[:356],tcp[:356])
            check(field['confirmed'] and field['complete'],'unconfirmed camera placement')
            goal = np.asarray(d['approach']['choice']['selected']['goal_q'])
            prior.verify_adjustment(d,r,model,goal,parked.instant(d['field_3']))
            for i,k in enumerate(transfer.stage.SHOTS):
                row = (d['approach'] if i<2 else d['placement'])['rows'][k]
                with patch.dict(old.shutter.VIEWS,work=old.window.VIEW):
                    prior.work(d,files,folder,k,i,r['monitor'][row['steps']-1]['time_s'],row)
        else:
            field = prior.field(d,r,repeat[n],files,folder,model,cases[n],nodes,tcp)
        with patch.object(chain,'AT',AT):
            damage = chain.damage(exp,folder,d,r,nodes,axes)
        rows[n] = dict(initial,outcome=r['outcome'],error=r.get('error'),scenario=cases[n].scenario,
            attempt=paired_attempt(exp,n,d,r,nodes,tcp),support=stats,closures=d['closures'],paired=paired,damage=damage,stroke=act,field=field,approach_reason=d['approach']['choice']['reason'])
    report = summarize(rows,batch)
    check(verify()==new_lock,'changed optical predictions')
    out = exp.OUT/'field'
    exp.emit(out/'scores.json',rows)
    exp.emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                    optical=new_lock,scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print('seal',sha(out/'summary.json'),flush=True)
