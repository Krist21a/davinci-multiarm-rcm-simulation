"""Post-lock audit of closed staging. Recompute joint commands from archived shutter pixels."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_closed_stage as live
from run_phase4_closed_stage import (stage,read,sha,emit,check,reach,archive,shutter,eye,
                                     window,host,optics,pairs,prior,SLOTS)
import phase4_entry_offset as grip

ORDER = stage.ORDER
STEPS = (128,129,144,145)
geo = reach.projection


def verify(experiment,pin):
    folder = experiment.OUT
    check(sha(folder/'lock.json')==pin and read(folder/'lock.json')==experiment.seal()
          and read(folder/'registration.json')==experiment.registration()
          and list(read(folder/'outcomes.json'))==SLOTS,'changed acquisition')
    return read(folder/'registration.json')


def mechanics(folder,log,r,batch):
    check(r['batch_sha256']==sha(folder.parent/'registration.json')==log['registration_sha256']
          and r['run_sha256']==sha(folder/'run.json') and r['dedicated']['exited']
          and r['dedicated']['ports_free'] and r['outcome']==read(folder.parent/'outcomes.json')[folder.name]
          and log['slot']==folder.name and log['authorized'] is False and log['closures']==0
          and log['closed'] and log['mode']=='visual_closed_entry'
          and log['seed']==batch['closed_stage']['seed_base']+SLOTS.index(folder.name)
          and not r['truth'].get('mechanical_cut_planning') and r['plain']['axis_spheres']==0
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['skins']==[1196,144]
          and r['support_sha256']==sha(folder/'support.npz') and r['final_sha256']==sha(folder/'final.json')
          and log['station_audit']==batch['station'],'invalid live fixture')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        frame = geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
        nodes,tcp = z['nodes'],z['tcp']
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])>=128
          and pairs.joint.digest(nodes,tcp,*frame[:2],128)==r['preload_sha256']==r['expected_preload']
          and r['expected_preload']==batch['joint']['preload_sha256'][folder.name],'changed preload')
    stats = grip.verify_support(r,nodes,frame) if len(nodes)>128 else dict(steps=len(nodes))
    unchanged = read(folder/'uncut.json')==read(folder/'final.json')
    alarms = [a for a in r['rcm'] if a['failures'] or a['collision_blocks'] or a['max_drift_m']>.0005]
    healthy = all(all(h['state']=='stable' for h in m['health'].values()) for m in r['monitor'])
    check(not r['tissue']['torn'] and unchanged and not alarms and healthy,'mechanical violation')
    return stats,nodes,frame


def grade_point(decision,ref,frame,actual=None):
    goal = ref-.005*frame[1]
    p = geo.array(decision['row0'],(3,))
    g = geo.array(decision['entrance'],(3,))
    u,v = (geo.array(decision[k],(3,)) for k in ('u','v'))
    angles = [stage.direction_error(axis,expected) for axis,expected in zip((u,v),frame[:2])]
    result = dict(row0_mm=stage.distance(p,ref),setback_mm=stage.distance(g,goal),axes_deg=angles)
    errors = [result['row0_mm'],result['setback_mm']]
    if actual is not None:
        tcp = geo.array(actual,(3,4))
        tip = geo.array(decision['tip'],(3,))
        result.update(actual_mm=stage.distance(tcp[:,3],goal),tip_mm=stage.distance(tip,tcp[:,3]),
                      visual_mm=stage.distance(tip,g),encoder_mm=decision['encoder_gap_mm'])
        errors.extend(result[k] for k in ('actual_mm','tip_mm','visual_mm','encoder_mm'))
    result['accurate'] = max(errors)<=.40 and max(angles)<=5.
    return result


def audit(folder,batch,camera):
    log,r = (read(folder/(f+'.json')) for f in ('run','result'))
    stats,nodes,frame = mechanics(folder,log,r,batch)
    observed = log['observations']
    check(list(observed)==list(ORDER[:len(observed)])==list(log['captures']),'wrong shutter order')
    model,limits,_ = reach.constants()
    sequence = stage.Sequence(model,limits,batch['station'])
    camera.reset()
    decisions = {}
    target = None
    for i,(tag,row) in enumerate(observed.items()):
        key = log['captures'][tag]
        meta = r['checkpoints']['visual_'+tag]
        receipt = row['shutter']
        check(row['stamp']==key['stamp']==meta['t'] and row['steps']==STEPS[i]
              and not meta['closures'] and not meta['edges']['newly_dead_edges']
              and np.allclose(row['jaws'],[0.,0.],atol=1.e-6,rtol=0.) and
              receipt['sensor']==observed['reference']['shutter']['sensor'],'incorrect stage readback')
        shutter.validate(receipt,receipt['sensor'],row['stamp'],i+1,'work')
        path = folder/(tag+'.npz')
        check(sha(path)==key['sha256'],'changed pixels')
        with np.load(path,allow_pickle=False) as z:
            check(z.files==['rgb','depth','valid'],'non-optical payload')
            inputs = host.packet.packet('work',tuple(z[k] for k in z.files))
        token = optics.fingerprint(inputs)
        fresh = camera.read(inputs)
        call = row['call']
        check(row['digest']==token,'swapped frame')
        matching = fresh['result']==call['result'] and not fresh['late']
        current = decisions[tag] = dict(ms=row.get('ms',row.get('elapsed_ms')),reader_ms=call['ms'],
                                        replay=matching,accepted=row['consumed'],reason=row.get('refusal'))
        if not row['consumed']:
            check(i==len(observed)-1 and r['outcome']=='rejected','resumed after refusal')
            break
        check(matching and len(row['parts_ns'])==6 and min(row['parts_ns'])>0
              and row['ms']==sum(row['parts_ns'])*1.e-6 and row['ms']<=200.
              and 0<=call['ms']<=row['parts_ns'][3]*1.e-6,'unverified clock or inference')
        dec = sequence.observe(tag,row['stamp'],row['q'],token,fresh)
        check(dec==row['decision'],'command changed in replay')
        q = sequence.consume(row['stamp'],row['q'],True,row['ms'])
        if tag=='stage':
            target = q
        actual = None
        if tag in ORDER[2:]:
            side = log['scoring_sidecars'][tag]
            check(side['stamp']==row['stamp'],'stale tool score')
            actual = side['tcp']
        ref = nodes[row['steps']-1,0,11:13].mean(0)
        current.update(grade_point(dec,ref,frame,actual),drift=dec['drift'])
    moves = r['moves']
    if moves:
        check(len(moves)<=2 and target is not None and np.array_equal(moves[0]['q'],target)
              and all(m['closed'] for m in moves),'unbound entry')
    if len(moves)==2:
        check(sequence.confirmed and np.allclose(moves[1]['q'],observed['stage']['q'],rtol=0.,atol=1.e-6),
              'unconfirmed return')
    completed = (r['outcome']=='completed' and r['passed'] and r['phase']=='complete' and log['ready']
                 and log['returned'] and log['confirmed'] and sequence.confirmed and len(moves)==2
                 and all(m['accepted'] for m in moves) and len(nodes)==160
                 and all(not any(r['checkpoints']['release_'+str(k)]['counts'].values()) for k in range(5)))
    return dict(outcome=r['outcome'],error=r.get('error'),observations=decisions,support=stats,
                moved=bool(moves and moves[0]['accepted']),returned=bool(completed),confirmed=sequence.confirmed,
                passed=bool(completed and all(d['accurate'] for d in decisions.values())),closures=log['closures'])

def summarize(grades):
    check(list(grades)==SLOTS,'missing conditions')
    runs = list(grades.values())
    rows = [v for r in runs for v in r['observations'].values()]
    def peak(k):
        return max((d[k] for d in rows if k in d),default=None)
    return dict(slots=len(runs),moved=sum(r['moved'] for r in runs),confirmed=sum(r['confirmed'] for r in runs),
                completed=sum(r['returned'] for r in runs),passed=all(r['passed'] for r in runs),
                support_steps=sum(r['support']['steps'] for r in runs),closures=sum(r['closures'] for r in runs),
                shots=len(rows),replayed=sum(d['replay'] for d in rows),
                timely=sum(d['ms']<=200. for d in rows),under_100=sum(d['ms']<=100. for d in rows),
                accurate=sum(d.get('accurate',False) for d in rows),
                maxima={k:peak(k) for k in ('ms','reader_ms','row0_mm','setback_mm','actual_mm',
                                            'tip_mm','visual_mm','encoder_mm')},
                new_families=0,closed_development=True,cut_authority=False,qualification=False)


def score(experiment,pin):
    batch = verify(experiment,pin)
    out = experiment.OUT/'audit'
    with (patch.dict(shutter.VIEWS,work=window.VIEW),patch.dict(host.packet.VIEWS,work=window.VIEW),
          eye.channel(archive.constants()) as camera):
        grades = {k:audit(experiment.OUT/k,batch,camera) for k in SLOTS}
    stats = summarize(grades)
    verify(experiment,pin)
    out.mkdir(exist_ok=False)
    emit(out/'scores.json',grades)
    emit(out/'summary.json',dict(stats,scores=sha(out/'scores.json'),lock=pin,
                                 start=sha(experiment.OUT/'registration.json'),audit=sha(Path(__file__))))
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock',required=True)
    args = parser.parse_args()
    score(live,args.lock)
