"""Compare unmarked sheet masks with physical shape changes, only after sealing image estimates."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import run_phase4_support_crossover_v1 as exp
import phase4_support_crossover_audit as audit
import phase4_sheet_projection as eye
from phase4_parallax_screen import lock
from run_phase4_support_crossover_v1 import ROOT,HOME,DATA,read,emit,check,sha,SLOTS
from phase4_support_crossover import HD_KEYS,KEYS

ID = 'phase4_sheet_projection_v1'
OUT = DATA/ID
VIEWS = dict(hd=('second_park',*HD_KEYS),wide=KEYS)


def plan():
    check(sha(exp.SPEC)==exp.PIN and len(VIEWS['hd'])==6 and len(VIEWS['wide'])==5,'changed shutters')
    paths = [Path(__file__),exp.SPEC]+[Path(m.__file__) for m in (eye,audit,exp,exp.live)]
    paths += [ROOT/'scripts/vision'/(n+'.py') for n in
              ('phase4_open_visible_entry','phase4_plain_read','phase4_narrow_observer')]
    return dict(id=ID,source=exp.ID,slots=list(SLOTS),views={k:list(v) for k,v in VIEWS.items()},
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Independent appearance check on existing crossover images. Supply only RGB-D packets '
               'in chronological order. Compare native sheet face and wall occupancy, ignoring the '
               'union of metal plus three pixels and invalid sheet depth. Project onto the binary '
               'home-to-inward chord. Require static difference below one quarter of changed '
               'pixels. No supplied side, actuator amount, tissue truth, controller output or offsets. '
               'On ticks 374 and 382 compare the two views separately and their agreement with '
               'actual return of the whole material width at rows 4 through 7, normalized to '
               'the width change from 354 to 366. Use the original strict quarter bins. Score '
               'the HD-only 383 confirmation separately. Require all eight decisions, correct '
               'stages, continuous errors below 0.25, no premature return, and rejection of '
               'stationary-anchor and missing-sheet-depth controls. No motion or grip inference.')


def observe(folder,files,view):
    buf = BytesIO()
    data = {}
    images = []
    for i,key in enumerate(VIEWS[view]):
        if view=='wide':
            pixels = audit.replay.load(folder,files,key)
        else:
            channel = audit.independent.audit.replay
            with patch.dict(channel.old.host.packet.VIEWS,work=channel.old.window.VIEW):
                pixels = channel.old.frame(folder,key,files[folder.name+'/'+key+'.npz'])
        images.append(eye.fingerprint(pixels))
        for name,array in zip(('rgb','depth','valid'),pixels,strict=True):
            data[f'{name}_{i}'] = array
    np.savez(buf,**data)
    proc = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                          input=buf.getvalue(),capture_output=True,timeout=90)
    check(proc.returncode==0,proc.stderr[-900:].decode(errors='replace'))
    answer = json.loads(proc.stdout)
    check(answer['images']==images and len(answer['observations'])==len(images)-3,'unbound readings')
    return answer


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'repeat analysis')
    pin = sha(exp.OUT/'lock.json')
    files = read(exp.OUT/'lock.json')
    rows = {k:{v:observe(exp.OUT/k,files,v) for v in VIEWS} for k in SLOTS}
    check(sha(exp.OUT/'lock.json')==pin and spec==plan(),'changed history')
    emit(OUT/'predictions.json',dict(physical=pin,rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(k,views,row):
    f = row['field']
    check(row['verified'] and audit.identical(f['crossover']),'mismatched material history')
    d = read(exp.OUT/k/'run.json')
    for name,keys in VIEWS.items():
        check(views[name]['images']==[d[key]['digest'] for key in keys],'unpaired shutters')
    samples = f['material']
    check([p['tick'] for p in samples]==[354,366,374,382,383],'changed sampling')
    peak = samples[1]['span']['mm']
    check(peak>.12 and samples[1]['span']['mad']<=.15,'missing mechanical response')
    readings = []
    for i,p in enumerate(samples[2:]):
        q = p['span']
        fraction = 1.-q['mm']/peak
        check(q['mad']<=.15 and eye.stage(fraction)!=eye.UNKNOWN,'ambiguous material stage')
        readings.append(dict(tick=p['tick'],peak_mm=peak,residual_mm=q['mm'],fraction=fraction,
                             observations={v:views[v]['observations'][i] for v in VIEWS if i<2 or v=='hd'}))
    return readings


def evaluate(samples,views):
    correct = premature = missing = within = 0
    errors = []
    for r in samples:
        labels = [r['observations'][v] for v in views]
        truth = eye.stage(r['fraction'])
        state = labels[0]['state']
        if any(v['state']!=state for v in labels):
            state = eye.UNKNOWN
        if state==eye.UNKNOWN:
            missing += 1
            continue
        error = max(abs(v['fraction']-r['fraction']) for v in labels)
        errors.append(error)
        correct += int(truth==state)
        premature += int(state=='returned' and truth!='returned')
        within += int(error<.25)
    return dict(n=len(samples),correct=correct,missing=missing,premature=premature,within=within,
                max_error=max(errors,default=None),retain=correct==within==len(samples) and not premature)


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing histories')
    shared,held = [],[]
    for path in rows.values():
        check([r['tick'] for r in path]==[374,382,383],'unexpected frame order')
        for i,r in enumerate(path):
            check(r['fraction']==1.-r['residual_mm']/r['peak_mm'] and
                  list(r['observations'])==(list(VIEWS) if i<2 else ['hd']),'wrong material or layout')
            for v in r['observations'].values():
                n = v['pixels']
                fraction = v['home_votes']/n if n>4*v['noise'] else None
                check(v['missing']==4 and v['stationary']==1 and v['state']==eye.stage(v['fraction'])
                      and (v['fraction'] is None or v['fraction']==fraction)
                      and 0<=v['home_votes']<=n,'changed projection or control')
        shared.extend(path[:2])
        held.append(path[2])
    return dict(views={k:evaluate(shared,[k]) for k in VIEWS},agreement=evaluate(shared,list(VIEWS)),
                held=evaluate(held,['hd']),missing_controls=80,stationary_controls=20,
                new_trials=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and not (OUT/'scores.json').exists(),'unsealed predictions')
    src = HOME/exp.ID
    predictions = read(OUT/'predictions.json')
    s = read(src/'field/summary.json')
    check(s['physical']==predictions['physical']==sha(exp.OUT/'lock.json')==sha(src/'lock.json') and
          s['scores']==sha(src/'field/scores.json') and sha(src/'field/summary.json')==
          sha(exp.OUT/'field/summary.json') and read(exp.OUT/'lock.json')==exp.seal(),'changed primary history')
    records = read(src/'field/scores.json')
    rows = {k:assess(k,predictions['rows'][k],records[k]) for k in SLOTS}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json'),
                                parent=sha(src/'field/summary.json'),physical=s['physical']))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --register, --predict or --score LOCK')
        score(sys.argv[2])
