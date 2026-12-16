"""First-stage optical equivalence on every sealed shutter, including host timeouts."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_first_stage_audit as audit
import run_phase4_first_stage as trial
from run_phase4_first_stage import ROOT,HOME,check,read,sha,emit,SLOTS,near
import phase4_first_once as fast

ID = 'phase4_first_once_v1'
OUT = trial.DATA/ID
SOURCE = HOME/trial.ID


def design(pin):
    report = read(SOURCE/'audit/summary.json')
    check(sha(SOURCE/'audit/summary.json')==pin and report['lock']==sha(SOURCE/'lock.json')
          and report['audit']==sha(Path(audit.__file__)) and report['scores']==sha(SOURCE/'audit/scores.json')
          and not report['closures'],'changed closed trial')
    audit.verify(trial,report['lock'])
    record = read(SOURCE/'audit/scores.json')
    names = {s:list(record[s]['observations']) for s in SLOTS}
    check(all(names[s]==list(near.ORDER[:len(names[s])]) for s in SLOTS),'changed order')
    paths = [Path(__file__),SOURCE/'audit/summary.json',SOURCE/'audit/scores.json',SOURCE/'lock.json',
             *[Path(m.__file__) for m in (trial,audit,near,fast,fast.original,fast.once,fast.work,
                  fast.window,fast.window.overlap,fast.stage,fast.stage.contour.original,*fast.DATUM)]]
    return dict(id=ID,prior=pin,lock=report['lock'],frames=names,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                method='One isolated call per reader and shutter. Alternate evaluation order. Share only '
                       'within the read-only invocation and overlap digest computation. Compare full results '
                       'against both the archived camera and the contemporaneous control. Use the new output '
                       'with each original clock to reproduce all decisions and refusals. Refusals stay '
                       'terminal. Reject a repeated image, then reject the next different image until reset.',
                gates='Every shutter, pixel hash and control outcome must match, including the original '
                      'first-stage refusal. All new isolated calls within 200 ms. Require lower paired '
                      'median near reader time. No host timing claim, no motion or new mechanical families.',
                authority=False,online=False)


def load(folder,key,log):
    path = folder/(key+'.npz')
    check(sha(path)==log['captures'][key]['sha256'],'changed pixels')
    with np.load(path,allow_pickle=False) as z,patch.dict(audit.host.packet.VIEWS,work=audit.window.VIEW):
        check(z.files==['rgb','depth','valid'],'not an image')
        return audit.host.packet.packet('work',tuple(z[k] for k in z.files))


def replay(stream,key,row,call):
    try:
        item = stream.observe(key,row['stamp'],row['q'],row['digest'],call)
        check(item==row['decision'],'changed decision')
        command = stream.consume(row['stamp'],row['q'],True,row['ms'])
    except ValueError as exc:
        return not row['consumed'] and str(exc)==row['refusal'] and stream.pending is None
    return row['consumed'] and ((command is None and key not in near.MOVES) or
                               (key in near.MOVES and np.array_equal(command,item['goal_q'])))


def summarize(report,plan):
    check(list(report)==SLOTS and all(list(rows)==plan['frames'][slot] for slot,rows in report.items()),
          'missing camera calls')
    all_rows = [v for rows in report.values() for v in rows.values()]
    selected = [r for rows in report.values() for k,r in rows.items() if k in near.CLOSE]
    check(len({r['digest'] for r in all_rows})==len(all_rows) and selected,'missing or duplicate image')
    slow,quick = [float(np.median([r[k] for r in selected])) for k in ('original_ms','shared_ms')]
    valid = [r for r in all_rows if r['identical'] and r['same_decision'] and 0.<=r['shared_ms']<=200.
             and 0.<=r['original_ms']<=200.]
    return dict(shots=len(all_rows),matched=len(valid),near=len(selected),original_median_ms=slow,
                shared_median_ms=quick,shared_max_ms=max(r['shared_ms'] for r in all_rows),
                refused=sum(not r['consumed'] for r in all_rows),authority=False,online=False,
                passed=len(all_rows)==len(valid) and quick<slow)


def run(pin):
    plan = design(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    model,limits,_ = audit.reach.constants()
    station = read(SOURCE/'registration.json')['station']
    with audit.eye.channel(audit.archive.constants()) as old,fast.channel(audit.archive.constants()) as new:
        index = 0
        for slot in SLOTS:
            log = read(trial.OUT/slot/'run.json')
            sequence = near.Sequence(model,limits,station)
            old.reset()
            new.reset()
            rows = records[slot] = {}
            for key in plan['frames'][slot]:
                row = log['observations'][key]
                arrays = load(trial.OUT/slot,key,log)
                token = audit.optics.fingerprint(arrays)
                check(token==row['digest'],'crossed image')
                if index%2:
                    b,a = new.read(arrays),old.read(arrays)
                else:
                    a,b = old.read(arrays),new.read(arrays)
                index += 1
                matched = (a['result']==b['result']==row['call']['result'] and
                           not a['late'] and not b['late'] and b['result']['digest']==token)
                same = replay(sequence,key,row,b) if matched else False
                rows[key] = dict(digest=token,original_ms=a['ms'],shared_ms=b['ms'],identical=matched,
                                 same_decision=same,consumed=row['consumed'],reason=row.get('refusal'))
        new.reset()
        frame0 = load(trial.OUT/slot,'reference',log)
        frame1 = load(trial.OUT/slot,'stage',log)
        check(new.read(frame0)['result']['bound'] and not new.read(frame0)['result']['bound']
              and not new.read(frame1)['result']['bound'],'reused shutter')
        new.reset()
        check(new.read(frame1)['result']['bound'],'failed reset')
    check(design(pin)==plan,'changed dependencies')
    summary = summarize(records,plan)
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(summary,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json'),
                                 duplicate_rejected=True,reset_verified=True))
    print(summary,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--prior',required=True)
    run(cli.parse_args().prior)
