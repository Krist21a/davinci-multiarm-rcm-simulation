"""Verify the completed cohort, including the distinct v3 terminal-event format."""
import argparse
import json
from pathlib import Path

import phase4_projected_reconcile as original
from phase4_projected_reconcile import check,read,sha,batch,development,CALIBRATION,TRAIN
import run_phase4_projected_cohort as driver
import phase4_projected_cohort as study

PIN = '191db84e3564658c2eefd3999449b47c21683d6a70c12f9ee5c5373fe90f976b'
RECEIPT = '7bb0c018b69848130852dab1ab42e8c568dd2f8628a6621831b3606e4abadd31'
HOME = study.HOME
PART = study.PART


def offline():
    driver.verify(PIN)
    result = read(HOME/'summary.json')
    lock = read(HOME/'lock.json')
    audit = read(HOME/'audit.json')
    check(sha(HOME/'summary.json') == RECEIPT and result['schedule'] == audit['schedule'] == PIN
          and sha(HOME/'audit.json') == result['scoring']
          and sha(HOME/'lock.json') == audit['lock'] == result['predictions']
          and audit['part'] == result['stage'] == PART and batch.gate(result,PART,PIN)
          and all(audit[k] == result[k] for k in ('mechanical','physical_coverage','counts')),
          'unbound cohort summary')
    cfg = read(CALIBRATION)
    check((sha(development.PLAN),sha(TRAIN),sha(CALIBRATION)) == original.PINS
          and cfg['models'] == read(TRAIN)['models'] and result['model'] == original.PINS[-1]
          and cfg['selection'] == result['selection'] and result['guide_order'] == original.pilot.BANDS,
          'changed classifier')
    design = read(driver.PLAN)['groups'][PART]
    keys = [f'family_{i:03d}' for i in range(300)]
    check(list(lock['files']) == list(audit['files']) == list(audit['min_node_separation_mm']) == keys
          and audit['pairs'] == [100]*4,'incomplete coverage')
    expected = {f"{name}/{key}":(i,job['band'],len(g['jobs']) == 8)
                for i,(name,g) in enumerate(zip(keys,design,strict=True)) for key,job in g['jobs'].items()}
    cases = result['cases']
    check(len(cases) == len(expected) == 1600 and
          {x['key']:(x['family'],result['guide_order'][x['band']],x['matched']) for x in cases} == expected
          and all(c['calls'] == 5 and c['history'] and 0. <= c['worst_ms'] <= 200. for c in cases),
          'missing episode, unsupported history or late review')
    for j in range(4):
        report = original.pilot.previous.scoring.band_result(cases,j)
        check(report == result['bands'][j] and report['passed'] and report['conditional_upper_95'] <= .01,
              'different band decision')
    return result


def verify_events(events):
    expected = [(task,phase) for task in ('verify','acquire','predict','audit')
                for phase in ('started','finished')]+[('gate','finished')]
    check([(e['action'],e['phase']) for e in events] == expected
          and all(e['part'] == PART for e in events)
          and all(a['time_ns'] < b['time_ns'] for a,b in zip(events,events[1:]))
          and all(e['schedule'] == PIN for e in events[1:8:2]) and events[-1]['receipt'] == RECEIPT,
          'no unique complete v3 qualification')


def reconcile(root):
    run = root/driver.RUN
    folder = root/driver.ID/PART
    ledger = run/'events.jsonl'
    check(read(run/'start.json') == dict(schedule=PIN,driver=sha(Path(driver.__file__)),concurrency=2),
          'wrong supervisor')
    events = ledger.read_bytes()
    verify_events([json.loads(line) for line in events.splitlines()])
    result = offline()
    check(sha(folder/'summary.json') == RECEIPT,'different live receipt')
    cases,checked = original.rebuild(folder,read(driver.PLAN),result)
    decision = study.earlier.decision(cases,read(CALIBRATION)['selection'],result['physical_coverage'])
    check(all(result[k] == v for k,v in decision.items()) and ledger.read_bytes() == events
          and sha(folder/'summary.json') == RECEIPT,'reconstruction differs')
    return dict(schedule=PIN,receipt=RECEIPT,supervisor=sha(ledger),rebuild=sha(Path(original.__file__)),
                verifier=sha(Path(__file__)),families=len(result['group_bytes']),episodes=len(cases),
                reviews=sum(c['calls'] for c in decision['cases']),bound_probabilities=checked,
                archives=2*len(result['group_bytes']),status=decision['status'],
                qualification=decision['qualification'],online=False,motion_authority=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    print(json.dumps(reconcile(parser.parse_args().root),allow_nan=False,indent=2))
