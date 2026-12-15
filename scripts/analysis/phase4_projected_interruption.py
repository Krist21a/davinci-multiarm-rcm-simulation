"""Account for a stopped blind acquisition. No prediction, unzipping, scoring or recovery."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ID = 'phase4_projected_qualification_v1'
HOME = ROOT/'validation/task'/ID
SCHEDULE = '86ae8baaf7d003fef9f98a3f24f84e97b974e6f4d25999ed93b5e9b814d2bf80'
MODEL = '2a2e756cf07046efa81419b5f8bf56b39d9864c6ca82c24c3b9baf440f59c7cb'
TERMINAL = '3692cacd3ac09c221904f5dcb1d4b8dd1033b350c61cac9a3ca6698ea6fc0d2f'


def check(ok):
    if not ok:
        raise ValueError('inconsistent interrupted collection')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def account(base):
    plan = HOME/'schedule.json'
    schedule = read(plan)
    check(sha(plan) == SCHEDULE and all(sha(ROOT/k) == v for k,v in schedule['sources'].items()))
    rows = schedule['groups']['qualification']
    root = base/ID/'qualification'
    run = base/'phase4_projected_run_v1'
    events = [json.loads(s) for s in (run/'events.jsonl').read_text().splitlines()]
    stop = events[-1]
    check(stop == dict(time_ns=1797337887427079100,part='qualification',action='acquire',
                       phase='error',code=1) and not any(e['part'] == 'qualification' and
                       e['action'] in ('predict','audit','gate') for e in events))
    log = run/'qualification-acquire.log'
    check(sha(log) == 'c98a3f3eb3610da8fcbe12ee66fce13d2e480be3df97b6d2ecdce79452e41dba'
          and sha(run/'events.jsonl') == 'c6825392a229f88cd163018c00e4b85df7063866e4311c9b55bc3ec6dbf3c8cc')
    check(len(rows) == 300 and {p.name for p in root.iterdir()} ==
          {'start.json'}|{f'family_{i:03d}' for i in range(139)})
    start = root/'start.json'
    check(read(start) == dict(schedule=SCHEDULE,model=MODEL,part='qualification'))
    previous = sha(start)
    seen,episodes,pairs,total = set(),0,0,0
    for i,row in enumerate(rows[:138]):
        folder = root/f'family_{i:03d}'
        receipt = folder/'acquired.json'
        record = read(receipt)
        size = len(row['jobs'])
        check(record['name'] == folder.name and record['schedule'] == SCHEDULE and row['family'] == i
              and record['previous'] == previous and size in (4,8) and len(record['frames']) == size*10
              and {n.split('/')[0] for n in record['frames']} == set(row['jobs']))
        for pin in record['frames'].values():
            check(len(pin) == 64 and len(bytes.fromhex(pin)) == 32 and pin not in seen)
            seen.add(pin)
        for kind in ('camera','mechanical'):
            path = folder/(kind+'.zip')
            check(sha(path) == record[kind])
            total += path.stat().st_size
        previous = sha(receipt)
        episodes += size
        pairs += size == 8
    check(previous == TERMINAL and (episodes,pairs,len(seen)) == (744,48,7440))
    staging = root/'family_138'/'staging'
    check(not (staging.parent/'acquired.json').exists())
    registration = read(staging/'registration.json')
    states = read(staging/'outcomes.json')
    check(registration['schedule_sha256'] == SCHEDULE and registration['family'] == 138
          and registration['probes'] == rows[138]['jobs'] and
          states == {f'probe_{i}_0':('completed' if i < 2 else 'infrastructure_error') for i in range(4)})
    return dict(status='INCONCLUSIVE',reason='Acquisition stopped on two infrastructure errors. '
                'An array allocation of 18.8 MiB failed and another worker reported an invalid state.',
                schedule=SCHEDULE,model=MODEL,start=sha(start),terminal=previous,
                events=sha(run/'events.jsonl'),stop=stop,log=sha(log),accounting=sha(Path(__file__)),
                planned=dict(families=300,paired=100,episodes=1600,images=16000),
                sealed=dict(families=138,paired=pairs,episodes=episodes,images=len(seen),
                            archives=276,bytes=total),
                partial=dict(family=138,registration=sha(staging/'registration.json'),
                             outcomes=sha(staging/'outcomes.json'),states=states,counted=0),
                unattempted=161,predicted=False,scored=False,qualified=False,
                online=False,retry=False,motion_authority=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    args = parser.parse_args()
    result = account(args.data_root)
    target = HOME/'interruption.json'
    if not target.exists():
        with target.open('x',encoding='utf8',newline='\n') as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write('\n')
    check(read(target) == result)
    print(sha(target),result['status'],result['sealed'])
