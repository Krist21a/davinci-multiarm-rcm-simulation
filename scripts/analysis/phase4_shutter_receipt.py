"""Recover the summary for the one sealed shutter comparison, without another exposure."""
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_camera_shutter as bench
from run_phase4_camera_shutter import check,paired

START = 'c3b922442ec271101bd1ef2528a5b6a9f7d5cfce93c705ccb6cc6cfbabb3c4f3'
PAIRS = '07802380d6c6975354010a28404bf5dfd46a5fd3f074c15bfdba7fca81c37b8f'


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def summary(rows):
    metrics = paired.summarize(rows)
    check(metrics['pairs'] == 40 and 'pairs_sha256' not in metrics,'wrong comparison')
    # The original script writes pairs.json only after checking both cleanup flags.
    # Neither the pid nor the in-memory process record survived the summary exception.
    return dict(metrics,start=START,pairs_sha256=PAIRS,
                recovery=dict(source=sha(Path(__file__)),reason='duplicate pairs keyword',
                              cleanup='original post-cleanup write of pairs.json',pid=None,
                              ports_rechecked=[24784,24804],additional_exposures=0))


def recover():
    ledger = bench.supervisor(bench.EVENTS)
    from run_phase4_camera_local import DATA,old,write
    folder = DATA/bench.ID
    check(DATA.drive.upper() == 'F:' and folder.resolve(strict=True) == folder
          and sha(folder/'start.json') == START and sha(folder/'pairs.json') == PAIRS
          and not (folder/'summary.json').exists()
          and read(folder/'start.json') == dict(bench.registration(),supervisor=ledger)
          and list(old.PORTS) == [24784,24804] and not any(old.fixture.original.lane.listening(p)
                                                         for p in old.PORTS),'unverified comparison')
    rows = read(folder/'pairs.json')
    check(rows == [read(folder/f'{role}_{i}.json') for i in range(paired.COUNT)
                   for role in ('work','review')],'changed individual reports')
    result = summary(rows)
    write(folder/'summary.json',result)
    print('recovered',sha(folder/'summary.json'),result['passed'])


if __name__ == '__main__':
    recover()
