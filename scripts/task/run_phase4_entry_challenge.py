"""Fresh, preprogrammed, closed WORK poses after the failed blade entry study."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_entry_offset as original
from run_phase4_entry_offset import DATA, ROOT, check, pilot, read, sha

ID = 'phase4_entry_challenge_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b55a1917486d5fa18b37c3d0c00758480c7b342dccac889b6387000cdacac001'
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
HOME = ROOT/'validation/task'/ID
DIRECTION = HOME.parent/'phase4_entry_direction_v1'
PARENT = original.HOME
SLOTS = ['view_2','view_3','view_4','view_5']
KEYS = [f'{i:03d}_work' for i in range(8)]
PARENT_REGISTER = original.registration


def plan():
    check(sha(SPEC)==PIN,'entry challenge changed')
    return read(SPEC)


def registration():
    protocol = plan()
    start,batch = PARENT_REGISTER()
    previous = DIRECTION/'orientation/summary.json'
    old = PARENT/'reach/summary.json'
    check(protocol['id']==ID and protocol['slots']==SLOTS and len(protocol['poses'])==len(KEYS)
          and sha(previous)==protocol['direction'] and read(previous)['passed']
          and sha(old)==protocol['entry']==read(previous)['prior'] and not read(old)['passed']
          and start['protocol']['reference']==protocol['reference']
          and [batch['probes'][s]['band'] for s in SLOTS]==[.0005,.0001,.0015,None],
          'wrong predecessor or schedule')
    sources = dict(start['sources'])
    for path in [previous,old,Path(__file__),SPEC,DIRECTION/'optical/start.json',
                 PARENT/'optical-recovery/start.json']:
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
    for folder in (DIRECTION/'optical',PARENT/'optical-recovery'):
        check(sha(folder/'start.json')==read(folder/'lock.json')['start'],'unverified predecessor')
        sources.update(read(folder/'start.json')['sources'])
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'prior source drift')
    return dict(protocol=protocol,sources=sources,slots=SLOTS,keys=KEYS,ports=list(original.PORTS)),batch


@contextmanager
def layout():
    with patch.multiple(original,SPEC=SPEC,OUT=OUT,STAGE=STAGE,SLOTS=SLOTS,KEYS=KEYS,POSES=plan()['poses']):
        yield


def run(args):
    result = registration()
    with layout(),patch.object(original,'registration',return_value=result):
        original.run(args)


if __name__=='__main__':
    run(pilot.parser().parse_args())
