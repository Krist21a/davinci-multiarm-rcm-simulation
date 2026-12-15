"""New noisy WORK draws at the registered passive stations. Never feed draws back to the task."""
from pathlib import Path
import sys
from unittest.mock import patch

import run_phase4_mapped_work as mapped
from run_phase4_mapped_work import ROOT,DATA,SLOTS,KEYS,base,camera,check,read,sha

sys.path.insert(0,str(ROOT/'scripts/data'))
import phase4_work_draws as storage
import phase4_entry_trend_replay as trend

ID = 'phase4_noise_work_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'dc74d44d24bbfe598263ae6f04602fc55d973749002ff139a3ae8c531895ce8d'
OUT = DATA/ID
HOME = ROOT/'validation/task'/ID
STAGE = DATA/(ID+'_stage')
COUNT = 16
SEED = 4149600
CONTROL = mapped.HOME/'audit'


def seeds(slot):
    return [SEED+2*i+SLOTS.index(slot) for i in range(COUNT)]


def registration():
    cfg = read(SPEC)
    start,batch = mapped.registration()
    earlier = read(CONTROL/'summary.json')
    parent = read(trend.HOME/'summary.json')
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['paired_control'] == mapped.ID
          and sha(CONTROL/'summary.json') == cfg['previous'] and earlier['scores'] == sha(CONTROL/'scores.json')
          and earlier['start'] == sha(CONTROL/'start.json') and earlier['comparison']['passed']
          and earlier['settled'] and not earlier['passed'] and start == read(mapped.HOME/'start.json')
          and sha(trend.SPEC) == cfg['trend_plan'] == trend.PIN
          and sha(trend.HOME/'summary.json') == cfg['trend'] and parent['geometric']
          and not parent['passed'] and parent['lock'] == sha(trend.HOME/'lock.json')
          and cfg['draws'] == COUNT and cfg['seed_base'] == SEED and cfg['horizons'] == [15,21,31],
          'unverified noise study')
    allowed = {'id','previous','paired_control','seed_base','scope','method','equivalence','optics',
               'comparison','decision'}
    check(all(cfg[k] == v for k,v in start['protocol'].items() if k not in allowed),'mechanics changed')
    for path in (Path(__file__),SPEC,Path(storage.__file__),Path(storage.native.__file__),
                 Path(trend.__file__),Path(trend.vision.__file__),Path(trend.pose.__file__),
                 trend.HOME/'summary.json',trend.HOME/'lock.json',trend.SPEC,
                 mapped.HOME/'start.json',mapped.HOME/'finish.json',mapped.HOME/'shadow-lock.json',
                 CONTROL/'start.json',CONTROL/'scores.json',CONTROL/'summary.json',
                 ROOT/'scripts/analysis/phase4_mapped_work.py'):
        start['sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    start.update(protocol=cfg,seeds={s:seeds(s) for s in SLOTS})
    check(all(sha(ROOT/k) == v for k,v in start['sources'].items()),'changed camera or forecast')
    return start,batch


def primary(folder,key,log):
    return camera.cross.readers.seq.frame(folder,key,log['captures'])


class Capture(mapped.Capture):
    def __init__(self,*args):
        super().__init__(*args)
        self.plans = {s:storage.Plan(seeds(s),KEYS) for s in SLOTS}

    def __call__(self,t,log,role,rng,spec):
        w = t.w
        slot = w.args.challenge
        reader = w.receiver
        raw = []
        original = reader.fetch
        def fetch(*args):
            check(not raw,'repeat exposure')
            data = original(*args)
            raw.append(data)
            return data
        with patch.object(reader,'fetch',fetch):
            key = super().__call__(t,log,role,rng,spec)
        folder = OUT/slot
        check(len(raw) == 1 and log['seed'] == seeds(slot)[0]
              and base.fixture.capacity() > 160.,'unavailable raw shutter or insufficient space')
        path = folder/'draws'/key
        path.parent.mkdir(exist_ok=True)
        rows = self.plans[slot].save(path,key,primary(folder,key,log),raw.pop(),
                                     camera.packet.sensor_arrays,camera.entry.pixel_digest)
        check(w.sim.getSimulationTime() == log['captures'][key]['stamp'],'clock advanced in storage')
        log.setdefault('draws',{})[key] = rows
        return key


def validate(folder,log,slot):
    check(log['seed'] == seeds(slot)[0] and list(log['draws']) == KEYS,'wrong noise sequence')
    ids = set()
    for key in KEYS:
        records = log['draws'][key]
        check([r['draw'] for r in records] == list(range(COUNT)) and
              records[0]['pixels'] == read(folder/'shadow'/(key+'.json'))['photo']['digest'],
              'missing or wrong primary')
        files = folder/'draws'/key
        check(sorted(p.name for p in files.iterdir()) == [f'{i:02d}.xor' for i in range(1,COUNT)],
              'extra or missing residual')
        for r in records:
            check(len(r['pixels']) == 64 and r['pixels'] not in ids,'repeated noise sample')
            ids.add(r['pixels'])
            if r['draw']:
                file = files/('%02d.xor'%r['draw'])
                check(file.stat().st_size == r['size'] and sha(file) == r['delta'],'changed residual')
    return ids


def layout(registered):
    return patch.multiple(mapped,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,HOME=HOME,
                          registration=lambda:registered,Capture=Capture)


def verify(pin):
    with layout(registration()):
        lock = mapped.verify(pin)
    ids = set()
    for slot in SLOTS:
        ids.update(validate(OUT/slot,read(OUT/slot/'run.json'),slot))
    check(len(ids) == COUNT*len(SLOTS)*len(KEYS),'reused draw')
    return lock


def run(args):
    with layout(registration()):
        mapped.run(args)
    check(verify(sha(OUT/'finish.json')) == read(OUT/'shadow-lock.json'),'unsealed draws')
    print('verified noise',sha(OUT/'shadow-lock.json'),flush=True)


if __name__ == '__main__':
    run(base.pilot.parser().parse_args())
