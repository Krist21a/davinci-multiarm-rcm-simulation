"""Direct fixed-pitch camera on the existing closed bilateral settling fixture."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_pipeline_work as previous
from run_phase4_pipeline_work import ROOT,DATA,read,sha,check,host,shutter
import phase4_work_window as window
import verify_phase4_window_camera as build
from verify_phase4_window_camera import ID,SPEC,PIN,SIZE,BUILD,local

BINARY = '7665b91df5955834dee3f19397d208d50c9cfb8895e94082ef22a4c86f36cbfd'
HOME = ROOT/'validation/task'/ID
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
WINDOW = HOME.parent/'phase4_work_window_v1'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['paired_control'] == previous.ID
          and sha(previous.SPEC) == cfg['baseline_protocol'] and list(SIZE) == cfg['work_size']
          and window.SHAPE == SIZE[::-1] and abs(cfg['angle_rad']-window.ANGLE) < 1.e-12,
          'different physical window')
    module = build.verify(BINARY)
    start,batch = previous.registration(cfg['shutter'])
    baseline = previous.HOME/'audit/summary.json'
    old = read(baseline)
    replay = read(WINDOW/'summary.json')
    check(start == read(previous.HOME/'start.json') and cfg['previous'] == sha(baseline)
          and old['scores'] == sha(baseline.with_name('scores.json')) and not old['passed']
          and read(previous.HOME/'finish.json')['start'] == sha(previous.HOME/'start.json')
          and replay['passed'] and replay['matched'] == 68 and cfg['replay'] == sha(WINDOW/'summary.json')
          and replay['scores'] == sha(WINDOW/'scores.json') and replay['lock'] == sha(WINDOW/'lock.json')
          and sha(WINDOW/'start.json') == read(WINDOW/'lock.json')['start'],'unverified baseline')
    changed = {'id','paired_control','previous','baseline_protocol','scope','optics','method','equivalence'}
    check(all(cfg[k] == v for k,v in start['protocol'].items() if k not in changed),'changed passive schedule')
    files = [Path(__file__),SPEC,Path(previous.__file__),previous.SPEC,baseline,baseline.with_name('scores.json'),
             previous.HOME/'start.json',previous.HOME/'finish.json',previous.HOME/'shadow-lock.json',
             *[WINDOW/(k+'.json') for k in ('start','scores','lock','summary')]]
    for pins in (read(WINDOW/'start.json')['sources'],read(BUILD/'start.json')['sources'],
                 {f.relative_to(ROOT).as_posix():sha(f) for f in files}):
        check(all(start['sources'].get(k,v) == v == sha(ROOT/k) for k,v in pins.items()),'different sources')
        start['sources'].update(pins)
    start.update(protocol=cfg,module=module,window_transport=BINARY)
    return start,batch


class Noise:
    """Draw once for the same canonical rays, including the same discarded outside positions."""
    def __init__(self,rng):
        self.rng = rng
        self.used = False

    def standard_normal(self,shape,dtype):
        check(not self.used and shape == window.SHAPE and dtype is np.float32,'wrong window noise draw')
        self.used = True
        return self.rng.standard_normal(window.FULL,dtype=dtype)[window.REGION].copy()


def verify(registered,pin):
    from run_phase4_mapped_work import guard
    with patch.multiple(guard,OUT=OUT,registration=lambda:registered):
        lock = guard.verify(sha(OUT/'finish.json'))
    check(sha(OUT/'shadow-lock.json') == pin and lock == read(OUT/'shadow-lock.json'),'shadow lock changed')
    with patch.dict(shutter.VIEWS,work=window.VIEW):
        for slot in guard.SLOTS:
            folder = OUT/slot
            log = read(folder/'run.json')
            for serial,key in enumerate(guard.KEYS,1):
                row = read(folder/'shadow'/(key+'.json'))
                meta = log['captures'][key]
                lens = row['shutter']
                shutter.validate(lens,lens['sensor'],meta['stamp'],serial,'work')
                host.validate_clock(row['host_ns'],row['timing'])
                check(row['stamp'] == row['finished_stamp'] == lens['stamp'] and row['slot'] == slot
                      and row['key'] == key and abs(meta['focal']-window.FOCAL) < 1.e-8,'unbound frame')
    return lock


def run(args):
    registered = registration()
    from run_phase4_mapped_work import guard,base,native,camera

    class Capture(guard.Capture):
        def __call__(self,t,log,role,rng,spec):
            check(role == 'work' and tuple(spec['views'][role]) == (1920,1440,36),'changed old optics')
            noise = Noise(rng)
            current = dict(spec,views=dict(spec['views'],work=window.VIEW))
            key = super().__call__(t,log,role,noise,current)
            check(noise.used,'unused noise')
            return key

    def channel(sim):
        return shutter.channel(sim,BUILD/local.DLL,registered[0]['module'])

    options = base.pilot.parser().parse_args(args)
    check(options.out.resolve() == OUT and options.stage_dir.resolve() == STAGE
          and not OUT.exists() and not STAGE.exists(),'occupied or incorrect destination')
    with (patch.multiple(guard,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,HOME=HOME,Capture=Capture,
                         registration=lambda:registered),
          patch.object(native.pipe,'channel',channel),patch.object(camera,'exposure',host.exposure),
          patch.object(camera.fast,'overlap',window),patch.dict(camera.packet.VIEWS,work=window.VIEW),
          patch.object(local,'SIZES',(SIZE,)),patch.object(shutter,'LUA',build.LUA),
          patch.dict(shutter.VIEWS,work=window.VIEW)):
        guard.run(options)
    pin = sha(OUT/'shadow-lock.json')
    verify(registered,pin)
    print('sealed direct window',pin,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--check',action='store_true')
    opts,more = parser.parse_known_args()
    if opts.check:
        print('checked',registration()[0]['module'])
    else:
        run(more)
