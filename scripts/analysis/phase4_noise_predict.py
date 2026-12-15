"""One frozen visual stream per draw, no mechanical records or cross-draw averaging."""
import argparse
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_noise_work as live
from run_phase4_noise_work import (camera,storage,trend,COUNT,SLOTS,KEYS,ROOT,OUT,HOME,SPEC,PIN,
                                   read,sha,check)
from phase4_entry_trend_replay import sag,entry,cross,write

PRED = OUT/'predictions'
NAMES = [f'{s}_{i:02d}.json' for s in SLOTS for i in range(COUNT)]


def inputs(pin):
    lock = read(OUT/'shadow-lock.json')
    start = read(OUT/'start.json')
    done = read(OUT/'finish.json')
    check(sha(OUT/'shadow-lock.json') == pin and sha(SPEC) == PIN and start['protocol'] == read(SPEC)
          and sha(OUT/'start.json') == lock['start'] == done['start']
          and sha(OUT/'finish.json') == lock['capture'] and list(done['slots']) == SLOTS
          and list(lock['files']) == SLOTS and start['seeds'] == {s:live.seeds(s) for s in SLOTS}
          and all(sha(ROOT/k) == v for k,v in start['sources'].items()),'changed collection')
    seen = set()
    for slot in SLOTS:
        folder = OUT/slot
        log = read(folder/'run.json')
        check(sha(folder/'run.json') == done['slots'][slot]['run']
              and list(log['captures']) == list(log['shadow']) == KEYS and lock['files'][slot] == log['shadow']
              and all(sha(folder/'shadow'/(k+'.json')) == v for k,v in log['shadow'].items())
              and all(sha(folder/(k+'.npz')) == v['sha256'] for k,v in log['captures'].items()),
              'wrong shutter records')
        seen.update(live.validate(folder,log,slot))
    check(len(seen) == len(SLOTS)*len(KEYS)*COUNT,'non-unique noisy frames')
    return dict(lock=pin,start=lock['start'],capture=lock['capture'],plan=PIN,
                calibration=sha(cross.check.CAL),predictor=sha(Path(__file__)),frames=len(seen))


def station(slot):
    plan = read(trend.SPEC)
    check(sha(trend.SPEC) == read(SPEC)['trend_plan'] and plan['calibration'] == sha(cross.check.CAL),
          'unregistered optics')
    return read(cross.check.CAL)['stations'][plan['stations'][slot]]


def frames(slot):
    folder = OUT/slot
    log = read(folder/'run.json')
    codec = storage.Plan(live.seeds(slot),KEYS)
    for key in KEYS:
        record = read(folder/'shadow'/(key+'.json'))
        meta = log['captures'][key]
        check(record['slot'] == slot and record['key'] == key and meta['closed']
              and record['finished_stamp'] == record['stamp'] == meta['stamp'],'stale capture')
        items = log['draws'][key]
        anchor = live.primary(folder,key,log)
        packets = codec.read(folder/'draws'/key,key,anchor,items,entry.pixel_digest)
        for i,arrays in enumerate(packets):
            for a in arrays:
                a.flags.writeable = False
            yield key,i,items[i]['pixels'],arrays,record


def bind(row,token,reference):
    timing = row['timing']
    q = np.asarray(reference['joints'])
    photo,base,estimate = [row[k] for k in ('photo','baseline','estimate')]
    check(q.shape == (6,) and np.isfinite(q).all() and len(reference['jaws']) == 2
          and np.allclose(reference['jaws'],0.,atol=1.e-6,rtol=0.)
          and row['jaws'] == reference['jaws'] and row['stamp'] == row['finished_stamp']
          == reference['stamp'] == reference['finished_stamp'] == timing['stamp']
          and token == photo['digest'] == timing['image'] == timing['pixels']
          and token == photo['sha256'] == base['sha256'] == estimate['sha256']
          and all(np.array_equal(q,v['joints']) for v in (row,base,estimate))
          and timing['edge_ms'] == photo['edge']['ms'] and timing['blade_ms'] == photo['blade']['ms']
          and timing['compatible'] == estimate['compatible']
          and timing['signature'] == (cross.pair.signature(photo,estimate) if estimate['compatible'] else None),
          'unbound position or pixels')


def propose(config,axes,history):
    check(len(history) == 3,'incomplete optical history')
    start = perf_counter_ns()
    answer = trend.proposed(config,axes,history)
    elapsed = perf_counter_ns()-start
    return dict(images=[r['photo']['digest'] for r in history],stamps=[r['stamp'] for r in history],
                elapsed_ns=elapsed,**answer)


def infer(slot,reader,config):
    view = station(slot)
    streams = [cross.pair.Stream(config,view,None,None) for _ in range(COUNT)]
    draws = [dict(frames={},forecasts=[]) for _ in range(COUNT)]
    for key,i,token,arrays,primary in frames(slot):
        chain = draws[i]
        if i == 0:
            # The live draw is never replaced by another measurement.
            row = {k:primary[k] for k in trend.INPUT}
            camera.validate_clock(primary['host_ns'],row['timing'])
        else:
            stamp,q = primary['stamp'],np.asarray(primary['joints'])
            row = camera.infer(streams[i],reader,arrays,token,stamp,q)
            row.update(stamp=stamp,finished_stamp=stamp,joints=q.tolist(),jaws=list(primary['jaws']))
        bind(row,token,primary)
        chain['frames'][key] = row
        if len(chain['frames'])%3 == 0:
            chain['forecasts'].append(propose(config,view['rotation'],list(chain['frames'].values())[-3:]))
    for i,chain in enumerate(draws):
        check(list(chain['frames']) == KEYS and len(chain['forecasts']) == 3,'incomplete draw')
        write(PRED/f'{slot}_{i:02d}.json',chain)


def run(pin):
    start = inputs(pin)
    PRED.mkdir(exist_ok=False)
    write(PRED/'start.json',start)
    config = sag.reach.constants()
    with camera.fast.overlap.channel(*entry.archive.constants()) as reader:
        for slot in SLOTS:
            infer(slot,reader,config)
            print('completed',slot,flush=True)
    check(inputs(pin) == start,'inputs changed during inference')
    write(PRED/'lock.json',dict(start=sha(PRED/'start.json'),files={k:sha(PRED/k) for k in NAMES}))
    print('sealed predictions',sha(PRED/'lock.json'),flush=True)


def verify(pin):
    start = read(PRED/'start.json')
    lock = read(PRED/'lock.json')
    check(sha(PRED/'lock.json') == pin and lock['start'] == sha(PRED/'start.json')
          and list(lock['files']) == NAMES and all(sha(PRED/k) == v for k,v in lock['files'].items())
          and inputs(start['lock']) == start,'changed prediction')
    return start


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    run(parser.parse_args().pin)
