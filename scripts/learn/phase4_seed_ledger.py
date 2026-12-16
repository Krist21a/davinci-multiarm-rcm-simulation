"""Reconcile sealed work-view runs with the public seed inventory, offline only."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import phase4_families as legacy
from phase4_families import ROOT, require

NAMES = ('return_view', 'entry_offset', 'entry_challenge', 'sag_entry', 'sag_transfer', 'sag_hold')
LEDGER = ROOT/'validation/task/phase4_entry_seeds_v1/ledger.json'
PIN = 'db2dcc678ca02c75dbfde0b119dbb43b77c3f520929b4bd82b32016a23d3ffb9'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def evidence(raw):
    """Reproduce the supplement from published receipts and six specific archived runs."""
    result = {}
    for name in NAMES:
        study = 'phase4_'+name+'_v1'
        home = ROOT/'validation/task'/study
        done = read(home/'finish.json')
        rows = []
        for slot, receipt in done.get('slots', done.get('matched')).items():
            folder = raw/study/slot
            if 'matched' in done:
                require(digest(folder/'matched.json') == receipt, 'wrong matched receipt')
                receipt = read(folder/'matched.json')
                require(receipt['name'] == slot, 'wrong matched slot')
            path = folder/'run.json'
            require(digest(path) == receipt['run'], 'wrong run')
            record = read(path)
            if 'matched' in done:
                record = record['return']
            rows.append(dict(slot=slot, seed=record['seed'], run=receipt['run'],
                             exposures=len(record['captures'])))
        result[name] = dict(protocol=digest(ROOT/'config/task'/(study+'.json')),
                            start=digest(home/'start.json'), finish=digest(home/'finish.json'),
                            program=digest(ROOT/'scripts/task'/('run_phase4_'+name+'.py')),
                            n=len(rows), records=rows)
    return result


def reconcile(entries, prior):
    seeds, spans, preloads, files = prior
    spans = list(spans)
    require(list(entries) == list(NAMES), 'missing or reordered study')
    occupied, bases = set(), set()
    for name, entry in entries.items():
        study = 'phase4_'+name+'_v1'
        home = ROOT/'validation/task'/study
        config = 'config/task/'+study+'.json'
        program = 'scripts/task/run_phase4_'+name+'.py'
        plan = read(ROOT/config)
        start, done = read(home/'start.json'), read(home/'finish.json')
        require(entry['protocol'] == files[config] == start['sources'][config] == digest(ROOT/config)
                and plan == start['protocol'] and plan['id'] == study
                and entry['program'] == start['sources'][program] == digest(ROOT/program)
                and entry['start'] == done['start'] == digest(home/'start.json')
                and entry['finish'] == digest(home/'finish.json'), 'unverified history')
        if name == 'sag_hold':
            require(entry == read(home/'seed-use.json'), 'hold certificate differs')
        slots = plan.get('slots', start.get('slots', [plan.get('slot')]))
        receipts = done.get('slots', done.get('matched'))
        n = entry['n']
        require(type(n) is int and n > 0 and len(slots) == n == len(entry['records'])
                and slots == list(receipts) == start.get('slots', slots), 'incomplete slots')
        base = plan.get('seed_base', plan.get('seed'))
        require(type(base) is int and base in seeds and 'n' not in plan, 'unexpected seed schema')
        if 'seed_base' in plan:
            default = (base, base+512)
            require(spans.count(default) == 1, 'ambiguous reservation')
            spans.remove(default)
        else:
            require(n == 1, 'multiple slots for a single seed')
        bases.add(base)
        for i, (slot, row) in enumerate(zip(slots, entry['records'], strict=True)):
            require(row['slot'] == slot and type(row['seed']) is int and row['seed'] == base+i
                    and row['seed'] not in occupied and row['exposures'] == (4 if name == 'return_view' else len(start['keys'])),
                    'missing, reused or unexpected seed')
            if 'slots' in done:
                require(receipts[slot]['run'] == row['run'], 'unverified run')
            occupied.add(row['seed'])
    require(not (occupied-bases) & seeds and all(not any(a <= s < b for s in occupied)
                                                for a, b in spans), 'overlapping reservation')
    for entry in entries.values():
        first = entry['records'][0]['seed']
        spans.append((first, first+entry['n']))
    return seeds | occupied, spans, preloads, files


def shutter_seeds(prior, rows):
    """Resolve the default reservation only for the completed, digest-bound shutter comparison."""
    seeds, spans, preloads, files = prior
    spans = list(spans)
    home = ROOT/'validation/task/phase4_camera_shutter_v1'
    spec = 'config/task/phase4_camera_shutter_v1.json'
    program = 'scripts/task/run_phase4_camera_shutter.py'
    start = read(home/'start.json')
    result = read(home/'summary.json')
    plan = read(ROOT/spec)
    require(digest(home/'summary.json') == 'aa7df41ab9ce4b80ce1ed089fe6a1d7d59fa40d4d57307ecf72fecb6eff46ff1'
            and result['start'] == digest(home/'start.json')
            and result['pairs_sha256'] == digest(home/'pairs.json')
            and start['sources'][spec] == files[spec] == digest(ROOT/spec)
            and start['sources'][program] == digest(ROOT/program)
            and start['protocol'] == plan and 'n' not in plan, 'changed shutter registration')
    base = plan['seed_base']
    n = plan['positions']*2
    default = (base,base+512)
    require(n == result['pairs'] == len(rows) == 40 and result['exposures'] == 2*n
            and base in seeds and spans.count(default) == 1,'incomplete shutter reservation')
    spans.remove(default)
    for i,row in enumerate(rows):
        readings = row['readings']
        require(type(row['seed']) is int and row['seed'] == base+i and row['index'] == i//2
                and row['role'] == ('work','review')[i%2] and row['bytes_equal'] is True
                and set(readings) == {'shutter','mapped'}
                and readings['shutter']['rng'] == readings['mapped']['rng'],
                'missing, changed or reused shutter seed')
    occupied = set(range(base,base+n))
    require(rows == read(home/'pairs.json') and not (occupied-{base}) & seeds
            and all(hi <= base or lo >= base+n for lo,hi in spans),'overlapping shutter reservation')
    return seeds | occupied, spans+[(base,base+n)], preloads, files


def paired_seeds(prior, rows, raw=None):
    """Account for the two P1 triplet streams and the four closed support runs."""
    seeds, spans, preloads, files = prior
    spans = list(spans)
    names = [f'probe_{i}_{j}' for i in range(4) for j in range(2)]

    def verified(study, pin):
        home = ROOT/'validation/task'/study
        spec = 'config/task/'+study+'.json'
        program = 'scripts/task/run_'+study.removesuffix('_v1')+'.py'
        plan = read(ROOT/spec)
        start, summary = read(home/'start.json'), read(home/'summary.json')
        require(digest(home/'summary.json') == pin and summary['lock'] == digest(home/'lock.json')
                and read(home/'lock.json')['start'] == digest(home/'start.json')
                and summary['scores'] == digest(home/'scores.json')
                and start['sources'][program] == digest(ROOT/program)
                and plan == start['protocol'] and plan['id'] == study and files[spec] == digest(ROOT/spec),
                'changed P1 acquisition')
        return start,plan

    triplet = 'b2b8a79fd70f831b2d468d85bef66d4359bdf753a069a1a67fccdc36653dbedf'
    old,photo = verified('phase4_triplet_v1',triplet)
    require(photo['seeds']==[4149700,4149710] and list(old['frames'])==names and all(
        sum(k.startswith('aux/') for k in images)==12 and sum(k.startswith('wide/') for k in images)==5
        for images in old['frames'].values()),'incomplete triplets')
    study = 'phase4_native_support_v1'
    start,plan = verified(study,'286301b044a0ab226c3751394a8f0225f48142b607bc80f56ae89ac29fb136fe')
    receipt = ROOT/'validation/task'/study/'seed-use.json'
    require(digest(receipt)=='83ce8a07a000f0672027d8897f9427c1e283cef713fcdffe8c7c3f576a4f1cb4'
            and plan['prior']==triplet and plan['slots']==list(start['inputs'])==names[::2]
            and start['sources']['config/task/'+study+'.json']==files['config/task/'+study+'.json']
            and rows==read(receipt) and len(rows)==4,'incomplete support runs')
    base = plan['seed_base']
    for i,(slot,row) in enumerate(zip(plan['slots'],rows,strict=True)):
        item = start['inputs'][slot]
        require(row==dict(slot=slot,seed=base+i,run=item['run'],exposures=6)
                and len(item['frames'])==6,'changed support run')
        if raw is not None:
            log = raw/study/slot/'run.json'
            require(digest(log)==row['run'] and read(log)['seed']==row['seed'],'wrong archived seed')
    default = (base,base+512)
    require('n' not in plan and spans.count(default)==1,'ambiguous support reservation')
    spans.remove(default)
    ranges = [(s,s+len(names)) for s in photo['seeds']]+[(base,base+len(rows))]
    occupied = {s for a,b in ranges for s in range(a,b)}
    require(len(occupied)==20 and seeds & occupied=={a for a,_ in ranges}
            and all(not any(a<=s<b for s in occupied) for a,b in spans),'overlapping P1 streams')
    return seeds | occupied, spans+ranges, preloads, files


def inventory(raw=None):
    require(digest(LEDGER) == PIN, 'ledger changed')
    entries = read(LEDGER)
    if raw is not None:
        require(evidence(raw) == entries, 'archived seeds differ')
    records = read(ROOT/'validation/task/phase4_camera_shutter_v1/pairs.json')
    prior = shutter_seeds(reconcile(entries, legacy.inventory()),records)
    return paired_seeds(prior,read(ROOT/'validation/task/phase4_native_support_v1/seed-use.json'),raw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, help='verify the six sets of archived run logs as well')
    seeds, spans, prior, _ = inventory(parser.parse_args().raw)
    print(legacy.validate(legacy.matrix(prior), seeds, spans, prior))
