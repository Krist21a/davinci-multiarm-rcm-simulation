"""Draft the mechanical development matrix without acquiring or releasing a frame."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BANDS = (.0001, .0005, .0015, None)
BASE = 4150000
SPLITS = ('train', 'calibration', 'train', 'evaluation', 'train', 'evaluation')


def require(value, reason):
    if not value:
        raise ValueError(reason)


def key(value):
    return sha256(('phase4-stock-development-v1/'+str(value)).encode('ascii')).digest()


def inventory():
    """Read public configuration metadata only. Never resolve holdout inputs."""
    seeds, spans, preloads, files = set(), [], set(), {}

    def collect(obj):
        if isinstance(obj, dict):
            base = obj.get('seed_base')
            if type(base) is int:
                n = obj.get('n')
                spans.append((base, base+(n if type(n) is int else 512)))
            for k, v in obj.items():
                if 'seed' in k.lower():
                    for number in v if isinstance(v, list) else [v]:
                        if type(number) is int or isinstance(number, str) and number.isdecimal():
                            seeds.add(int(number))
                    if k in ('rgbd_seed_base', 'fk_seed_base') and type(v) is int:
                        spans.append((v, v+512))
                if k == 'preload_um' and isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v):
                    preloads.add(tuple(v))
                if k == 'preload_um' and isinstance(v, list):
                    for pair in v:
                        if isinstance(pair,list) and len(pair)==2 and all(type(x) is int for x in pair):
                            preloads.add(tuple(pair))
                collect(v)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)

    for home, dirs, names in (ROOT/'config').walk():
        def public(name):
            return all(t not in name.lower() for t in ('holdout', 'confirm'))
        dirs[:] = sorted(d for d in dirs if public(d))
        for name in sorted(names):
            if not public(name) or not name.endswith('.json'):
                continue
            path = home/name
            raw = path.read_bytes()
            files[path.relative_to(ROOT).as_posix()] = sha256(raw).hexdigest()
            collect(json.loads(raw))
    for prefix, split, size in [('learned_perception_v1', 'dev', 3000),
                                ('markerless_stage1_v1', 'D_train', 320),
                                ('markerless_stage1_v1', 'D_cal', 40),
                                ('markerless_stage1_v1', 'D_val', 40)]:
        for i in range(size):
            seeds.add(int.from_bytes(sha256(f'{prefix}/{split}/{i}'.encode()).digest()[:8], 'big'))
    spans.extend([(252000, 256010), (4100000, 4140000)])
    return seeds, spans, preloads, files


def matrix(exclude):
    # Each family has one independent pair of arm displacements. Keep
    # nominal settings >=2 um apart, then audit actual node differences.
    pool = [(a, b) for a in range(166, 200, 2) for b in range(178, 200, 2)
            if (a, b) not in exclude and a != b]
    selected = sorted(pool, key=key)[:96]
    require(len(selected) == 96, 'insufficient unused mechanical inputs')
    jobs = []
    for family, loads in enumerate(selected):
        for band_index, band in enumerate(BANDS):
            order = key(('pair', family, band_index))[0] % 2
            for side in range(2):
                jobs.append(dict(index=len(jobs), family=family, split=SPLITS[family%6],
                                 preload_um=list(loads), band_m=band, seed=BASE+len(jobs),
                                 offset_mm=(.50, .36)[side ^ order]))
    return jobs


def validate(jobs, seeds, spans, exclude):
    fresh = {j['seed'] for j in jobs}
    require(len(jobs) == 768 and fresh == set(range(BASE, BASE+768))
            and not fresh & seeds and all(hi <= BASE or lo >= BASE+768 for lo, hi in spans),
            'incomplete or reused seed range')
    require([j['index'] for j in jobs] == list(range(768)), 'order changed')
    loads, counts = set(), Counter()
    for family in range(96):
        rows = [j for j in jobs if j['family'] == family]
        require(len(rows) == 8 and len({j['split'] for j in rows}) == 1
                and len({tuple(j['preload_um']) for j in rows}) == 1
                and Counter((j['band_m'], j['offset_mm']) for j in rows)
                == Counter((b, x) for b in BANDS for x in (.50, .36)), 'split or contrast leak')
        point = tuple(rows[0]['preload_um'])
        require(point not in exclude and point not in loads and len(set(point)) == 2
                and all(type(x) is int and 166 <= x <= 199 for x in point) and point[1]>=178,
                'mechanical reuse')
        loads.add(point)
        counts[rows[0]['split']] += 1
    require(counts == {'train':48, 'calibration':16, 'evaluation':32}, 'wrong cohort size')
    require(jobs == matrix(exclude), 'matrix changed')
    return dict(counts)


def draft():
    seeds, spans, prior, files = inventory()
    jobs = matrix(prior)
    counts = validate(jobs, seeds, spans, prior)
    return dict(status='DRAFT_NO_ACQUISITION', families=counts, jobs=jobs, sources=files,
                prior_preloads=len(prior), checked_seeds=len(seeds), spans=len(spans),
                overlaps=0, script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    d = draft()
    print(d['status'], d['families'], len(d['jobs']), 'slots', d['overlaps'], 'overlaps')
