"""Count command-space capacity only. Never generate a candidate schedule or a seed."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations,product
import json
from math import dist
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT/'config/learn/phase4_command_capacity_v1.json'
ARMS = ('psm1','psm3')


def check(ok):
    if not ok:
        raise ValueError('unbound loading history or invalid command design')


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def source(path,expected):
    data = path.read_bytes()
    check(sha256(data).hexdigest()==expected)
    return json.loads(data)


def parity(pair,amplitude):
    return tuple(amplitude if n%2 else -amplitude for n in pair)


def inventory(spec):
    def rows(name):
        key = 'phase4_'+name
        return source(ROOT/'validation/task'/key/'schedule.json',spec['sources'][key])

    def pulls(name,parts,count):
        jobs = rows(name)['jobs']
        by_family = defaultdict(set)
        for e in jobs:
            if e['split'] in parts:
                by_family[e['family']].add(tuple(e['preload_um']))
        pairs = set().union(*by_family.values())
        check(len(by_family)==len(pairs)==count and all(len(z)==1 for z in by_family.values()))
        return pairs

    zero = pulls('narrow_development_v3',('train','calibration'),64)
    zero |= pulls('narrow_evaluation_v4',('evaluation',),32)
    six = pulls('narrow_qualification_v1',('qualification',),300)
    probe = source(ROOT/'config/task/phase4_shear_probe_v1.json',spec['shear_probe'])
    extra = set(map(tuple,probe['preload_um']))
    check(probe['along_magnitude_um']==6 and len(six|extra)==304 and len(zero)==96)
    twelve = set()
    for study,count in [('pilot',4),('development',96),('qualification',300)]:
        groups = rows('medial_'+study+'_v1')['groups']
        families = [f['jobs'] for cohort in groups.values() for f in cohort]
        check(len(families)==count)
        for jobs in families:
            pairs = {tuple(j['actual_um'][a] for a in ARMS) for j in jobs.values()}
            check(len(pairs)==1)
            pair, = pairs
            check(pair not in twelve and all(tuple(j['along_um'][a] for a in ARMS)==parity(pair,12)
                                           for j in jobs.values()))
            twelve.add(pair)
    return zero,six,extra,twelve


def mixed():
    return {(s*a,t*b) for a,b in [(6,12),(12,6)] for s,t in product((-1,1),repeat=2)}


def distance(left,right):
    """Pairs are in (normal1, normal3, tangent1, tangent3) order, in micrometres."""
    return max(dist(left[i::2],right[i::2]) for i in (0,1))


def capacity(points,classes,required):
    # Never choose a mapping between normal residues and tangential commands.
    cells = {(a,b):set() for a,b in product(range(3),repeat=2)}
    for x,y in points:
        cells[x%3,y%3].add((x,y))
    sizes = sorted(map(len,cells.values()))
    check(classes<=len(sizes) and required%classes==0)
    spacing = min(max(abs(x-u),abs(y-v)) for cell in cells.values()
                  for (x,y),(u,v) in combinations(cell,2))
    return dict(class_sizes=sizes,needed_per_class=required//classes,
                lower_bound=classes*sizes[0],within_class_min_um=spacing,
                sufficient=sizes[0]>=required//classes)


def report():
    spec = json.loads(SPEC.read_text(encoding='utf8'))
    zero,six,extra,twelve = inventory(spec)
    limits = spec['bounds_um']
    grid = {(x,y) for x,y in product(*(range(limits[k][0],limits[k][1]+1) for k in ARMS)) if x!=y}
    check(twelve<=grid)
    demand = sum(spec['counts'].values())
    old = {parity(p,amplitude) for points,amplitude in ((zero,0),(six|extra,6),(twelve,12)) for p in points}
    check(old=={(0,0)}|{(s*a,t*a) for a in (6,12) for s,t in product((-1,1),repeat=2)})
    variants = mixed()
    gaps = capacity(grid,len(variants),demand)
    # Setting normal displacements equal gives a lower bound for any normal pair.
    def gap(a,b):
        return distance((0,0,*a),(0,0,*b))
    gaps.update(tangent_classes=len(variants),historical_min_um=min(gap(a,b) for a in variants for b in old),
                between_class_min_um=min(gap(a,b) for a,b in combinations(variants,2)))
    return dict(spec=pin(SPEC),source=pin(Path(__file__)),commands_only=True,registered=False,online=False,
                physical_coverage=None,qualification=False,required=demand,
                history=dict(zero=len(zero),six=len(six),extra_preflight=len(extra),twelve=len(twelve)),
                same_rule=dict(total=len(grid),unused=len(grid-twelve),shortfall=max(0,demand-len(grid-twelve))),
                mixed=gaps)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    out = parser.parse_args().out
    result = report()
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    print(pin(out))
