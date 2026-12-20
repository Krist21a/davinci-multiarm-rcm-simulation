"""Attribute disagreement between two archived visual widths. No control output."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_rim_return_v1 as trial
from run_phase4_rim_return_v1 import ROOT,HOME,DATA,read,sha,check
from phase4_optical_split_audit import emit,lock
import phase4_transverse_observer as reader

ID = 'phase4_span_partition_v1'
OUT = DATA/ID
SOURCE = trial.OUT/'recovery'
ARCHIVE = HOME/trial.ID/'recovery'
OPTICAL = 'e63a04a6f0d77f88609e7ec3f7acb4df4c2d78268056355940e82943ceccad50'
PHYSICAL = 'f66275c7b4f5a18de52424d0609f40675873a0be73cb7864893906620fa0c5ce'
AUDIT = '5a1d96911d6075d0dad216b81623fc2e89e5cadca7d74967caf4d397f3f01f34'
SLOTS = {f'probe_{i}_0':count for i,count in enumerate((3,4,5,5))}
FACTORS = {1:'bearing',2:'depth',4:'metric'}


def plan():
    check(sha(SOURCE/'lock.json')==OPTICAL==sha(ARCHIVE/'lock.json') and
          lock(SOURCE)==read(SOURCE/'lock.json'),'unsealed optical observations')
    paths = [Path(__file__),Path(trial.__file__),Path(reader.__file__)]
    return dict(id=ID,parent=trial.ID,optical=OPTICAL,audit=AUDIT,physical=PHYSICAL,slots=SLOTS,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                bits={str(k):v for k,v in FACTORS.items()},authority=False,qualification=False,
                independent_trials=0,design='Retrospective diagnosis after knowing the refusals. '
                'Freeze all paired optical differences before reloading the node history. Keep '
                'unreadable HD observations missing. Compare only identical inner samples. '
                'Restrict HD rows to the intersection, average marginal changes in the median '
                'over all six orders of substituting the outer bearing, outer depth and width '
                'metric, then restore transverse rows. Verify both original medians and total. '
                'Separate conflicting and agreeing observations, report row-matched physical '
                'widths. Two shared rows cannot authorize control. Hybrid points do not represent '
                'observed surfaces. No new trajectory, threshold, correction or inference of causality.')


def marginal(values):
    check(len(values)==8 and np.isfinite(values).all(),'missing substitution')
    changes = dict.fromkeys(FACTORS.values(),0.)
    for order in permutations(FACTORS):
        mask = 0
        for bit in order:
            changes[FACTORS[bit]] += (values[mask|bit]-values[mask])/6.
            mask |= bit
    return changes


def partition(item):
    a,b = item['hd'],item['transverse']
    if not (a['usable'] and b['usable']):
        return None
    check(a['pair']==b['pair']==[1,14],'different endpoints')
    x = np.asarray(item['points'],float)  # reader, exposure, row, outer/inner, xyz
    check(x.shape==(2,2,4,2,3) and np.isfinite(x).all() and
          np.array_equal(x[0,:,:,1],x[1,:,:,1]),'changed inner points')
    axis = reader.unit(item['axis'])
    for points,m,direction in ((x[0],a,None),(x[1],b,axis)):
        rows = m['rows']
        check(3<=len(rows)<=4 and rows==sorted(set(rows)) and set(rows)<=set(range(4,8)),
              'invalid original rows')
        selected = points[:,np.array(rows)-4]
        v = 1000.*(selected[:,:,1]-selected[:,:,0])
        lengths = np.linalg.norm(v,axis=-1) if direction is None else v@direction
        e = float(np.median(lengths[0]-lengths[1]))
        check((selected[...,2]>0.).all() and
              np.allclose(lengths,[m['ref_mm'],m['cur_mm']],atol=1.e-8,rtol=0.) and
              abs(e-m['e_out_mm'])<1.e-8 and reader.action(e)==m['action'],'width mismatch')
    common = sorted(set(a['rows'])&set(b['rows']))
    joint = x[:,:,np.array(common)-4]
    values = []
    for mask in range(8):
        ray = joint[mask&1,:,:,0]
        depth = joint[(mask>>1)&1,:,:,0,2:]
        outer = ray/ray[...,2:]*depth
        v = 1000.*(joint[0,:,:,1]-outer)
        lengths = v@axis if mask&4 else np.linalg.norm(v,axis=-1)
        values.append(float(np.median(lengths[0]-lengths[1])))
    parts = dict(restrict=values[0]-a['e_out_mm'],**marginal(values),extend=b['e_out_mm']-values[7])
    delta = b['e_out_mm']-a['e_out_mm']
    check(abs(sum(parts.values())-delta)<1.e-8,'non-additive partition')
    return dict(common=common,values_mm=values,parts_mm=parts,delta_mm=delta,
                conflict=a['action']!=b['action'],authority=False)


def predict(cfg):
    raw = read(SOURCE/'predictions.json')
    check(list(raw)==list(SLOTS),'different slots')
    records = {}
    for name,count in SLOTS.items():
        series = raw[name]['support']
        check(list(series)==[f'recovery_{i}' for i in range(count)],'missing observation')
        records[name] = []
        for z in series.values():
            r = z['reply']
            base,f = r['current']['baseline'],r['current']['transverse']
            t = f['result']
            item = dict(images=f['ids'],hd=base['measurement'],transverse=t['guarded'])
            check(t['guarded']==t['corner'] and len(item['images'])==2,'different optical pair')
            if item['hd']['usable'] and item['transverse']['usable']:
                xyz = [[r['facts']['xyz'],base['facts']['xyz']],[t['reference'],t['current']]]
                item.update(axis=f['u'],points=np.asarray(xyz)[:,:,:,[0,2]].tolist())
            records[name].append(dict(item=item,result=partition(item)))
    check(plan()==cfg,'optical input changed')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def material(nodes,tick,rows):
    check(144<=tick<=len(nodes) and rows,'invalid physical sample')
    def width(index):
        return np.linalg.norm(nodes[index,rows,14]-nodes[index,rows,1],axis=1)*1000.
    return float(np.median(width(143)-width(tick-1)))


def join(records):
    review = read(ARCHIVE/'summary.json')
    check(sha(ARCHIVE/'summary.json')==AUDIT==sha(SOURCE/'summary.json') and
          review['scores']==sha(ARCHIVE/'scores.json')==sha(SOURCE/'scores.json') and
          review['lock']==OPTICAL and review['physical']==PHYSICAL==sha(HOME/trial.ID/'lock.json')
          ==sha(trial.OUT/'lock.json'),'different material audit')
    archive = read(ARCHIVE/'scores.json')
    manifest = read(HOME/trial.ID/'lock.json')
    for name,series in records.items():
        key = name+'/support.npz'
        path = trial.OUT/key
        check(sha(path)==manifest[key],'different support history')
        with np.load(path,allow_pickle=False) as data:
            nodes = data['nodes']
        check(sha(path)==manifest[key] and len(nodes)==archive[name]['support']['steps'],'changed history')
        for r,shot in zip(series,archive[name]['recovery']['shots'],strict=True):
            r['tick'] = shot['tick']
            r['material_mm'] = {}
            for method in ('hd','transverse'):
                m = r['item'][method]
                check(m==shot[method],'unmatched optical observation')
                if m['usable']:
                    mm = material(nodes,shot['tick'],m['rows'])
                    check(abs(mm-shot[method+'_physical']['width_deficit_mm'])<1.e-8,'different material width')
                    r['material_mm'][method] = mm
            if r['result']:
                r['material_mm']['common'] = material(nodes,shot['tick'],r['result']['common'])


def summarize(records):
    check({k:len(v) for k,v in records.items()}==SLOTS,'missing observations')
    paired = []
    for name,series in records.items():
        for r in series:
            result = partition(r['item'])
            check(result==r['result'],'changed partition')
            if result:
                paired.append(dict(slot=name,tick=r['tick'],common=result['common'],
                    conflict=result['conflict'],parts_mm=result['parts_mm'],delta_mm=result['delta_mm'],
                    material_mm=r['material_mm'],hd_common_mm=result['values_mm'][0],
                    transverse_common_mm=result['values_mm'][7]))
    groups = {}
    for label,conflict in [('conflict',True),('agreement',False)]:
        group = [x for x in paired if x['conflict']==conflict]
        def mean_abs(k):
            return float(np.mean([abs(x[k]-x['material_mm']['common']) for x in group])) if group else None
        groups[label] = dict(count=len(group),hd_common_mae_mm=mean_abs('hd_common_mm'),
                             transverse_common_mae_mm=mean_abs('transverse_common_mm'))
    return dict(observations=sum(SLOTS.values()),paired=len(paired),missing=sum(SLOTS.values())-len(paired),
                three_common=sum(len(x['common'])>=3 for x in paired),groups=groups,details=paired,
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    records = read(OUT/'predictions.json')
    join(records)
    summary = summarize(records)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'inputs changed')
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
