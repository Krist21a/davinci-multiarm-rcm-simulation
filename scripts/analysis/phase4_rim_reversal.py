"""Off-stage stress test for motion cues. No task progression or fourth-stroke authority."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_rim_envelope_audit as previous
from phase4_rim_envelope_audit import (eye,dual,SLOTS,ROOT,HOME,DATA,read,sha,emit,check,lock,material,
                                       image,evidence,optics)

ID = 'phase4_rim_reversal_v1'
OUT = DATA/ID
PARENT = '4ab583588c2d877b13fe052cb809da680fea688f337ad8abf020146054714095'
PINS = {
    'phase4_support_crossover_v1':('3c40975a6ed5e86639d22276465cf83f6277c3663d48209063ef902671acbfa6',
                                     'dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539'),
    'phase4_split_view_v1':('aed3a2f36dbe52c3646ba4d9c5d274cc3bb1e5e23b966cb522ac90c3fff0aeb5',
                                     'b77b1acdfc2e33e2e6208b1f00b2b8ff46050c500950ad5f1a60b2a20b86bc6b'),
    'phase4_bank_stress_v1':('05838a8f92dd8626368aa9bc93d95d3a840e320e1420faa650af9ef2bf6f302f',
                                     'f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921'),
    'phase4_bank_challenge_v1':('7462c81ff6178c5f551c1635d085b7b38756c21547379adc1ac4deb6a74aa4fe',
                                     'b4f424e0fb9252e8530c61c2a96fe8000a3258f4b24d081415fbf142ebe63bdf'),
    'phase4_peak_return_v1':('0955e299524ed03137e410886cf1d70624e8a3af7703efd18f2752240e387629',
                                     '1a589d5f42426a706236a786499f9d3e1e9b36e617708a1a01307246d01a959d'),
}
TICKS = (354,366,374,382)
REF = ('second_post','second_park')
WIDE = 'field_reference'


def schedule():
    return {g:{n:list(TICKS[:1] if g=='phase4_bank_stress_v1' and n==SLOTS[0] else TICKS)
               for n in SLOTS} for g in PINS}


def plan():
    check(sha(previous.OUT/'summary.json')==PARENT==sha(HOME/previous.ID/'summary.json') and
          read(previous.OUT/'start.json')==previous.plan(),'different optical screen')
    for g,(raw,summary) in PINS.items():
        p = DATA/g
        q = p/'field'
        r = read(q/'summary.json')
        check(sha(p/'lock.json')==raw==sha(HOME/g/'lock.json')==r['physical'] and
              sha(q/'summary.json')==summary==sha(HOME/g/'field/summary.json') and
              sha(q/'scores.json')==r['scores']==sha(HOME/g/'field/scores.json'),'different motion records')
    files = [Path(__file__),*(Path(m.__file__) for m in (previous,eye,eye.surface,eye.rim,eye.local,
                                                          dual,material,optics.peak,optics.peak.shaft))]
    return dict(id=ID,parent=PARENT,archives={k:list(v) for k,v in PINS.items()},slots=schedule(),authority=False,qualification=False,
                independent_trials=0,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Different topology: two strokes only. Include every synchronized return from '
                'five archived calibration batches. One interrupted case contributes only its actual '
                'first pair. Compare both HD boundaries and surface normals against both prior HD '
                'exposures and both shafts against the single synchronous park wide frame. Never '
                'infer absolute tissue state or control authority. Grade loaded and park spans after '
                'sealing the optical results. Separate unchanged, moved and returned tips at 0.001 mm '
                'numerical position resolution, counting any intervening movement. Report overlap '
                'by complete material history, plus endpoint-only motion false negatives.')


def observe(folder,files,ticks):
    d = read(evidence(folder,files,'run.json'))
    a = d['observations']['arrival']['call']['result']
    check(a['bound'] and a['observed'] and a['digest']==d['observations']['arrival']['digest'] and
          [d[k]['steps'] for k in REF]==[352,353] and all(d[k]['consumed'] for k in REF)
          and {k for k in d if k.startswith('field_') and k[6:].isdigit()}==
          {'field_'+str(i+1) for i in range(len(ticks))},'different exposure series')
    def get(k):
        return image(folder,files,k,d[k]['digest'])
    def verify(hd,key,t):
        shot = d[key]['instant']
        check(shot['tick']==d[hd]['steps']==t and shot['stamp']==d[hd]['stamp'] and shot['closures']==2
              and shot['closed'] and shot['parked'] and shot['sensor']==d[WIDE]['instant']['sensor']
              and d[key]['before']==d[key]['after'],'unbound exposure')
    verify(REF[-1],WIDE,353)
    refs = [get(k) for k in REF]
    wide = get(WIDE)
    rows = []
    for i,t in enumerate(ticks):
        hd,key = 'recovery_'+str(i),'field_'+str(i+1)
        verify(hd,key,t)
        current = get(hd)
        rim = eye.observe(refs,current,a)
        normal = eye.surface.observe(refs,current,a)
        surface = eye.verify(rim,normal)
        shafts = optics.peak.observe(wide,get(key),np.asarray(a['u']))
        ids = [d[j]['digest'] for j in (*REF,hd,WIDE,key)]
        check(len(set(ids))==5 and rim['images']+shafts['images']==ids and not shafts['authority']
              and shafts['negative_controls']==4,'different pixels')
        rows.append(dict(tick=t,images=ids,rim=rim,normal=normal,shafts=shafts,surface=surface))
    return rows


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {}
    for g,slots in cfg['slots'].items():
        p = DATA/g
        files = read(p/'lock.json')
        rows[g] = {n:observe(p/n,files,ticks) for n,ticks in slots.items()}
        print('measured',g,flush=True)
    check(plan()==cfg,'changed motion records')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    p = DATA/g
    files = read(p/'lock.json')
    with np.load(evidence(p/n,files,'support.npz'),allow_pickle=False) as z:
        nodes,tcp = z['nodes'],z['tcp']
    check(len(nodes)==len(tcp)==read(p/'field/scores.json')[n]['support']['steps'],'incomplete history')
    rows = []
    for rec in seq:
        i = rec['tick']-1
        rim,normal,motion = (rec[k] for k in ('rim','normal','shafts'))
        check(eye.verify(rim,normal)==rec['surface'] and all(motion[k]==v for k,v in
              optics.peak.screen(motion['pairs'],np.array(motion['axis'])).items()),'changed optical result')
        travel = 1000.*np.linalg.norm(tcp[352:i+1,:,:,3]-tcp[352,:,:,3],axis=2)
        history = sha256(nodes[143:i+1].tobytes()).hexdigest()
        rows.append(dict(tick=i+1,images=rec['images'],history=history,max_mm=travel.max(axis=0).tolist(),
                         endpoint_mm=travel[-1].tolist(),relative=material.spans(nodes[352],nodes[i]),
                         loaded=material.spans(nodes[143],nodes[i]),shaft=motion['bracket'],surface=rec['surface'],
                         boundary=rim['votes']['stable'],projected_mm=rim['votes']['projected_mm']))
    return rows


def summarize(rows):
    slots = schedule()
    check(list(rows)==list(slots),'changed groups')
    groups = {k:[] for k in ('all','stationary','excursion','returned')}
    for g,batch in rows.items():
        check(list(batch)==list(slots[g]),'missing trajectory')
        for n,seq in batch.items():
            check([v['tick'] for v in seq]==slots[g][n],'missing or extra image')
            for x in seq:
                peak,end = x['max_mm'],x['endpoint_mm']
                check(len(peak)==len(end)==2 and np.isfinite([peak,end]).all() and
                      all(0.<=t<=p for t,p in zip(end,peak,strict=True)) and
                      list(x['loaded'])==list(x['relative'])==list(material.STATIONS) and
                      len(set(x['images']))==5 and (not x['surface'] or x['boundary']),'inconsistent exposure')
                category = 'stationary' if max(peak)<=.001 else 'returned' if max(end)<=.001 else 'excursion'
                groups['all'].append(x)
                groups[category].append(x)
    def counts(group):
        def bad(x,k):
            return any(s['action']!='in_band' for s in x[k].values())
        return dict(n=len(group),histories=len({x['history'] for x in group}),
                    images=len({tuple(x['images']) for x in group}),
                    adverse_loaded=sum(bad(x,'loaded') for x in group),
                    adverse_relative=sum(bad(x,'relative') for x in group))
    report = {}
    for key,group in groups.items():
        tests = {k:counts([x for x in group if x[k]]) for k in ('shaft','boundary','surface')}
        tests['joint'] = counts([x for x in group if x['shaft'] and x['surface']])
        report[key] = dict(counts(group),metrics=tests)
    return dict(groups=report,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==cfg and not (OUT/'scores.json').exists(),'unsealed observations')
    rows = {g:{n:grade(g,n,v) for n,v in batch.items()}
            for g,batch in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed motion records')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
