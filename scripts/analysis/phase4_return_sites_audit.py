"""Locked optical comparison of two-end remeasurement with and without motion corroboration."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_site_change_audit as parent
import phase4_return_sites as eye
import phase4_stationary_rays_audit as earlier
import phase4_flank_stability_audit as flank
from phase4_site_change_audit import (ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,image,evidence,
    run,material,END,POST,PARK,ORDINARY,APPROACH,AFTER,RETURNS)

ID = 'phase4_return_sites_v1'
OUT = DATA/ID
PINS = {parent.ID:'9950d0b616c5dbf4851d6be0ced216f225cfbdc819c525540a4163e036a82219',earlier.ID:'bea9ffef7e278bd8666e7f9b62e89d3cc31cf2860875f443e96267465c5c214a',
        flank.ID:'1da4937fee0fca01cdb5a3fcb67a80c1c95e69e9ead7c12de7a16ea2ccbd4884'}
SECOND = 'second_park'
NEAR = (eye.NEAR,eye.CONFIRM)


def plan():
    for module in (parent,earlier,flank):
        p = module.OUT
        check(sha(p/'summary.json')==PINS[module.ID]==sha(HOME/module.ID/'summary.json')
              and read(p/'summary.json')['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
              and sha(p/'scores.json')==read(p/'summary.json')['scores'],'different controls')
    slots = parent.plan()['slots']
    slots.update({g:v for g,v in flank.schedule().items() if g in flank.PROBES})
    for g,b in earlier.stress.schedule().items():
        slots[g] = {n:{'recovery_'+str(i):t for i,t in enumerate(times)} for n,times in b.items()}
    for g in slots:
        check(sha(DATA/g/'lock.json')==sha(HOME/g/'lock.json'),'changed source')
    files = [Path(__file__),*(Path(m.__file__) for m in (parent,earlier,flank,eye,eye.site,
             eye.guard,eye.guard.history,eye.rays,eye.optics,eye.tracking,eye.tracking.local,material))]
    return dict(id=ID,parents=PINS,slots=slots,authority=False,qualification=False,independent_trials=0,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective study after viewing both large-release optical stops. Refit all '
        'native endpoint depths in each of two return frames and the new frame. Require original '
        'row identities, all six references including third arrival, fixed full history and contrast '
        'limits, and agreement with the actual inner contours. Test both return fits on 24 third '
        'park controls without requiring a fourth approach, plus a single available return on 77 '
        'second park exposures. Joint challenge tests require the existing shaft witness. Preserve '
        'the ordinary frames and post-cut negatives. Require all seven targets, no post-cut or '
        'joint adverse or moved-endpoint approvals. Distinguish missing coverage, no broad '
        'replacement, no claim for slip without visible arm motion.')


def observe(g,n,times,controls):
    p = DATA/g
    files = read(p/'lock.json')
    folder = p/n
    d = read(evidence(folder,files,'run.json'))
    def frame(k):
        return image(folder,files,k,d[k]['digest'])
    if not times:
        check(not any(k in d for k in APPROACH),'unexpected advancement')
        return {}
    second = g in earlier.stress.PINS
    fixture = g in flank.PROBES
    refs = {'arrival':d['hold']['arrival']['reply']}
    if second:
        refs[SECOND] = d['hold'][SECOND]['reply']['current']
        keys = (SECOND,)
    else:
        third = d['cycles']['2']['hold']
        refs.update({k:third[k]['reply']['current'] for k in (END,*RETURNS)})
        keys = RETURNS
        if not fixture:
            held = d['cycles']['3']['hold']
            refs.update({k:held[k]['reply']['current'] for k in NEAR})
    frames = {k:frame(k) for k in keys}
    group = {}
    for i,(k,t) in enumerate(times.items()):
        now = frame(k)
        check(t==d[k]['steps'],'unbound exposure')
        eligible = pair = wide = None
        if second or fixture:
            partial = {j:eye.measure(frames[j],now,refs[j],refs) for j in keys}
            accepted = all(v['accepted'] for v in partial.values())
            if second:
                z = controls[g][n][i]
                check(z['test']['images']==partial[SECOND]['images'] and z['tick']==t,'different calibration')
                wide = z['gate']
            else:
                z = controls[g][n][k]
                check(z['images']==[d[j]['digest'] for j in (*keys,k)],'different challenge')
                wide = z['witness'] and z['witness']['stationary']
        else:
            rec = eye.observed_pair(frames,now,refs)
            partial = rec['pair']
            pair = rec['accepted']
            direct = held[k]['history_check']['shadow']['supplement']['direct'] if g==run.ID else held[k]['reply']['current']
            eligible = eye.current(rec,direct,refs) is not None
            accepted = pair and eligible
        check(all(v['images']==[d[j]['digest'],d[k]['digest']] for j,v in partial.items()),'wrong source')
        readings = {j:dict(images=v['images'],accepted=v['accepted'],available=v['available'],
            rows=v['rows'],status={tag:w['action'] for tag,w in v.get('widths',{}).items()},
            error=v.get('widths',{}).get('arrival',{}).get('e_out_mm'),
            peak=max((max(h['errors_mm']) for s in v['stations'] for h in s['ends'] if h),default=None))
            for j,v in partial.items()}
        group[k] = dict(tick=t,base=d[keys[-1]]['steps'],readings=readings,wide=wide,accepted=accepted,
                        pair=pair,contour=eligible,joint=bool(accepted and wide))
    return group


def predict(cfg):
    controls = read(earlier.OUT/'predictions.json')
    controls.update({g:v for g,v in read(flank.OUT/'predictions.json').items() if g in flank.PROBES})
    rows = {}
    for g,b in cfg['slots'].items():
        rows[g] = {n:observe(g,n,times,controls) for n,times in b.items()}
        print('observed',g,flush=True)
    check(plan()==cfg,'changed optical sources')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows):
    for g,b in rows.items():
        p = DATA/g
        files = read(p/'lock.json')
        for n,seq in b.items():
            if not seq:
                continue
            with np.load(evidence(p/n,files,'support.npz'),allow_pickle=False) as z:
                nodes,tcp = z['nodes'],z['tcp']
            for r in seq.values():
                i,j = r['base']-1,r['tick']-1
                travel = 1000.*np.linalg.norm(tcp[i:j+1,:,:,3]-tcp[i,:,:,3],axis=2)
                r.update(loaded=material.spans(nodes[143],nodes[j]),relative=material.spans(nodes[i],nodes[j]),
                         history=sha256(nodes[143:j+1].tobytes()).hexdigest(),
                         excursion=bool(travel[-1].max()>.001),moved=bool(travel.max()>.001))
    return rows


def summarize(rows,slots):
    check(list(rows)==list(slots),'missing cohort')
    groups = {k:[] for k in ('stationary','excursion','returned','fixture','ordinary','post','target')}
    for g,b in rows.items():
        check(list(b)==list(SLOTS),'missing attempt')
        for n,seq in b.items():
            check({k:r['tick'] for k,r in seq.items()}==slots[g][n],'wrong schedule')
            for k,r in seq.items():
                if g in earlier.stress.PINS:
                    group = 'excursion' if r['excursion'] else 'returned' if r['moved'] else 'stationary'
                elif g in flank.PROBES:
                    group = 'fixture'
                else:
                    group = 'target' if g==run.ID else 'post' if k in AFTER else 'ordinary'
                check(r['joint']==bool(r['accepted'] and r['wide']) and
                      (not r['accepted'] or all(v['accepted'] and v['available'] and v['peak']<=.12 and
                       all(s=='in_band' for s in v['status'].values()) for v in r['readings'].values())),
                      'unsupported reading')
                adverse = any(y['action']!='in_band' for s in ('loaded','relative') for y in r[s].values())
                groups[group].append(dict(r,adverse=adverse))
    stats = {}
    for k,seq in groups.items():
        stats[k] = dict(n=len(seq),histories=len({v['history'] for v in seq}),
            adverse=sum(v['adverse'] for v in seq),local=sum(v['accepted'] for v in seq),
            wide=sum(v['wide'] is not None for v in seq),joint=sum(v['joint'] for v in seq),
            local_adverse=sum(v['accepted'] and v['adverse'] for v in seq),
            joint_adverse=sum(v['joint'] and (v['adverse'] or v['excursion']) for v in seq))
    ok = (stats['target']['local']==stats['target']['n']==7 and not stats['target']['local_adverse']
          and not stats['post']['local'] and not any(x['joint_adverse'] for x in stats.values()))
    return dict(groups=stats,screen=ok,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    summary = summarize(rows,cfg['slots'])
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
