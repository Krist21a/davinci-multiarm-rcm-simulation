"""Optical replay for the extra shutters with strict paired control and camera checks."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_confirmed_rows_audit as base
from phase4_confirmed_rows_audit import (dual,baseline,read,sha,check,evidence,image,content,SLOTS,ROOT,HOME)
import phase4_open_sync as live
from phase4_open_sync import TAGS,TICKS,OFFSETS,names

PREFIX = baseline.prefix
peak = live.active.review.peak
OPEN = TAGS[-2:]


def plan(exp,pin):
    cfg = base.plan(exp,pin)
    for path in (Path(__file__),Path(peak.__file__),Path(peak.shaft.__file__),Path(live.bridge.lens.__file__)):
        cfg['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    return cfg


def validate(d,hd,j):
    """A repeat is a new noise sample at one pose. It cannot replace the primary reply."""
    i = TAGS.index(hd)
    tag,wide = names(hd,j)
    original,paired = d[hd],d['dual_'+hd]
    a,b = d[tag],d[wide]
    tick,stamp = TICKS[i],original['stamp']
    seed = d['seed']+OFFSETS[j]
    action = d['cycles']['2']['actions'][(0,0,1,1,2,3)[i]]
    check(a['original']==hd and b['hd']==tag and not a['authority'] and not b['authority']
          and b['paired_digest']==a['digest'] and a['arms']==action['after'] and a['capture_ms']>0.
          and tick==a['steps']==b['steps']==original['steps']==paired['steps']
          and stamp==a['stamp']==b['stamp']==paired['stamp'] and paired['paired_digest']==original['digest']
          and a['shutter']==dict(sensor=d['third']['sensor'],stamp=stamp,serial=i+1,role='support',
                                  entropy=[seed,353,i+1])
          and b['before']==b['after']==paired['before'] and b['lens']==paired['lens']
          and b['clock']==dual.camera.assess(True,b['clock']['ms']) and b['serial']==20+i
          and b['entropy']==[seed,463,20+i],'changed synchronized exposure')
    live.bridge.lens.validate(a['lens'],stamp)
    live.active.dual.wide.validate(b['before'],d['third'],stamp)
    return [tag,wide]


def observe(folder,files,axes,radii):
    rows = base.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    tags = [k for k in TAGS if k in rows]
    expected = {k for hd in tags for j in range(2) for k in names(hd,j)}
    check(tags==list(TAGS[:len(tags)]) and {k for k in d if k.startswith('sync_')}==expected,
          'changed passive shutter list')
    if not tags:
        return rows
    last = d['recovery']['observed'][-1]
    restart = d['dual_evidence'][last]['wide']
    def frame(k):
        check(files[folder.name+'/'+k+'.npz']==d[k]['sha256'],'changed image hash')
        return image(folder,files,k,d[k]['digest'])
    ref = frame(restart)
    u = np.asarray(axes['u'],float)
    seen = {d[restart]['digest']}
    for hd in tags:
        tests = rows[hd]['sync'] = []
        for a,b in ([hd,'dual_'+hd],validate(d,hd,0),validate(d,hd,1)):
            first,wide = frame(a),frame(b)
            ids = [d[a]['digest'],d[b]['digest']]
            check(len(set(ids))==2 and not seen.intersection(ids) and
                  all(not x.flags.writeable for x in (*first,*wide)),'reused current image')
            seen.update(ids)
            observation = peak.observe(ref,wide,u)
            check(observation['images']==[d[restart]['digest'],ids[1]]
                  and observation['negative_controls']==4 and not observation['authority']
                  and all(observation[k]==v for k,v in peak.screen(observation['pairs'],u).items()),
                  'unbound wide movement observation')
            tests.append(dict(images=ids,motion=observation))
        if 'witness' in rows[hd]:
            check(content(tests[0]['motion'])==content(rows[hd]['witness']['movement']),
                  'changed closed wide evidence')
    return rows


def prefix(exp,name,d):
    old = exp.control
    check(read(exp.SPEC)['controls'][SLOTS.index(name)]==old.ID and
          sha(old.OUT/'lock.json')==sha(HOME/old.ID/'lock.json')==read(exp.SPEC)['physical'],'wrong parent')
    with patch.object(baseline,'exp',old):
        result = PREFIX(exp,name,d)
    def get(m,key):
        return read(evidence(m.OUT/name,read(m.OUT/'lock.json'),key+'.json'))
    a,b = get(old,'result'),get(exp,'result')
    prior = get(old,'run')
    n = result['steps']
    ref = read(HOME/old.ID/'recovery/scores.json')[name]
    check(n==len(a['monitor'])==ref['support']['steps'] and n>=353,'incomplete parent')
    def endorsements(x):
        return [(k,r['accepted'],content(r['view'])) for k,r in x['dual_evidence'].items()]
    def proof(x):
        return {k:content({f:y for f,y in v.items() if f!='clock'})
                for k,v in x.get('row_evidence',{}).items()}
    flags = result['flags']
    flags.update(contacts=a['monitor']==b['monitor'],tracking=a['tracking']==b['tracking'],
                 physics=a['physics_sha256']==b['physics_sha256']==a['controller_sha256']==b['controller_sha256'],
                 endorsements=endorsements(prior)==endorsements(d),placement=proof(prior)==proof(d),
                 decisions=baseline.decisions(prior)==baseline.decisions(d),
                 outcome=a['outcome']==b['outcome'] and a.get('error')==b.get('error')
                         and prior['closures']==d['closures'] and a['moves']==b['moves'])
    result.update(source=old.ID,matched=all(flags.values()),old_confirmed=ref['recovery']['confirmed'],
                  old_restart=ref['recovery']['restarted'],old_closures=ref['closures'])
    return result


def grade(exp,name,pred,b):
    result = base.grade(exp,name,pred,b)
    d = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'run.json'))
    for row in result['rows']:
        k = row['tag']
        if k not in TAGS:
            continue
        i = TAGS.index(k)
        seq = pred[k]['sync']
        check(len(seq)==3 and seq[0]['images']==row['images'] and row['tick']==TICKS[i]
              and d[k]['shutter']['serial']==21+i and np.allclose(d[k]['jaws'],.5 if i>=4 else 0.,
              rtol=0.,atol=1.e-6),'invalid paired pose')
        for j,x in enumerate(seq[1:]):
            check(x['images']==[d[f]['digest'] for f in validate(d,k,j)],'different replicate')
        row['sync'] = [dict(images=x['images'],bracket=x['motion']['bracket'],
                            center=x['motion']['center'],negatives=x['motion']['negative_controls'])
                       for x in seq]
    return result


def summarize(rows):
    summary = base.summarize(rows)
    pairs,poses = [],[]
    for name,r in rows.items():
        p = r['prefix']
        tags = [x for x in r['rows'] if x['tag'] in TAGS]
        check([x['tag'] for x in tags]==list(TAGS[:len(tags)]) and p['additional_steps']==0
              and p['old_closures']==r['closures'] and p['old_error']==r['error']
              and p['old_restart']==r['restarted'],'different control endpoint')
        seen = set()
        for row in tags:
            group = row['sync']
            ids = [k for x in group for k in x['images']]
            check(row['tick']==TICKS[TAGS.index(row['tag'])] and len(group)==3
                  and group[0]['images']==row['images'] and len(set(ids))==6 and not seen.intersection(ids)
                  and all(x['negatives']==4 and (not x['bracket'] or x['center']) for x in group),
                  'invalid sensitivity samples')
            seen.update(ids)
            pairs.extend(group)
            if row['tag'] in OPEN:
                poses.append(row)
    primary = sum(p['sync'][0]['bracket'] for p in poses)
    return dict(summary,paired_images=sum(v['prefix']['images'] for v in rows.values()),
        synchronized=len(pairs),fresh_repeats=2*len(pairs)//3,negative_motion_checks=4*len(pairs),
        open_shutters=len(poses),open_quiet=sum(p['label']=='quiet' for p in poses),
        open_primary_bracket=primary,open_all_bracket=sum(all(v['bracket'] for v in p['sync']) for p in poses),
        same_control=summary['matched']==4 and len(poses)==4 and len(pairs)==36,authority=False)


def predict(exp,pin):
    with (patch.object(dual.session,'LATE',tuple(range(8))),
          patch.multiple(dual,plan=plan,observe=observe)):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix):
        dual.score(exp,pin)


def compare(exp,pin):
    with (patch.object(dual.session,'LATE',tuple(range(8))),
          patch.multiple(dual,plan=plan,grade=grade,summarize=summarize)):
        dual.compare(exp,pin)
