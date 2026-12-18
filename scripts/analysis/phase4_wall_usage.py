"""Audit where the extra depth was used. Reprocess identical packets with the V4 branch."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import run_phase4_visual_resume_v6 as exp
from run_phase4_visual_resume_v6 import HOME,SLOTS,sha,read,emit,check,wall
from phase4_return_wall_replay import load_slot,TAGS,io,SHAPE,source,CHOICE,old,chain

ROOT = HOME/exp.ID


def usage(slot,ask,signed):
    folder,files,d,_ = load_slot(exp.ID,slot)
    held = d['cycles'].get('3',{}).get('hold',{})
    events = [*d['hold'].values(),*(v for cycle in d['cycles'].values() for v in cycle['hold'].values())]
    check(all(not {'wall','wall_samples','wall_refusal'}.intersection(event['reply'])
              for event in events if event is not held.get(TAGS[1])),'unexpected earlier use')
    def packet(tag):
        pixels = old.frame(folder,tag,files[slot+'/'+tag+'.npz'])
        row = d.get(tag) or d['observations'][tag]
        check(old.optics.fingerprint(pixels)==row['digest'] and np.array_equal(pixels[1]>0.,pixels[2]),
              'unbound source')
        for p in pixels:
            p.flags.writeable = False
        return pixels
    def crop(tag):
        return source.select(packet(tag)[:2],source.axes(CHOICE))
    view = {}
    for i,tag in enumerate(TAGS):
        if tag not in held:
            break
        record = held[tag]
        row = d[tag]
        args = ask,crop('arrival'),crop(chain.adjacent(3,6+i)),packet(tag),True
        control = wall.OBSERVE(35+i)(*args)[2]
        actual = wall.observe(35+i)(*args)[2]
        reply = actual['reply']
        check(actual['ids']==control['ids']==record['ids'] and actual['passive']==record['passive']
              and reply==record['reply'] and actual['passive']['requested_m']==0.
              and record['passive']==signed['hold'][tag]['passive'],'changed passive check')
        proof = reply.get('wall')
        if proof:
            check(proof['original']==control['initial_reply']['current'] and
                  proof['previous']==held[TAGS[0]]['reply']['current'] and
                  proof['ids']==[actual['ids'][0],held[TAGS[0]]['ids'][1],actual['ids'][1]],
                  'changed supporting rays')
        if not proof and 'wall_refusal' not in reply:
            check(reply==control['reply'] and record['passive']==control['passive'],'changed other reading')
        view[tag] = dict(tick=row['steps'],ids=actual['ids'],proof=proof,refusal=reply.get('wall_refusal'),
            original=control['passive'],actual=record['passive'],checked=signed['hold'][tag]['verified'],
            physical=signed['hold'][tag]['physical'],old=control['reply']['current']['measurement'],
            measured=reply['current']['measurement'])
    return dict(verified=signed['verified'],closures=signed['closures'],views=view)


def summarize(rows):
    check(list(rows)==SLOTS,'missing trial')
    total,used,stops,gains,losses,agree = (0,)*6
    for item in rows.values():
        views = item['views']
        check(list(views)==TAGS[:len(views)] and (not views or item['closures']==4)
              and (not item['verified'] or len(views)==2 and all(v['checked'] for v in views.values())),
              'unverified completion')
        for i,v in enumerate(views.values()):
            total += 1
            a,b = v['original'],v['actual']
            proof = v['proof']
            check(v['tick']==566+i and a['tick']==b['tick']==35+i and a['requested_m']==b['requested_m']==0.
                  and a['action']==v['old']['action'] and b['action']==v['measured']['action']
                  and (not v['refusal'] or i==1 and not b['accepted'] and not proof)
                  and (proof or v['refusal'] or a==b and v['old']==v['measured']),
                  'changed passive decision')
            if proof:
                ids = [v['ids'][0],views[TAGS[0]]['ids'][1],v['ids'][1]]
                check(i==1 and proof['ids']==ids and len(set(ids))==3
                      and proof['original']['measurement']['action']=='missing'
                      and proof['previous']['measurement']==views[TAGS[0]]['measured']
                      and proof['adjacent']['measurement']['action']=='in_band'
                      and proof['sample']['row'] in proof['rows']==v['measured']['rows']
                      and len(proof['rows'])==3 and proof['sample']['on_wall']
                      and np.linalg.norm(wall.ray(proof['sample']['xyz'])-proof['sample']['pixel'])<=1.e-5,
                      'changed recovered station')
                used += 1
            stops += int(bool(v['refusal']))
            gains += int(not a['accepted'] and b['accepted'] and v['checked'])
            losses += int(a['accepted'] and not b['accepted'])
            agree += int(bool(v['physical'] and v['physical']['agrees']))
    return dict(views=total,used=used,refused=stops,recovered=gains,lost=losses,action_matches=agree,
                new_cuts=0,authority=False,qualification=False)


def review(pin):
    path = ROOT/'resume/summary.json'
    check(sha(path)==pin and read(path)['scores']==sha(ROOT/'resume/scores.json')
          and read(path)['physical']==sha(ROOT/'lock.json')==sha(exp.OUT/'lock.json'),'different trial')
    scores = read(ROOT/'resume/scores.json')
    with (patch.dict(old.host.packet.VIEWS,work=old.window.VIEW),
          patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),
          wall.channel(source.sensor.ADAPTER.v.optical.PY,wall.hold.WORKER) as ask):
        rows = {k:usage(k,ask,scores[k]) for k in SLOTS}
    result = summarize(rows)
    check(result['views']==read(path)['passive_observed'] and sum(r['verified'] for r in rows.values())
          ==read(path)['verified'],'different paired outcomes')
    out = exp.OUT/'usage.json'
    emit(out,dict(result,study=pin,source=sha(Path(__file__)),rows=rows))
    print(result,sha(out),flush=True)


if __name__=='__main__':
    review(sys.argv[1])
