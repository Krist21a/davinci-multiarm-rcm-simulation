"""Independent optical replay and attribution of requests to the HD or transverse observer."""
from pathlib import Path
from unittest.mock import patch

import phase4_transverse_recovery as route
from phase4_transverse_recovery import base,live,check
from run_phase4_relax_probe_v7 import read,sha,audit

original = audit.replay.one
score_recovery = audit.recovery


def one(folder,files,ask):
    d = read(folder/'run.json')
    if not d.get('recovery',{}).get('observed'):
        return original(folder,files,ask)
    p = folder.parent/'audit'
    check(read(p/'lock.json')==audit.replay.lock(p),'unsealed initial visual replay')
    axes = read(p/'predictions.json')[folder.name]['work']['arrival']['result']
    check(axes==d['observations']['arrival']['call']['result'],'different entry orientation')
    arrival = audit.replay.old.frame(folder,'arrival',files[folder.name+'/arrival.npz'])
    for x in arrival:
        x.flags.writeable = False
    with route.optical.channel() as reader:
        combined = route.combined(reader,arrival,axes)

        def measure(ask,reference,pixels):
            if reference is None:
                return route.read_hd(ask,None,pixels)
            return combined(ask,reference,pixels)

        with patch.object(live,'measurement',measure):
            return original(folder,files,ask)


def recovery(d,r,repeated,nodes,tcp,u,case):
    result = score_recovery(d,r,repeated,nodes,tcp,u,case)
    check(len(result['shots'])==len(repeated)<=8,'wrong exposure budget')
    for shot,(tag,fresh) in zip(result['shots'],repeated.items(),strict=True):
        row = d[tag]
        recorded = row['event']
        now = fresh['reply']['current']
        receipt = now['transverse']
        other = receipt['result']['guarded']
        initial = now['baseline']
        hd = initial['measurement']
        clock = recorded['hd_clock']
        check(receipt['ids']==[d['observations']['arrival']['digest'],row['digest']]
              and now==route.select(initial,receipt) and shot['measured']==now['measurement']
              and clock==live.clock.assess(fresh['hd_clock']['functional'],clock['ms'])
              and clock['ms']<=recorded['timing']['ms'],'wrong visual evidence or clock')
        i = shot['tick']-1
        def score(m):
            return live.source.review.grade(m,nodes[143],nodes[i])
        shot.update(mode=now['mode'],hd=hd,hd_clock=clock,hd_physical=score(hd),
                    transverse=other,transverse_physical=score(other),
                    jaw_mm=receipt['result']['jaw_mm'],corner_mm=receipt['result']['corner_mm'])
        if now['mode']=='transverse':
            check(hd['action']=='missing' and other==shot['measured'] and other['action']=='would_pull',
                  'unauthorized substitution')
        if shot['consumed'] and shot['decision']['action']=='in_band':
            check(now['mode']=='baseline' and hd['action']==other['action']=='in_band','false confirmation')
    return result


def summarize(rows,batch):
    report = base.summarize(rows,batch)
    items = [v for row in rows.values() for v in row['recovery']['shots']]
    pulls = [v for v in items if v.get('decision',{}).get('transition')=='RECOVER_TENSION']
    mistakes = [v for v in pulls if not v['physical']['span'] or not v['physical']['span']['agrees']]
    return dict(report,transverse=sha(Path(route.optical.reader.__file__)),audit=sha(Path(__file__)),
                transverse_requests=sum(v['mode']=='transverse' for v in pulls),
                conflicts=sum(v['mode']=='conflict' for v in items),incorrect_requests=len(mistakes),
                hd_200_ms=sum(v['hd_clock']['timely_200_ms'] for v in items),
                passed=report['passed'] and not mistakes)
