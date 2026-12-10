"""Frozen-backbone cross-fit audit and finite-sample trajectory calibration."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

import s2u3b1_protocol as c
import s2u3b_stages as base
from s2u3a_detector_world_b import bind,native_crop
from s2u3a_sensors_v1 import read_stream
from s2u3b1_scale import observation,fit_scale,scale
from s2u3b1_slit_reader_v5_1 import paired,strict_slit_math

FILES=('s2u3b1_planes.py','s2u3b1_scale.py','s2u3b1_slit_reader_v5_1.py','s2u3b1_stages.py')
stats=bind(base.calibration_stats,scale=scale)


def sources():return {n:c.sha(c.HERE/n) for n in FILES}


def valid_model(view,fold):
    net,indices=base.load_net(view,fold)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    return net,indices


def windows(net,roles,fetch,*,bias=False):
    refs=[None,None];out=[]
    for j,name in enumerate(roles):
        if name not in ('review_closed_ref','review_closed'):continue
        init=name=='review_closed_ref'
        assert j>=1 and roles[j-1]==('loaded_ref' if init else 'work_closed_entrance')
        items=[(ref,*fetch(t)) for ref,t in zip(refs,(j,j-1))]
        both=paired(net,items,bias=bias);a,b=both[0][1],both[1][1]
        single=paired(net,[items[0]])[0][1]
        if init:refs=[x[0] for x in both]
        rec=dict(j=j,single=observation(single),dual=observation(a,b))
        if bias:
            # Hold all geometry, optical input and thresholds constant except the projected endpoint.
            rec.update(apex_mm=a['apex_mm'],frontier_mm=a['mm'])
            s2=paired(net,[items[1]])[0][1]
            rec['serial']=observation(single,s2)
            rec['batch_equivalence']=[dict(accepted=(u['mm'] is not None)==(v['mm'] is not None),
                reason=u['reason']==v['reason'],uncut=u['uncut']==v['uncut'],
                delta_mm=None if u['mm'] is None or v['mm'] is None else abs(u['mm']-v['mm']))
                for u,v in ((a,single),(b,s2))]
        out.append(rec)
    return out


def dist(x):
    a=np.asarray(x,float)
    return dict(n=len(a),median=float(np.median(a)) if len(a) else None,mean=float(a.mean()) if len(a) else None,
        mae=float(np.mean(abs(a))) if len(a) else None)


def compare(rs,history):
    index={(r['index'],w['j']):w for r in history['episodes'] for w in r['windows']}
    allw=[]
    for r in rs:
        for w in r['windows']:
            old=index[r['index'],w['j']];assert old['truth']==w['truth']
            allw.append(dict(w,old_mm=old['single']['mm']))
    def group(ws):
        same=[w for w in ws if w['apex_mm'] is not None and w['frontier_mm'] is not None]
        def errors(ws,key):return dist([w[key]-w['truth'] for w in ws if w[key] is not None])
        return dict(total=len(ws),paired_apex=errors(same,'apex_mm'),paired_frontier=errors(same,'frontier_mm'),
            sealed_v5=errors(ws,'old_mm'),all_apex=errors(ws,'apex_mm'),all_frontier=errors(ws,'frontier_mm'),
            newly_numeric=sum(w['old_mm'] is None and w['frontier_mm'] is not None for w in ws),
            lost_numeric=sum(w['old_mm'] is not None and w['frontier_mm'] is None for w in ws))
    result={str(i):group([w for w in allw if w['truth']==i]) for i in range(7,11)}
    checks=[x for w in allw for x in w['batch_equivalence']]
    delta=[x['delta_mm'] for x in checks if x['delta_mm'] is not None]
    return dict(prefix=result,pooled=group([w for w in allw if 7<=w['truth']<=10]),batch_comparison=dict(
        exposures=len(checks),accept_disagree=sum(not x['accepted'] for x in checks),reason_disagree=sum(not x['reason'] for x in checks),
        uncut_disagree=sum(not x['uncut'] for x in checks),common_numeric=len(delta),max_length_delta_mm=max(delta,default=None),
        dual_disagree=sum((w['dual']['mm'] is None)!=(w['serial']['mm'] is None) for w in allw)))


def oof():
    g=c.start('oof');strict_slit_math()
    arc=c.read(c.PARENT);cache=c.old.OUT/'train_cache.json'
    rows=c.read(c.checked(cache,arc['sha256'][c.key(cache)]))['rows'];assert len(rows)==160
    binding=dict(protocol=c.sha(c.PROTO),backbones=c.sha(c.BB),sources=sources(),cache=c.sha(cache))
    c.put(c.OUT/'oof_started.json',binding)
    receipt={};summaries={};heads={}
    for v in c.VIEWS:
        rs=[]
        for fold in range(4):
            net,fit=valid_model(v,fold);hold=[r for r in rows if r['fold']==fold];ids={r['index'] for r in hold}
            assert len(ids)==40 and len(fit)==120 and not (fit&ids) and fit|ids==set(range(160))
            assert all(sum(r['band']==b for r in hold)==10 for b in c.BANDS)
            for r in hold:
                rec=r['views'][v];path=c.old.CACHE/rec['name']
                assert rec['sha256']==arc['external_sha256']['train_cache/'+path.name]
                g.allowed.add(path)
                with np.load(c.checked(path,rec['sha256']),allow_pickle=False) as a:
                    im,z,k=(a[n] for n in ('rgb','z','k'))
                ws=windows(net,r['roles'],lambda j:(im[j],z[j],k[j]),bias=True)
                for w in ws:w['truth']=r['prefix'][w['j']]
                rs.append(dict(index=r['index'],fold=fold,seed=r['seed'],band=r['band'],windows=ws))
            print('OOF frozen',v,fold,flush=True)
        p=c.OUT/f'oof_{v}.json';c.put(p,dict(binding=binding,episodes=rs));receipt[v]=c.sha(p)
        oldp=c.old.OUT/p.name;history=c.read(c.checked(oldp,arc['sha256'][c.key(oldp)]))
        summaries[v]=compare(rs,history)
        pairs=[(w['dual']['phi'],abs(w['truth']-w['dual']['mm'])) for r in rs for w in r['windows'] if w['dual']['mm'] is not None]
        if all(any(w['dual']['mm'] is not None for r in rs if r['fold']==f for w in r['windows']) for f in range(4)):
            h=c.OUT/f'u_head_v5_1_{v}.json';c.put(h,dict(**fit_scale(*zip(*pairs)),oof=receipt[v]))
            heads[v]=dict(name=h.name,sha256=c.sha(h))
    p=c.OUT/'oof_bias_check_d2train.json'
    c.put(p,dict(binding=binding,records=receipt,summary=summaries,units='signed estimate minus structural prefix (mm)',
        note='Apex and frontier compared on the same primary-view support before dual fusion. A reduced negative bias is not a proof of zero bias.'))
    c.put(c.OUT/'weights_freeze.json',dict(binding=binding,heads=heads,bias=c.sha(p),oof=receipt,passed=len(heads)==2))


def frozen():
    p=c.OUT/'weights_freeze.json';w=c.read(p);b=w['binding']
    assert w['passed'] and b['sources']==sources() and b['protocol']==c.sha(c.PROTO) and b['backbones']==c.sha(c.BB)
    heads={v:c.read(c.checked(c.OUT/r['name'],r['sha256'])) for v,r in w['heads'].items()}
    return {v:valid_model(v,-1)[0] for v in c.VIEWS},heads,c.sha(p)


def cal():
    g=c.start('cal');strict_slit_math();nets,heads,h=frozen()
    c.put(c.OUT/'cal_started.json',dict(weights_freeze=h,protocol=c.sha(c.PROTO)))
    rs={v:[] for v in c.VIEWS};total=0
    for m,_ in c.io.episodes(g,'D2_cal'):
        e=m['episode'];roles=[f['role'] for f in m['frames']];pk={v:{} for v in c.VIEWS};ys=[]
        for j,f in enumerate(m['frames']):
            with c.io.packet(g,m,f) as a:
                ys.append(int(a['label_prefix_mm']));assert ys[-1]==f['prefix_mm']
                if roles[j] in ('loaded_ref','review_closed_ref','review_closed','work_closed_entrance'):
                    for v in c.VIEWS:
                        rgb,z,intr=read_stream(a,v,'stream_rgbd',sigma=e['sigma_m'],seed=f['rgbd_seed'])
                        sl,k=native_crop(intr);pk[v][j]=(rgb[sl].copy(),z[sl].copy(),k)
            total+=1
        for v in c.VIEWS:
            ws=windows(nets[v],roles,pk[v].__getitem__)
            for w in ws:w['truth']=ys[w['j']]
            rs[v].append(dict(index=e['index'],seed=e['seed'],band=e['guide_band_m'],windows=ws))
        if len(rs['hd'])%20==0:print('cal',len(rs['hd']),flush=True)
    assert total==1405
    su={v:stats(rs[v],heads[v],v) for v in c.VIEWS}
    p=c.OUT/'conformal_cal_d2cal.json'
    c.put(p,dict(protocol=c.sha(c.PROTO),weights_freeze_sha256=h,summary=su,records=rs,frames=total,passed=all(x['passed'] for x in su.values())))
    c.put(c.OUT/'quantile_freeze.json',dict(calibration=c.sha(p),weights_freeze=h,protocol=c.sha(c.PROTO)))


if __name__=='__main__':
    with torch.inference_mode():{'oof':oof,'cal':cal}[sys.argv[1]]()
