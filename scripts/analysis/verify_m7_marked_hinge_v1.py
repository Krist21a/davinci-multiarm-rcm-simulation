"""Verify the completed marked comparison; inventory big, machine-local replay dependencies."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
from seam_damage_v2 import DamageBaseline, within_envelope


OUT=ROOT/'validation/task/m7_marked_hinge_v1'
PLAN=ROOT/'config/task/m7_marked_hinge_v1.json'
V3=OUT.parent/'m6_hinge_support_v3'
ARMS=('fixed','view','pull','both')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p,pin):
    if sha(p)!=pin:raise ValueError(f'identity mismatch: {p}')
    return json.loads(p.read_bytes())


def audit():
    assert __debug__
    hashes={}
    def raw(p,pin=None):
        k=p.relative_to(ROOT).as_posix()
        if k not in hashes:hashes[k]=sha(p)
        if pin and pin!=hashes[k]:raise ValueError('raw evidence mismatch: '+k)
    m=json.loads((OUT/'delivery_manifest.json').read_bytes())
    for name,pin in m['files'].items():assert sha(ROOT/name)==pin
    get=lambda p:read(p,m['files'][p.relative_to(ROOT).as_posix()])
    s=get(PLAN);d=get(OUT/'decision.json');p=get(OUT/'registration.json')['protocol']
    assert p==sha(PLAN)==d['protocol'] and d['matched_blocks']==list(range(13)) and not d['error'] and not d['unstarted']
    assert m['status']==d['status']=='MARKED_PAIRED_COMPARISON_COMPLETE' and len(d['entries'])==len(m['receipts'])==52
    cells=defaultdict(Counter);outcomes={};actions=defaultdict(list);reasons=Counter()
    all_closed=all_mechanical=clean_count=issued=false_targets=0
    for entry in d['entries']:
        i,arm=entry['block'],entry['arm'];b=s['blocks'][i];case=b['case'];slot=f'b{i:02d}_{arm}'
        assert (i,arm) not in outcomes and arm in ARMS and entry['code']==0 and case==entry['case']
        root=OUT/slot;at=root/case
        assert m['receipts'][slot]==entry['sha256']
        rc=read(root/'receipt.json',entry['sha256']);res=rc['result'];op=res['controller']
        assert not rc['error'] and rc['block']==i and rc['arm']==arm and rc['protocol']==p
        r=read(at/'run.json',res['run_sha256']);assert op['run_sha256']==res['run_sha256']
        sr=read(root/'registration.json',r['registration_sha256']);assert (sr['block'],sr['arm'],sr['protocol'])==(i,arm,p)
        for name,meta in r['captures'].items():
            assert meta['file']==name+'.npz';raw(at/meta['file'],meta['sha256'])
            side=(r['scoring_sidecars']|r['review_sidecars'])[name]
            assert side['file']=='scoring/'+name+'.npz';raw(at/side['file'],side['sha256'])
        start=read(at/'uncut.json',r['uncut_sha256']);edges=read(at/'final.json',r['final_sha256'])
        bm=DamageBaseline(start);dm=bm.score(edges)
        assert (dm['prefix_rows'],dm['farthest_partial_row_end'])==(op['prefix_mm'],op['partial_mm'])
        assert within_envelope(dm,9) and not r.get('mechanical_veto') and not r['error'] and r['port_free']
        assert not r['tissue']['torn'] and len(r['rcm'])==4 and all(
            x['collision_blocks']==x['failures']==0 and x['max_drift_m']<=.0005 for x in r['rcm'])
        assert 'untagged' not in r['truth'] and op['mechanically_safe'] and op['gates']['truth_isolation']
        all_mechanical+=1;assert r['closed'];all_closed+=1
        assert rc['cleanup']['ports_free'] and rc['cleanup']['exited'];clean_count+=1
        withdrawn=False
        for name,rr in r['receipts'].items():
            if rr['verdict']!='TARGET':continue
            issued+=1
            with np.load(at/r['review_sidecars'][name]['file'],allow_pickle=False) as z:
                e=z['edges'];score=bm.score(e)
                assert z['frame_sha256'].item()==r['captures'][name]['sha256'] and z['tick']==r['captures'][name]['tick'] and z['closed']
            bad=not(rr['prefix']==9 and all(score[k]==9 for k in ('farthest_row_end','farthest_partial_row_end','prefix_rows'))
                    and not any(score['faces'][8]))
            false_targets+=int(bad)
            tail=r['moves'][r['captures'][name]['moves']:]
            withdrawn=not bad and np.array_equal(e,edges) and r['ready'] and r['closed'] and len(tail)==1 and tail[0]['accepted'] and tail[0]['closed'] and all(
                np.allclose(q,r['ready_q'],atol=1e-6,rtol=0) for q in (r['q'],tail[0]['q']))
        success=bool(withdrawn and r['state']=='DONE' and not any(dm['faces'][8]) and r['closures']<=5 and op['gates']['late_margin']
                     and op['gates']['optical_structural_agreement'])
        assert success==res['common_success']==entry['success'] and not res['false_targets']
        outcomes[i,arm]=success;cells[case,arm].update(attempted=1,done=int(success))
        actions[case,arm].append(dict(block=i,prefix=op['prefix_mm'],view=len(r['camera']),pull=len(r['traction']),
            fresh_target=bool(op['target']),success=success,reason=op['reason']))
        if not success:reasons[op['reason']]+=1
    assert false_targets==0 and all_closed==all_mechanical==clean_count==52
    for (case,arm),c in cells.items():
        assert d['by_case'][case][arm]==dict(planned=c['attempted'],scored=c['attempted'],attempted=c['attempted'],verified_done=c['done'])
    for case,ks in d['contrasts'].items():
        for key,counts in ks.items():
            a,b=key.split('_vs_');delta=Counter(int(outcomes[i,a])-int(outcomes[i,b]) for i,q in enumerate(s['blocks']) if q['case']==case)
            assert counts==dict(win=delta[1],tie=delta[0],loss=delta[-1])
    # Include big replay-only sources used by the marked predecessor but not
    # necessarily located under its result directory. No markerless data access.
    parent=read(V3/'registration.json',s['parents']['registration.json'])
    for k,h in parent['sources'].items():
        assert not any(x in k.lower() for x in ('holdout','confirm_h2','markerless_stage2','markerless_stage1'))
        if Path(k).suffix.lower() in ('.npz','.npy','.ttt','.zip','.pt'):raw(ROOT/k,h)
    for folder in sorted(OUT.parent.glob('m6_hinge*')):
        if folder.is_dir():
            for path in sorted(folder.rglob('*.npz')):raw(path)
    result=dict(protocol=p,delivery_sha256=sha(OUT/'delivery_manifest.json'),closed=all_closed,
        mechanics_pass=all_mechanical,exited_and_ports_free=clean_count,issued=issued,false_targets=false_targets,
        failures=dict(reasons),actions={c:{a:actions[c,a] for a in ARMS} for c in d['by_case']},
        raw_files=len(hashes),raw_bytes=sum((ROOT/k).stat().st_size for k in hashes))
    return hashes,result


if __name__=='__main__':
    hashes,result=audit()
    for name,obj in [('replay_files.json',dict(algorithm='sha256',base='repository root',files=hashes)),
                     ('audit.json',dict(result,verifier_sha256=sha(Path(__file__)),replay_files_sha256=None))]:
        if name=='audit.json':obj['replay_files_sha256']=sha(OUT/'replay_files.json')
        with (OUT/name).open('x',encoding='ascii',newline='\n') as f:
            json.dump(obj,f,indent=1,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='actions'},indent=1))
