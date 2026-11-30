"""One explicitly authorized frozen D_cal evaluation; the v4.2 preflight remains a failure."""
from collections import Counter
from pathlib import Path

import torch

import eval_s1c_v4_2 as study
from eval_s1c_v4_2 import base, data, io

SEAL = 'd243308b45c1f11613d3f49c2a7d07c9088538f98587c2aef14d506ff759ac07'
PREFLIGHT = 'a2db23ed4c10a10029b750d8bec552ed0c797692768bf8fbe1e3e8745f676dd0'
SOLVER = '355ffdcbf8398d56c882763f0c1556005a9d3c577e3ebb31205b36e2c54667cd'
BASELINE = 'f2dfdfe4c12adc29d1ab9c079f418c52c2b83636c3a2d218b841d748ac024486'
DOMAIN = 'main_stream_rgbd'
ITEM = 'p50_not_worse'


def require_exact_exception(result):
    if result['passed'] or set(result['checks'])!=set(base.DOMAINS):
        raise PermissionError('not the reviewed four-domain preflight')
    failed = set()
    for k,c in result['checks'].items():
        if not all(c['inherited'].values()):
            raise PermissionError('no inherited check may be waived')
        for item in ('coverage_not_worse',ITEM,'outlier_rate_not_worse','zero_first_stalls'):
            if not c[item]:
                failed.add((k,item))
    if failed!={(DOMAIN,ITEM)} or not any(result['checks'][k]['strict_gain'] for k in base.DOMAINS if k.endswith('rgb_fk')):
        raise PermissionError('only Main RGB-D median noninferiority was waived')


def authorize():
    seal = io.read(data.checked(study.STUDY/'delivery_sha256.json',SEAL))
    for name,h in seal['new_files_sha256'].items():
        data.checked(data.REPO/name,h)
    pins = {data.PROTOCOL_PATH.with_name('markerless_stage1_v1_3_1.json'):study.SIGNED,
            io.HERE/'markerless_tool_pose_v4_2.py':SOLVER,base.SIGMA:study.SIGMA_SHA,study.PRE:PREFLIGHT,
            base.DEST/'evaluation.json':BASELINE,
            **{study.RUN/f'detector_v4_{v}.pt':h for v,h in study.WEIGHTS.items()}}
    for path,h in pins.items():
        data.checked(path,h)
    reg = study.verify()
    sigmas,original = study.pins()
    pre,decision = io.read(study.PRE),io.read(study.DECISION)
    result = study.compare(pre['frames'],original,sigmas,reg['inherited_rules'])
    if (decision['status']!='BLOCKED_AT_D_TRAIN' or decision['preflight_sha256']!=PREFLIGHT or
            pre['registration_sha256']!=data.sha(study.REG) or pre['unit_sha256']!=data.sha(study.UNIT) or
            pre['weights']!=study.WEIGHTS or pre['sigma_uv_sha256']!=study.SIGMA_SHA or
            pre['sigma']!=sigmas or pre['result']!=result):
        raise PermissionError('pinned decision, candidate or reproduction mismatch')
    require_exact_exception(result)
    old,new = (result['paired'][DOMAIN][v]['clear_tcp']['p50_m'] for v in ('v41','v42'))
    return sigmas,dict(authorization='Explicit user authorization after reviewing the pinned failed preflight. '
        'Waive only Main RGB-D p50_not_worse for this single frozen D_cal execution. This is not a change '
        'to the protocol, G0-G6, solver, detector, sigma_uv or the historical preflight decision.',
        exception=dict(domain=DOMAIN,item=ITEM,v41_m=old,v42_m=new,increase_um=(new-old)*1e6),
        original_decision=decision,decision_sha256=data.sha(study.DECISION),v42_delivery_sha256=SEAL,
        v41_delivery_sha256=study.DELIVERY,sha256={p.relative_to(data.REPO).as_posix():h for p,h in pins.items()},
        runner_sha256=data.sha(Path(__file__)),preflight_checks=result['checks'],split='D_cal',
        executions=1,episodes=40,all_frames=670,loaded_frames=460,weights=study.WEIGHTS,
        method='Single v4.2 forward pass per exposure/domain, no gradient or refit. Read archived v4.1 '
        'rows for the same episode/frame ID; compare each cohort and its common accepted clear subset. '
        'Coverage includes both total and clear-only denominators. Errors and signed camera axes use '
        'accepted clear frames; abstentions have no assigned error. Signed delta is estimate minus truth.',
        hard_stop='D_cal',release_dval=False,release_h1=False)


def compare_cohort(previous,current):
    before = {study.key(r):r for r in previous}
    if (len(before)!=len(previous) or len(current)!=len(before) or
            {study.key(r) for r in current}!=set(before)):
        raise ValueError('duplicate or missing paired exposure')
    transitions = Counter()
    outcomes = Counter()
    errors = {'v41':[],'v42':[],'v42_minus_v41':[]}
    for r in current:
        a = before[study.key(r)]
        if (a['loaded'],a['visibility'])!=(r['loaded'],r['visibility']):
            raise ValueError('scoring cohort changed between versions')
        transitions[a['reason']+' -> '+r['reason']] += 1
        key = ('accept' if a['accepted'] else 'reject')+' -> '+('accept' if r['accepted'] else 'reject')
        outcomes[key] += 1
        if a['accepted'] and r['accepted'] and r['visibility']=='coarse_clear':
            x,y = a['error_m']*1000,r['error_m']*1000
            errors['v41'].append(x)
            errors['v42'].append(y)
            errors['v42_minus_v41'].append(y-x)
    return dict(n_pairs=len(current),acceptance_transitions=outcomes,reason_transitions=transitions,
                common_accepted_clear_tcp_mm={k:base.dist(e) for k,e in errors.items()})


def summarize(rows,baseline,expected_keys):
    if set(rows)!=set(base.DOMAINS) or set(baseline['frames'])!=set(rows):
        raise ValueError('incomplete domains')
    paired,groups = {},{}
    for group,(n,clear,blocked) in dict(all=(670,643,27),loaded=(460,451,9)).items():
        rs = {k:[r for r in domain if group=='all' or r['loaded']] for k,domain in rows.items()}
        groups[group] = base.groups(rs)
        paired[group] = {}
        for k,g in groups[group].items():
            if (g['frames'],g['clear'],g['blocked'])!=(n,clear,blocked) or {study.key(r) for r in rs[k]}!=expected_keys[group]:
                raise ValueError(f'unregistered {group}/{k} population')
            old = [r for r in baseline['frames'][k] if group=='all' or r['loaded']]
            pair = compare_cohort(old,rs[k])
            prior = baseline[group][k]
            paired[group][k] = dict(v41=prior,clear_accepted_change=g['clear_accepted']-prior['clear_accepted'],
                                    clear_coverage_change_pp=100*(g['clear_coverage']-prior['clear_coverage']),**pair)
    return dict(**groups,paired_v41=paired,all_27_rejected={k:g['blocked_rejected']==27 for k,g in groups['all'].items()},
                loaded_9_rejected={k:g['blocked_rejected']==9 for k,g in groups['loaded'].items()})


@torch.inference_mode()
def main():
    if study.DEST.exists():
        raise FileExistsError(f'one-shot evaluation already reserved: {study.DEST}')
    sigmas,registration = authorize()
    base.bind('D_cal')
    torch.set_num_threads(2)
    nets,fit,_,support = base.models()
    if fit['weights']!=study.WEIGHTS or any(net.training for net in nets.values()):
        raise ValueError('unfrozen inference')
    reader = study.v42.Reader(io.cutter(study.CACHE.parent),support['features'])
    baseline = io.read(data.checked(base.DEST/'evaluation.json',BASELINE))
    study.DEST.mkdir(exist_ok=False)
    reg = study.DEST/'registration.json'
    io.write(reg,registration)
    episodes = data.split_manifest('D_cal')
    if len(episodes)!=40 or {e['index'] for e in episodes}!=set(range(40)) or any(e['split']!='D_cal' for e in episodes):
        raise ValueError('unexpected D_cal episode set')
    manifest_keys = {'all':set(),'loaded':set()}
    for e in episodes:
        for i,f in enumerate(e['frames']):
            key = (e['index'],f['name'])
            if Path(f['name']).name!=f['name'] or key in manifest_keys['all']:
                raise ValueError('invalid or duplicated exposure')
            manifest_keys['all'].add(key)
            if i>=e['reference']:
                manifest_keys['loaded'].add(key)
    if (len(manifest_keys['all']),len(manifest_keys['loaded']))!=(670,460):
        raise ValueError('unexpected D_cal frame counts')
    rows = base.evaluate(episodes,nets,reader,sigmas)
    report = summarize(rows,baseline,manifest_keys)
    io.write(study.DEST/'evaluation.json',dict(registration_sha256=data.sha(reg),v41_evaluation_sha256=BASELINE,
        episode_frame_fingerprints={e['index']:io.fingerprint(e['frames']) for e in episodes},
        **report,frames=rows,hard_stop='D_cal',release_dval=False,release_h1=False))
    print('Frozen D_cal complete; blocked checks:',report['all_27_rejected'],flush=True)


if __name__=='__main__':
    main()
