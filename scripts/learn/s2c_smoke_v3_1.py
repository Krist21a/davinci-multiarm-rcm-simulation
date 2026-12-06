"""Closed-loop v3.1 synthetic transport smoke. No datasets, actuators or episode dispatch."""
import math
from pathlib import Path
import sys


def observation(state,reference,tick):
    return dict(state=state,reference=reference,epoch=0,tick=tick,
        K=[1280.,960.,640/math.tan(math.radians(35.)),10.],
        R=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],t=[0.,0.,0.])


def json_safe(value):
    if value is None or type(value) in (bool,int,str):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(json_safe(v) for v in value)
    if type(value) is dict:
        return all(type(k) is str and json_safe(v) for k,v in value.items())
    return False


def require_json(value,name):
    assert json_safe(value),name+' is not JSON primitive safe'


def check_identity(row,state,tick):
    assert (row.get('state'),row.get('epoch'),row.get('tick'))==(state,0,tick),'response identity mismatch'


def check_ack(ack,mode):
    require_json(ack,'channel ack')
    assert ack.get('ready') is True
    assert ack.get('mode')==mode
    assert ack.get('legacy_comparator')==(mode=='pair')
    assert ack.get('synthetic_warmups')==5
    assert type(ack.get('pid')) is int and ack['pid']>0


def check_pair_audit(ack):
    audit=ack.get('hit_pixel_audit')
    assert type(audit) is list and len(audit)==3
    keys=('local_max_abs_m','side_max_abs','depth_max_abs_m')
    for row in audit:
        assert row.get('visible_pixels',0)>=10
        assert row.get('calls',0)>0 and row.get('refused_batches',1)<row['calls']
        assert row.get('disagreements')==0
        assert row.get('jaw_signs')
        assert max(float(row[k]) for k in keys)<=1e-12


def channel_result(pre,mode):
    with pre.channel(mode) as (p,ack):
        check_ack(ack,mode)
        p.image[:]=0;p.depth[:]=0
        if mode=='ready':
            obj=observation('HOLD',True,1)
            row=p.ask(dict(observation=obj,family='ready'))
            check_identity(row,'HOLD',1)
            assert row.get('raw_action')=='missing'
            assert row.get('staging') is None
        elif mode=='timing':
            obj=observation('WORK',True,1)
            row=p.ask(dict(observation=obj,family='work'))
            check_identity(row,'WORK',1)
            assert row.get('raw_action')=='work'
            assert row.get('tool') is None and row.get('chart') is None
            assert row.get('pose_accepted') is False
        else:
            obj=observation('WORK',False,1)
            row=p.ask(dict(observation=obj,family='work'))
            check_identity(row,'WORK',1)
            for side in ('new','old'):
                assert row[side].get('accepted') is False
                assert row[side].get('reason')=='insufficient_visible_features'
            check_pair_audit(ack)
        require_json(row,mode+' response')
        responses=[dict(kind='observation',state=obj['state'],tick=1,response=row)]
    exit_code=p.proc.poll()
    assert exit_code==0
    return dict(mode=mode,ack=ack,launcher_pid=int(p.proc.pid),exit_code=exit_code,responses=responses)


def live_result(runner):
    pipe=runner.Pipe(0)
    responses=[]
    ack=None
    try:
        ack=pipe.start()
        require_json(ack,'live ack')
        assert ack.get('ready') is True and ack.get('warmups')==5
        pipe.image[:]=0;pipe.depth[:]=0
        cases=(('HOLD',{'missing'}),('WORK',{'work'}),('READ',{'UNCUT','BELOW_CERT','UNKNOWN'}))
        for tick,(state,allowed) in enumerate(cases,1):
            row=pipe.request(observation(state,True,tick))
            require_json(row,'live '+state+' response')
            check_identity(row,state,tick)
            assert row.get('raw_action') in allowed
            assert row.get('raw_action') not in ('schema','stale','inference_error')
            if state=='HOLD':
                assert row.get('staging') is None
            if state=='WORK':
                assert row.get('chart') is None and row.get('tool') is None
            responses.append(dict(kind='observation',state=state,tick=tick,response=row))
            commit=pipe.request({'commit':False,'tick':tick,'state':state})
            require_json(commit,'live '+state+' commit')
            assert commit=={'committed':False}
            responses.append(dict(kind='commit',state=state,tick=tick,response=commit))
    finally:
        pipe.close()
    exit_code=pipe.proc.poll()
    assert exit_code==0
    return dict(mode='live',ack=ack,launcher_pid=int(pipe.proc.pid),exit_code=exit_code,responses=responses)


def main():
    learn=Path(__file__).resolve().parent
    sys.path.insert(0,str(learn))
    import s2c_protocol_v3_1 as c
    boundary=c.start('smoke')
    assert boundary is not None
    assert Path(sys.executable).resolve()==(c.ROOT/'.venv/Scripts/python.exe').resolve(),'smoke must use the main .venv interpreter'
    import s2c_preflight_v3_1 as pre
    sys.path.insert(0,str(c.ROOT/'scripts/task'))
    import run_stage2_s2c_closed_loop_v3_1 as runner
    results=[]
    for mode in ('ready','timing','pair'):
        results.append(channel_result(pre,mode))
    results.append(live_result(runner))
    assert len(results)==4 and all(row['exit_code']==0 for row in results)
    for row in results:
        require_json(row,row['mode']+' result')
    c.record_smoke(dict(passed=True,channels=results,live_attempts=0,real_images=0,seeds_consumed=0))


if __name__=='__main__':
    main()
