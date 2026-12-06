"""The same four blank RGB-D requests/channels as v3.1, now on the v3.6 executables."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    import s2c_protocol_v3_7 as c
    c.start('smoke')
    assert Path(sys.executable).resolve()==(c.ROOT/'.venv/Scripts/python.exe').resolve()
    import s2c_preflight_v3_7 as pre
    import s2c_smoke_v3_1 as checks
    import run_stage2_s2c_closed_loop_v3_7 as runner
    def observation(state,reference,tick):
        row=checks.observation(state,reference,tick)
        if state=='WORK':
            row.update(closed=True,tag='entrance_work_ref' if reference else 'work_entrance',prior_mm=None)
        return row
    wake={}
    def check(call,mode):
        ack=call({'wake':True})
        assert type(ack) is dict and set(ack)=={'awake'} and ack['awake'] is True
        wake[mode]=ack
    @contextmanager
    def channel(mode):
        with pre.channel(mode) as (p,ack):
            check(p.ask,mode);yield p,ack
    class Pipe(runner.Pipe):
        def start(self):
            ack=super().start();check(self.request,'live');return ack
    rows=[c.bind(checks.channel_result,observation=observation)(SimpleNamespace(channel=channel),mode) for mode in ('ready','timing','pair')]
    rows.append(c.bind(checks.live_result,observation=observation)(SimpleNamespace(Pipe=Pipe)))
    for r in rows:r['wake_ack']=wake[r['mode']]
    c.record_smoke(dict(passed=True,channels=rows,live_attempts=0,real_images=0,seeds_consumed=0))


if __name__=='__main__':main()
