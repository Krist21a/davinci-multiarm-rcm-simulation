"""The same four blank RGB-D requests/channels as v3.1, now on the v3.3 executables."""
from pathlib import Path
import sys


def main():
    import s2c_protocol_v3_3 as c
    c.start('smoke')
    assert Path(sys.executable).resolve()==(c.ROOT/'.venv/Scripts/python.exe').resolve()
    import s2c_preflight_v3_3 as pre
    import s2c_smoke_v3_1 as checks
    import run_stage2_s2c_closed_loop_v3_3 as runner
    rows=[checks.channel_result(pre,mode) for mode in ('ready','timing','pair')]
    rows.append(checks.live_result(runner))
    c.record_smoke(dict(passed=True,channels=rows,live_attempts=0,real_images=0,seeds_consumed=0))


if __name__=='__main__':main()
