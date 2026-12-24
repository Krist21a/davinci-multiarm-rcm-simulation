"""Opt-in live integration test. No dataset, archived trial, or saved scene is touched."""
import argparse
from pathlib import Path
import time

import numpy as np

from console import AUX, CUT, LEFT, VIEW, Console
from controls import Keys
from session import DEFAULT_EXE, dedicated, listening, load


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def exercise(c):
    keys = Keys()
    keys.enable()
    durations = []

    def tick(*buttons):
        for key in buttons:
            keys.press(key)
        cmd = keys.poll()
        for key in buttons:
            keys.release(key)
        start = time.monotonic()
        frame = c.tick(cmd)
        durations.append(time.monotonic() - start)
        check(not frame.fault, frame.fault)
        return frame

    check(c.last.image.size == (640, 480) and np.std(c.last.image) > 1, 'missing ECM image')
    check(not c.counts and all(c.opened.values()), 'initial instruments')
    check(tick('h') is c.last and c.opened[CUT], 'paused input')
    f = tick('space', 'f', '2')
    check(c.held(LEFT) and not c.held(AUX), 'manual left grasp')
    for _ in range(45):
        f = tick()
        if f.assist == '自动 · 稳持':
            break
    check(c.held(AUX) and f.strain >= f.low and c.remaining < c.w.cfg['budgets']['retract_adjust_attempts'],
          'assisted traction')
    print('Contact nodes', f.counts, 'central strain', round(f.strain, 5), flush=True)
    progress = []
    for _ in range(6):
        for _ in range(23):
            if f.offset >= (.45 if f.target_mm - f.cut_mm <= 1.01 else 1.65):
                break
            f = tick('o')
        check(f.opened[CUT], 'cutter should be open before H')
        tick('h')
        for _ in range(4):
            f = tick()
        check(not f.opened[CUT] and not f.torn, 'closure or tear')
        progress.append(f.cut_mm)
        if f.cut_mm >= f.target_mm:
            break
        f = tick('h')
    print('Model continuity (mm)', progress, 'torn', f.torn, flush=True)
    check(np.isclose(f.cut_mm, f.target_mm), 'manual cutting exercise missed target row')
    tick('f', '3')
    for _ in range(3):
        f = tick()
    check(not f.counts and np.allclose(c.stats[AUX]['target'], c.rest), 'release and return')
    before = dict(c.tips)
    up = c.rotation[:, 1]
    f = tick('w', 'i')
    for arm in (LEFT, CUT):
        check((c.tips[arm] - before[arm]) @ up > .0002, 'same-tick upward motion ' + arm)
    tick('tab', 'q', 'u')
    for arm in (LEFT, CUT):
        check(c.w._tool_q(arm)[0][3] < -.01, 'wrist roll ' + arm)
    view = np.array(c.stats[VIEW]['target'])
    tick('4')
    check(not np.allclose(c.stats[VIEW]['target'], view), 'ECM tracking')
    tick('6', 'c')
    check(np.allclose(c.stats[VIEW]['target'], view) and c.last.fov == 14, 'ECM reset and zoom')
    keys.blur()
    previous = c.last
    check(tick('o', 'h', '2') is previous, 'blur must freeze all motion')
    print('Checks passed. Median update %.0f ms, slowest %.0f ms' %
          (1000*np.median(durations), 1000*max(durations)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, default=DEFAULT_EXE)
    p.add_argument('--port', type=int, default=25670)
    args = p.parse_args()
    with dedicated(args.exe, args.port) as session:
        exercise(Console(load(session)))
    check(not any(listening(i) for i in (args.port, args.port+20)), 'ports still occupied')


if __name__ == '__main__':
    main()
