"""Fixed simulator regression inputs in local mm. No reads of the scoring channel."""

import numpy as np
from davinci_rcm.safety import Action, JawAction, control_context
from davinci_rcm.kinematics import ARMS
from .robot import HOME, Dock


def moves(dock, which="release"):
    q = [p.copy() for p in dock.initial]

    def point(i):
        return dock.fk(i, q[i]).tip

    def line(frames, targets, fire=False):
        start = {i: (q[i] if i == 3 else point(i)) for i in targets}
        for t in range(1, frames + 1):
            commands = []
            for i, target in targets.items():
                goal = start[i] + (np.array(target) - start[i]) * (t / frames)
                q[i] = goal if i == 3 else dock.solve(i, q[i], goal)
                if i < 3 and np.linalg.norm(goal - point(i)) > 0.051:
                    raise ValueError(f"Cannot reach simulated mark {goal}, actual {point(i)}")
                commands.append(Action(ARMS[i], tuple(map(float, q[i]))))
            if fire:
                commands.append(JawAction("psm2", 0.0))
            yield commands

    if which == "bite":
        yield from line(31, {3: [-5.9, -1.3, 0.089]})
        yield from line(22, {0: HOME[0] + [-1.17, 1.6, 1.46]})
        for a in np.linspace(0.058, 0.019, 14):
            yield [JawAction("psm1", float(a))]
        yield from line(14, {})
        for a in np.linspace(0.019, 0.52, 16):
            yield [JawAction("psm1", float(a))]
        yield from line(30, {0: HOME[0] + [-7.0, 2.1, 3.4]})
        yield from line(25, {})
        return
    if which == "contact":
        yield from line(25, {1: [-4.0, -9.0, -9.4], 3: [-1.04, 1.95, 0.088]})
        yield from line(18, {1: [-4.0, -9.0, -12.38]})
        yield from line(16, {1: [-1.8, -9.6, -11.74]})
        yield from line(8, {})
        yield from line(24, {1: [-5.0, -12.0, 3.0]})
        yield from line(26, {1: [-0.3, -5.0, 10.8], 3: [-0.72, 1.1, 0.09]})
        yield from line(22, {1: [-0.3, -2.14, 10.8]})
        yield from line(18, {1: [1.55, -2.53, 10.4]})
        yield from line(6, {})
        yield from line(23, {1: [-1.0, -10.0, 10.0]})
        yield from line(26, {})
        return
    if which == "spill":
        yield from line(30, {3: [-1.1, 2.95, 0.089], 1: [-7.5, -11.4, -7.0]})
        yield from line(16, {1: [-7.5, -12.2, -15.4]})
        yield from line(22, {1: [-9.0, -16.0, 1.6]})
        yield from line(19, {1: [-5.0, -9.0, 3.0]})
        yield from line(28, {1: [-0.3, -1.6, 11.0]}, True)
        yield from line(29, {1: [7.0, -15.0, 7.0]})
        yield from line(67, {})
        return
    if which == "injury":
        yield from line(33, {1: [-4.0, -9.0, -14.2]})
        yield from line(23, {1: [-5.0, -12.0, 2.0]})
        yield from line(22, {1: [-5.0, -9.0, 3.0]})
        yield from line(28, {1: [-0.3, -1.6, 11.0]}, True)
        yield from line(31, {1: [2.0, -13.0, 8.0]})
        yield from line(45, {3: [-0.9, 0.6, 0.08]})
        return
    if which == "critical":
        yield from line(48, {1: [-18.0, -16.0, 1.0]})
        return
    if which == "duct":
        yield [JawAction("psm1", 0.42)]
        yield from line(55, {0: [-32.0, -16.0, -10.0]})
        return
    if which in ("tear", "slip", "prior_pull", "spread_pull"):
        direction = np.array(
            {
                "tear": [0.067, 0.103, 0.04],
                "slip": [-0.01, 0.018, 0.114],
                "prior_pull": [0.0, 0.107, 0.061],
                "spread_pull": [0.0, 0.107, 0.061],
            }[which]
        )
        for _ in range(170):
            commands = []
            for i in (0, 2):
                target = point(i) + direction
                if which == "spread_pull":
                    target[0] += (i - 1) * 0.022
                q[i] = dock.solve(i, q[i], target, 3)
                commands.append(Action(ARMS[i], tuple(map(float, q[i]))))
            yield commands
        return
    if which == "grasp":
        yield [JawAction("psm1", 0.058), JawAction("psm3", 0.058)]
    yield from line(20, {})
    yield from line(
        40, {0: HOME[0] + [-1.84, 3.0, 2.48], 2: HOME[2] + [0.48, 1.12, 1.8], 3: [-0.5, -0.28, 0.08]}
    )
    if which == "grasp":
        yield from line(18, {})
        yield [JawAction("psm1", 0.58)]
        yield from line(39, {0: HOME[0] + [-6.0, 4.0, 4.0]})
        yield from line(40, {})
        return
    if dock.kit == "scissors":
        for x in [-11.9, -9.0, -6.0, -3.5, -1.0, 3.0, 7.0, 11.0, 15.0, 18.0]:
            yield from line(14, {1: [x, -3.87, (-1.36 if x < -11.0 else 0.77 + 0.064 * x)]})
            yield [JawAction("psm2", 0.0)]
            yield from line(5, {})
            if x < 18.0:
                yield [JawAction("psm2", 0.56)]
        yield from line(34, {1: [11.0, -13.0, 10.0]})
        return
    yield from line(12, {1: [-13.5, -5.0, 0.0]})
    yield from line(128, {1: [20.0, -5.0, 3.0], 3: [1.0, 0.48, 0.08]}, True)
    yield from line(10, {1: [19.0, -4.16, 2.5]})
    yield from line(78, {1: [-13.0, -4.16, -0.4]}, True)
    yield from line(36, {1: [-4.0, -14.0, 12.0], 3: [0.0, 0.0, 0.08]})
    yield from line(29, {0: HOME[0] + [-2.0, 5.0, 3.6], 2: HOME[2] + [0.72, 3.0, 2.8]})


def dispatch(backend, commands):
    applied = [False] * 4
    last = None
    for action in commands:
        last = backend.apply_action(action)
        if not last.allowed:
            break
        applied[ARMS.index(action.arm)] = True
    result = backend.step()
    return (result if last is None or not result.allowed else last), applied


def trace(backend, which):
    dock = Dock(backend.settings.kit)
    it = iter(moves(dock, which))
    while True:
        with control_context():
            commands = next(it, None)
        if commands is None:
            break
        decision, applied = dispatch(backend, commands)
        yield commands, decision, applied
        if not decision.allowed:
            break
