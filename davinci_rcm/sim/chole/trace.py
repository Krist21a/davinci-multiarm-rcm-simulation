"""Fixed simulator regression inputs in local mm. No reads of the scoring channel."""

import numpy as np
from davinci_rcm.safety import Action, JawAction, control_context
from davinci_rcm.kinematics import ARMS
from .robot import HOME, Dock
from . import shears


def moves(dock, which="release"):
    q = [p.copy() for p in dock.initial]

    def point(i):
        return dock.fk(i, q[i]).tip

    def line(frames, targets, fire=False, eased=False):
        start = {i: (q[i] if i == 3 else point(i)) for i in targets}
        for t in range(1, frames + 1):
            commands = []
            u = t / frames
            if eased:
                u = u * u * (3.0 - 2.0 * u)
            for i, target in targets.items():
                goal = start[i] + (np.array(target) - start[i]) * u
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
                "tear": [0.012, 0.107, 0.061],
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
                    # Oblique pull on one side to unload a single tooth rail.
                    target = point(i) + ([-.05, .05, .105] if i == 0 else [.006, .107, .061])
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
        # Fixed operator inputs. Back out along the tool before traversing
        # to the next bite. Every sample is a separate guarded command.
        targets = [
            (-11.9, -3.87, -1.36), (-9.0, -3.71, 0.13), (-6.0, -3.67, 0.33),
            (-3.5, -3.59, 0.45), (-1.0, -3.46, 0.51), (3.0, -3.67, 0.84),
            (7.0, -3.49, 1.08), (11.0, -3.05, 1.16), (15.0, -3.11, 1.48),
            (18.0, -3.59, 1.82),
        ]
        for index, target in enumerate(targets):
            if index:
                pull = point(1) - 3.2 * dock.fk(1, q[1]).basis[:, 1]
                yield from line(9, {1: pull}, eased=True)
                ready = target - 3.2 * dock.fk(1, q[1]).basis[:, 1]
                opening = shears.stroke(0.0, shears.OPEN)
                jog = line(len(opening), {1: ready}, eased=True)
                for commands, a in zip(jog, opening, strict=True):
                    yield commands + [JawAction("psm2", float(a))]
            yield from line(11 if index else 21, {1: target}, eased=True)
            for a in shears.stroke(shears.OPEN, 0.0):
                yield [JawAction("psm2", float(a))]
            yield from line(2, {})
        yield from line(40, {1: [11.0, -13.0, 10.0]}, eased=True)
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


def pursue(backend, dock, commands, which):
    """Track contact-probe setpoints from encoders after a physical stop.

    Keep the original release and overload scripts completely open loop.
    """
    if which not in ("contact", "injury", "spill", "critical", "duct") or not commands:
        return commands
    q, _ = dock.decode(backend.observe().joint_positions)
    out = []
    for action in commands:
        i = ARMS.index(action.arm)
        if isinstance(action, Action) and i < 3:
            target = np.array(action.target)
            distance = np.linalg.norm(dock.fk(i, target).tip - dock.fk(i, q[i]).tip)
            if distance > 1.08:
                action = Action(action.arm, tuple(q[i] + (target - q[i]) * (1.08 / distance)))
        out.append(action)
    return out


def trace(backend, which):
    dock = Dock(backend.settings.kit)
    it = iter(moves(dock, which))
    while True:
        with control_context():
            commands = pursue(backend, dock, next(it, None), which)
        if commands is None:
            break
        decision, applied = dispatch(backend, commands)
        yield commands, decision, applied
        if not decision.allowed:
            break
