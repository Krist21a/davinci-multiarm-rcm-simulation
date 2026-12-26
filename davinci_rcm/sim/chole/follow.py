"""An independent ECM pass. Only joint-space camera actions differ from release."""

from scipy.interpolate import PchipInterpolator
import numpy as np
from davinci_rcm.safety import Action, control_context
from .robot import Dock
from .trace import moves, dispatch, trace as fixed


def path():
    # Pitch and yaw in degrees, insertion in metres. The optical transform
    # still comes from the live encoder and the four-arm FK in the engine.
    keys = np.array(
        [
            [1, 0.0, 0.0, 0.080],
            [32, -1.45, 0.38, 0.082],
            [66, -3.18, 1.33, 0.086],
            [91, -2.58, 1.61, 0.0878],
            [150, 0.98, 1.43, 0.0885],
            [201, 4.08, 1.07, 0.086],
            [226, 3.62, 1.22, 0.0866],
            [278, -1.97, 1.42, 0.0883],
            [302, -2.02, 0.95, 0.086],
            [333, -0.63, -0.54, 0.078],
            [353, 0.0, -1.10, 0.075],
        ]
    )
    return PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)(np.arange(1, 354))


def trace(backend, which):
    if which != "follow":
        yield from fixed(backend, which)
        return
    assert backend.settings.kit == "hook"
    dock = Dock("hook")
    base = iter(moves(dock, "release"))
    for q in path():
        with control_context():
            commands = [a for a in next(base) if a.arm != "ecm"]
            commands.append(Action("ecm", tuple(map(float, q))))
        decision, applied = dispatch(backend, commands)
        yield commands, decision, applied
        if not decision.allowed:
            return
    assert next(base, None) is None
