"""Reserved for SafetyShield and collision, RCM and grasp checks."""


class TruthReadInControl(RuntimeError):
    """A control path attempted to access scorer-only simulation truth."""
