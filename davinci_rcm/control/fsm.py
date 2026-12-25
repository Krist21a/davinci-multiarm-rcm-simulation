"""Vision-only cut supervisor. The motion adapter here targets the offline rail."""

from collections import Counter, deque
from collections.abc import Mapping
from enum import Enum
from math import atan2, degrees

from ..kinematics.rcm import number
from ..paths import Assets
from ..perception import PerceptionResult, Status
from ..safety import Action, JawAction, SafetyDecision, control_context
from .policy import BilateralPolicy, RETRACTORS, pose


class S(Enum):
    INIT = "初始化"
    LOCALIZE = "视觉定位"
    GRASP = "建立抓持"
    EXPOSE = "组织暴露"
    ALIGN = "切割对准"
    CUT = "切割执行"
    OCCLUDED = "遮挡暂停"
    CLEAR_VIEW = "让开观察"
    RETRACT_ADJUST = "牵拉调整"
    CAMERA_ADJUST = "相机调整"
    RELOCALIZE = "重新定位"
    RESUME = "恢复执行"
    DONE = "完成"
    FAILED = "失败停止"


TERMINAL = frozenset((S.DONE, S.FAILED))
SLIPS = {"slip_psm1", "slip_psm3", "slip_both"}
PARK_M = .031


class CutTaskFSM:
    """One command at most per tick. No world handle or selectable truth mode."""

    def __init__(self, *, root=None):
        cfg = Assets(root).config("task/cut_task.json")
        self.budget = cfg["budgets"]
        self.wait = cfg["view"]["occlusion_wait_ticks"]
        cut = cfg["cut"]
        self.target = cut["length_m"]
        self.advance = cut["advance_m"]
        self.back = cut["clear_back_m"]
        self.tolerance = cut["align_tolerance_m"]
        self.angle = cut["vision_axis_tolerance_deg"]
        self.pull = BilateralPolicy(cut["retract_step_m"], self.budget["retract_adjust_attempts"])
        self.state = S.INIT
        self.path = [self.state]
        self.reason = None
        self.ticks = self.age = 0
        self.attempts = Counter()
        self.cutting = self.handover = self.withdrawal = False
        self._pending = deque()
        self._awaiting = None
        self._resume = S.LOCALIZE
        self._reseated = self._transferring = False
        self._pull_origin = None

    def _go(self, state):
        self.state = state
        self.path.append(state)
        self.age = 0

    def fail(self, reason):
        self.reason = reason
        self._go(S.FAILED)

    def tick(self, vision: PerceptionResult, encoders: Mapping[str, float], support: SafetyDecision,
             last: SafetyDecision) -> Action | JawAction | None:
        """Inputs are current optics, named joint positions and enum-level interlocks."""
        with control_context():
            if self.state in TERMINAL:
                return None
            self.ticks += 1
            self.age += 1
            if type(last) is not SafetyDecision or type(support) is not SafetyDecision:
                return self.fail("missing_reading")
            if (type(last.allowed) is not bool or type(support.allowed) is not bool
                    or last.allowed != (last.code == "ok") or support.allowed != (support.code == "ok")):
                return self.fail("invalid_interlock")
            if not last.allowed:
                return self.fail(last.code)
            if not support.allowed and support.code not in SLIPS | {"low_tension"}:
                return self.fail(support.code)
            if self.ticks > self.budget["total_ticks"]:
                return self.fail("tick_budget")
            if type(vision) is not PerceptionResult:
                return self.fail("missing_vision")
            try:
                if not all(number(encoders[key]) for key in (
                        "psm1_joint7", "psm3_joint7", "psm2_joint7", "psm2_joint10",
                        "psm2_joint11", "psm1_joint10", "psm3_joint10", "ecm_insertion_joint")):
                    return self.fail("invalid_encoder")
                return self._decide(vision, encoders, support)
            except (KeyError, TypeError, ValueError, OverflowError):
                return self.fail("invalid_input")

    def _view(self, v, q):
        """Handle complete occlusion separately from a missing front in a visible field."""
        seen = v.status is Status.VALID
        front_hidden = (v.tool_visible and v.tissue_visible and not seen
                        and self._resume not in (S.LOCALIZE, S.GRASP))
        if self.state is S.CAMERA_ADJUST:
            if seen:
                return self._go(S.RESUME)
            if self.attempts[S.CAMERA_ADJUST] >= self.budget["camera_adjust_attempts"]:
                return self.fail("camera_exhausted")
            self.attempts[S.CAMERA_ADJUST] += 1
            return pose("ecm", q["ecm_insertion_joint"], self.attempts[S.CAMERA_ADJUST])
        if seen:
            self.attempts[S.CLEAR_VIEW] = 0
            return self._go(S.RESUME)
        if not front_hidden:
            if self.state is not S.OCCLUDED:
                return self._go(S.OCCLUDED)
            if self.age >= self.wait:
                self._go(S.CAMERA_ADJUST)
            return None
        if self.state is not S.CLEAR_VIEW:
            return self._go(S.CLEAR_VIEW)
        self.attempts[S.CLEAR_VIEW] += 1
        attempt = self.attempts[S.CLEAR_VIEW]
        if attempt > self.budget["clear_view_attempts"]:
            return self.fail("clear_view_exhausted")
        if attempt <= 2:
            closed = q["psm2_joint10"] == q["psm2_joint11"] == 0
            distance = max(PARK_M, q["psm2_joint7"] - self.back)
            return pose("psm2", PARK_M if closed and attempt == 2 else distance)
        if self.attempts[S.CAMERA_ADJUST] < self.budget["camera_adjust_attempts"]:
            self.attempts[S.CAMERA_ADJUST] += 1
            return pose("ecm", q["ecm_insertion_joint"], self.attempts[S.CAMERA_ADJUST])

    def _recover(self, support, q):
        if q["psm2_joint10"] or q["psm2_joint11"]:
            return self.fail("open_cutter_at_regrasp")
        if self._pending:
            if abs(q["psm2_joint7"] - PARK_M) > 1e-8:
                return self.fail("cutter_not_parked")
            if (self._transferring and self._pending[0].arm == "psm1"
                    and support.code in ("slip_psm3", "slip_both")):
                return self.fail("handover_failed")
            return self._pending.popleft()
        if support.code not in SLIPS:
            if self._transferring:
                self.handover = True
                self._transferring = False
            self._reseated = False
            self._resume = S.EXPOSE
            return self._go(S.RESUME)
        if self.attempts[S.RELOCALIZE] >= self.budget["relocalize_attempts"]:
            return self.fail("relocalization_exhausted")
        self.attempts[S.RELOCALIZE] += 1
        if not self._reseated:
            arm = "psm3" if support.code == "slip_psm3" else "psm1"
            self._reseated = True
            self._pending.extend((JawAction(arm, .5), self.pull.reseat(arm, q), JawAction(arm, 0.)))
            return pose("psm2", PARK_M)
        if support.code == "slip_psm3" or self.handover:
            return self.fail("regrasp_failed")
        # Preserve the two-grip interlock. PSM3 takes the primary side and
        # PSM1 must re-establish the other side before the cutter can move.
        self._transferring = True
        for arm, yaw in (("psm3", -1.), ("psm1", 1.)):
            self._pending.extend((JawAction(arm, .5), pose(arm, q[arm + "_joint7"], yaw),
                                  JawAction(arm, 0.)))
        return self._pending.popleft()

    def _grasp(self, q):
        for arm in RETRACTORS:
            if q[arm + "_joint10"] > 0:
                return JawAction(arm, 0.)
        return self._go(S.EXPOSE)

    def _decide(self, v, q, support):
        s = self.state
        if s is S.INIT:
            return self._go(S.LOCALIZE)
        if s is S.LOCALIZE:
            if v.status is Status.VALID:
                self._go(S.GRASP)
            elif self.age >= self.budget["localize_ticks"]:
                self._go(S.CAMERA_ADJUST)
            return None
        if s in (S.OCCLUDED, S.CLEAR_VIEW, S.CAMERA_ADJUST):
            return self._view(v, q)
        if s is S.RESUME:
            return self._go(self._resume)
        if v.status is not Status.VALID:
            self._resume = S.ALIGN if s is S.CUT else s
            if not self.cutting and s in (S.GRASP, S.EXPOSE):
                return self._go(S.OCCLUDED)
            return self._view(v, q)
        if s is S.GRASP:
            return self._grasp(q)
        if s is S.RELOCALIZE:
            return self._recover(support, q)
        if support.code in SLIPS:
            self._pending.clear()
            return self._go(S.RELOCALIZE)
        if s is S.RETRACT_ADJUST:
            if self._pending:
                return self._pending.popleft()
            if support.allowed:
                self._resume = S.ALIGN
                return self._go(S.RESUME)
            used = self.attempts[s]
            if used >= self.pull.attempts:
                return self.fail("retraction_exhausted")
            if self._pull_origin is None:
                self._pull_origin = {a: q[a + "_joint7"] for a in RETRACTORS}
            self._pending.extend(self.pull.adjust(support, q, used, self.handover,
                                                  origin=self._pull_origin))
            self.attempts[s] += 1
            return self._pending.popleft()
        if support.code == "low_tension":
            return self._go(S.RETRACT_ADJUST)
        if s is S.EXPOSE:
            return self._go(S.ALIGN)
        if s not in (S.ALIGN, S.CUT):
            return self.fail("invalid_state")
        return self._align_or_cut(v, q)

    def _align_or_cut(self, v, q):
        s = self.state
        if (abs(degrees(atan2(v.direction[1], v.direction[0]))) > self.angle
                or v.uncertainty_m > self.tolerance):
            return self.fail("unreliable_alignment")
        if self._awaiting is not None:
            if v.front_m <= self._awaiting:
                if self.age >= self.budget["align_ticks"]:
                    return self.fail("no_visual_progress")
                return None
            self._awaiting = None
        closed = q["psm2_joint10"] == q["psm2_joint11"] == 0
        if v.front_m >= self.target - 1e-12:
            if not self.cutting or not closed:
                return self.fail("unconfirmed_closure")
            if self.withdrawal:
                if abs(q["psm2_joint7"] - PARK_M) > 1e-8:
                    return self.fail("withdrawal_failed")
                return self._go(S.DONE)
            self.withdrawal = True
            return pose("psm2", PARK_M)
        if self.withdrawal:
            return self.fail("lost_confirmation")
        if self.age > self.budget["align_ticks"]:
            return self.fail("alignment_exhausted")
        error = min(self.target, v.front_m + self.advance) - v.tip_m
        if s is S.ALIGN:
            if closed:
                return JawAction("psm2", .5)
            if abs(error) > v.uncertainty_m + 1e-12:
                return pose("psm2", q["psm2_joint7"] + error)
            return self._go(S.CUT)
        if closed or abs(error) > v.uncertainty_m + 1e-12:
            return self._go(S.ALIGN)
        self.cutting = True
        self._awaiting = v.front_m
        self._go(S.ALIGN)
        return JawAction("psm2", 0.)
