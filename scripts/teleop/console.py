"""Interactive teleoperation of a synthetic sheet. This is separate from the benchmark FSM."""
from dataclasses import dataclass

import numpy as np

from controls import assistance, camera_step, manual
from session import optics, rgb
from simtools import matrix_to_np
from workspace import NV, NU, H

LEFT, CUT, AUX, VIEW = 'psm1', 'psm2', 'psm3', 'ecm'
TOOLS = LEFT, CUT, AUX
BASE_VIEW = (0., 4.9, .08)
ANGLES = (21, 14, 35)
NAMES = {LEFT: '左钳', CUT: '剪刀', AUX: '辅助钳', VIEW: '镜头'}


@dataclass
class Frame:
    image: object
    points: dict
    counts: dict
    opened: dict
    wrist: bool
    assist: str
    camera: str
    fov: int
    cut_mm: float
    target_mm: float
    strain: float
    low: float
    torn: int
    offset: float
    lateral: float
    message: str
    fault: str


class Console:
    def __init__(self, w):
        self.w = w
        self.wrist = False
        self.goal = 'off'
        self.follow = 'fixed'
        self.fov = 0
        self.settle = self.moves = 0
        self.remaining = w.cfg['budgets']['retract_adjust_attempts']
        self.message = self.fault = ''
        self.assist = '待命'
        self.cut_cfg = w.cfg['cut']
        self.min_nodes = w.cfg['grasp']['min_nodes']
        self.high = w.cfg['tension']['high_strain']
        self.opened = {}
        self.idle = 0
        # Only change rendering of the two TCP spheres. Keep all collision geometry intact.
        for arm in (LEFT, AUX):
            h = w.by.get(arm + '_tool_tip_visual')
            if h is not None:
                sim = w.sim
                prop = sim.getObjectSpecialProperty(h)
                sim.setObjectSpecialProperty(h, prop & ~sim.objectspecialproperty_renderable)
                sim.setObjectInt32Param(h, sim.objintparam_visibility_layer, 0)
        optics(w, ANGLES[self.fov])
        if not w.command(VIEW, *BASE_VIEW, n=0):
            raise RuntimeError('内窥镜初始取景被拒绝')
        for arm in TOOLS:
            if not self.jaw(arm, True):
                raise RuntimeError('初始开钳失败')
        w.steps(1)
        self.rest = np.array(w.target_of(AUX))
        # Stage only the manual grasper, open, close to the left material edge.
        target = w.nodes()[NV // 2, 1]
        if not w.command(LEFT, *w.rcm_command_for(LEFT, target), n=0):
            raise RuntimeError('左臂初始定位被拒绝')
        for _ in range(3):
            delta = target - w.truth.tcp(LEFT)
            if np.linalg.norm(delta) <= .00015:
                break
            if not self.translate(LEFT, delta):
                raise RuntimeError('左臂初始补偿被拒绝')
        if np.linalg.norm(target - w.truth.tcp(LEFT)) > .0003:
            raise RuntimeError('左钳未到达试片边缘')
        w.steps(2)
        self.sense()
        self.message = '左钳已对准片边，按 F 夹持'
        self.last = self.frame()

    def sense(self):
        w = self.w
        self.rotation, self.origin = w.camera()
        self.tips = {a: w.truth.tcp(a) for a in TOOLS}
        self.stats = {r['arm']: r for r in w.call('getRCMStats')}
        st = w.truth.tissue_stats()
        self.counts = dict(st.get('grasped') or {})
        self.strain = w.cut_line_tension()
        self.length = w.cut_length()
        self.torn = st['torn']
        t = w.cfg['tension']
        self.low = t['low_strain_after_cut_start'] if self.length > 0 else t['low_strain']
        n = w.nodes()
        row = min(round(self.length / H), NV - 1)
        self.front = n[row, NU // 2 - 1:NU // 2 + 1].mean(axis=0)
        self.edge = n[NV // 2, -2]
        self.end = n[round(self.cut_cfg['length_m'] / H), NU // 2 - 1:NU // 2 + 1].mean(axis=0)
        for a, s in self.stats.items():
            if (s['failures'] > w.refused_failures.get(a, 0) or not s['converged']
                    or not 0 <= s['max_drift_m'] <= 5e-4):
                self.fault = f'{a.upper()} 远心点或求解状态异常'
        if not st.get('exists') or not np.isfinite([self.strain, self.length, st['max_strain']]).all():
            self.fault = '试片状态异常'
        elif self.torn:
            self.fault = f'试片撕裂 · {self.torn} 条约束'
        elif self.length > self.cut_cfg['length_m'] + self.cut_cfg['max_overcut_m'] + 1e-12:
            self.fault = '切口已超出练习范围'
        elif self.strain > self.high:
            self.fault = '模型应变超限'
        if self.fault:
            w.hold()

    def project(self, point):
        x, y, z = self.rotation.T @ (point - self.origin)
        if z <= 0 or not np.isfinite((x, y, z)).all():
            return None
        return (self.w.W / 2 - self.w.f * x / z, self.w.H / 2 - self.w.f * y / z)

    def frame(self):
        d = (self.tips[CUT] - self.front) * 1000
        points = {k: self.project(p) for k, p in dict(self.tips, front=self.front, end=self.end).items()}
        mode = {'fixed': '定镜', 'field': '跟随双手', 'cut': '跟随剪刀', 'home': '回中'}[self.follow]
        return Frame(rgb(self.w), points, self.counts.copy(), self.opened.copy(), self.wrist,
                     self.assist, mode, ANGLES[self.fov], self.length * 1000,
                     self.cut_cfg['length_m'] * 1000, self.strain, self.low, self.torn,
                     float(d @ self.w.v), float(np.linalg.norm(np.cross(d, self.w.v))),
                     self.message, self.fault)

    def held(self, arm):
        return self.counts.get(arm, 0) >= self.min_nodes

    def jaw(self, arm, opening):
        w = self.w
        i = w.index[arm]
        if not w.call('setGrip', i, .5 if opening else 0.):
            self.message = NAMES[arm] + '开合被拒绝'
            return False
        self.opened[arm] = opening
        if arm != CUT:
            if opening:
                w.release(arm)
            else:
                count = w.call('tissueGrasp', i)
                if count is None or count < self.min_nodes:
                    w.release(arm)
                    self.message = NAMES[arm] + '未夹稳，张开后重新靠近'
                    return False
        self.message = NAMES[arm] + ('已张开' if opening else '已闭合')
        return True

    def translate(self, arm, delta):
        # Relative RCM correction cancels the curved instrument's nominal TCP offset.
        w = self.w
        tip = w.truth.tcp(arm)
        dq = np.subtract(w.rcm_command_for(arm, tip + delta), w.rcm_command_for(arm, tip))
        return w.command(arm, *(np.asarray(w.target_of(arm)) + dq), n=0)

    def hand(self, arm, keys):
        w = self.w
        forward = matrix_to_np(w.sim.getObjectMatrix(w.by[arm + '_tcp'], -1))[:, 2]
        dp, dr = manual(keys, arm == LEFT, self.wrist, self.held(arm), self.rotation, forward, -w.u)
        if np.any(dr):
            q, _ = w._tool_q(arm)
            q[3:] += dr
            ok = w.tool_command(arm, q, n=0)
        elif np.any(dp):
            ok = self.translate(arm, dp)
        else:
            return
        if not ok:
            self.message = NAMES[arm] + '运动被拒绝，请反向微调'

    def set_goal(self, key):
        self.goal = {'0': 'off', '1': 'grip', '2': 'auto', '3': 'release'}[key]
        self.moves = self.settle = 0
        self.assist = {'0': '已停止', '1': '夹持片边', '2': '自动牵拉', '3': '释放撤回'}[key]

    def auxiliary(self):
        if self.goal == 'off':
            return False
        w = self.w
        action = assistance(self.goal, self.held(LEFT), self.held(AUX), self.strain,
                            self.low, self.high, self.remaining)
        if self.settle:
            self.settle -= 1
            return True
        if action == 'wait':
            self.assist = '自动 · 等待左钳'
            return False
        if action == 'hold':
            self.assist = '自动 · 稳持' if self.goal == 'auto' else '已夹持'
            return False
        if action in ('stop', 'budget'):
            self.assist = '维持 · 请用 R 补拉' if action == 'budget' else '保护停止'
            return False
        self.moves += 1
        if action == 'release' or not self.opened[AUX] and not self.held(AUX):
            ok = self.jaw(AUX, True)
            self.assist = '张开钳口'
        elif action == 'retreat':
            ok = w.command(AUX, *self.rest, n=0)
            self.goal = 'off'
            self.assist = '已撤回'
        elif action == 'approach':
            delta = self.edge - self.tips[AUX]
            dist = np.linalg.norm(delta)
            self.assist = '靠近右片边'
            if dist <= .0002:
                ok = self.jaw(AUX, False)
                self.assist = '已夹持'
                self.settle = 2
                self.moves = 0
            elif self.moves <= 16:
                ok = self.translate(AUX, delta * min(1., .001 / dist))
            else:
                ok = False
        else:  # pull
            self.remaining -= 1
            self.assist = f'补拉 · 余 {self.remaining} 步'
            ok = self.translate(AUX, self.cut_cfg['retract_step_m'] * w.u)
            self.settle = 4
        if not ok:
            self.goal = 'off'
            self.assist = '动作被拒绝'
            self.message = '辅助已停止，请检查钳口与位置'
        return True

    def camera(self, keys):
        w = self.w
        q = self.stats[VIEW]['target']
        limits = w.arm_cfg[VIEW]['limits']
        bounds = np.array([limits['yaw_deg'], limits['pitch_deg']])
        pan = np.array([int('left' in keys) - int('right' in keys),
                        int('up' in keys) - int('down' in keys)])
        if np.any(pan):
            self.follow = 'fixed'
            dest = [*np.clip(q[:2] + .18 * pan, -bounds, bounds), q[2]]
        elif self.follow == 'home':
            dest = BASE_VIEW
            self.follow = 'fixed'
        elif self.follow == 'fixed':
            return False
        else:
            point = self.tips[CUT] if self.follow == 'cut' else .5 * (self.tips[LEFT] + self.tips[CUT])
            uv = self.project(point)
            if uv is None:
                self.follow = 'fixed'
                self.message = '目标在相机后方，已定镜'
                return False
            dest = camera_step(np.subtract(uv, [w.W / 2, w.H / 2]), q, bounds, w.f)
            if dest is None:
                return False
        if not w.command(VIEW, *dest, n=0):
            self.follow = 'fixed'
            self.message = '调镜被拒绝，已定镜'
        return True

    def tick(self, cmd):
        """Process one bounded update. Both hands commit before the same physics step."""
        if cmd.paused or self.fault:
            return self.last
        keys = cmd.held
        self.message = ''
        for key in cmd.events:
            if key in ('0', '1', '2', '3'):
                self.set_goal(key)
            elif key in ('4', '5', '6'):
                self.follow = {'4': 'field', '5': 'cut', '6': 'home'}[key]
            elif key == 'tab':
                self.wrist = not self.wrist
            elif key == 'c':
                self.fov = (self.fov + 1) % len(ANGLES)
                optics(self.w, ANGLES[self.fov])
        # Closing/opening takes priority over translating the same hand. Re-sense before
        # making autonomous decisions when the operator changes a grasp or closes the cutter.
        for arm, cluster, switch in ((LEFT, 'qweasdrt', 'f'), (CUT, 'uiojkl', 'h')):
            if switch in cmd.events:
                self.jaw(arm, not self.opened[arm])
            elif not keys.isdisjoint(cluster):
                self.hand(arm, keys)
        grip_changed = 'f' in cmd.events or 'h' in cmd.events
        pulling = self.held(AUX) and self.goal == 'auto' and not keys.isdisjoint('qweasdrt')
        aux = False if grip_changed or pulling else self.auxiliary()
        cam = self.camera(keys)
        moving = bool(keys - {'shift'})
        if not (moving or cmd.events or aux or cam or self.idle):
            return self.last
        self.idle = 4 if moving or cmd.events or aux else max(0, self.idle - 1)
        self.w.steps(1)
        self.sense()
        # Keep the per-call profiler (designed for short benchmark runs) bounded.
        for times in self.w.timing.values():
            if len(times) > 512:
                del times[:-256]
        self.last = self.frame()
        return self.last
