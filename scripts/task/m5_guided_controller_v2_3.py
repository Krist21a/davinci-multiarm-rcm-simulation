"""Registered work view and one budgeted, closed resume-view recovery."""
from cut_fsm import S
from m5_guided_controller_v2 import camera_action
from m5_guided_controller_v2_2 import GuidedFSMV22


class GuidedFSMV23(GuidedFSMV22):
    work_view_retry_used = False

    def _path(self,obs,points,phase,camera):
        obs = super()._path(obs,points,phase,camera)
        w = self.w
        if phase!='resume' or (not w.awaiting_new_slit and self.visible(obs) and self.centred(obs)
                                and w.direct_progress(obs) is not None):
            return obs
        s = S.CAMERA_ADJUST
        target = w.args.initial_work_view
        limit = self.cfg['budgets']['camera_adjust_attempts']
        if (self.work_view_retry_used or self.attempts[s]+2>limit
                or camera_action(w.target_of(w.view),target,self.attempts[s],limit)!='move'):
            return obs
        self._closed(obs)
        self.work_view_retry_used = True
        tick = w.tick
        self.attempts[s] += 1
        if not w.look_from(target) or camera_action(w.target_of(w.view),target,0,0)!='reuse':
            raise ValueError('guarded closed working-view recovery refused')
        w.event_log.append(dict(event='guided_v23_resume_work_view',tick=tick,target=target))
        return self._fresh(tick)
