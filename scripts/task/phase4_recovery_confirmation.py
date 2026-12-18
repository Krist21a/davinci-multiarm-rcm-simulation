"""Prospective two-in-band confirmation for the parked simulation rehearsal only."""
from phase4_recovery_hold import Recovery as Baseline, require


class Recovery(Baseline):
    """An initial no-pull veto is not evidence of normal tension.

    Keep the baseline motor path. If its passive wait would have finished,
    any remaining measurements are observation-only, never a new motor budget.
    """

    def __init__(self,anchor,initial):
        super().__init__(anchor,initial)
        self.consecutive = 0
        self.passive_only = False

    def consume(self,event,before,after):
        if len(self.seen)-1>=8:
            self.stopped = True
            raise ValueError('support view budget exhausted')
        if self.passive_only:
            # Keep all baseline validity, chronology, action and active-veto checks.
            self.confirmations = 0
        verdict = super().consume(event,before,after)
        if verdict['action']=='would_pull':
            self.consecutive = 0
            if self.passive_only:
                self.pending = None
                self.stopped = True
                raise ValueError('no actuation after a passive stop')
            return verdict
        self.consecutive = self.consecutive+1 if verdict['action']=='in_band' else 0
        if self.done and self.consecutive<2:
            self.passive_only = True
        self.done = self.stopped = self.consecutive==2
        require(not self.done or verdict['action']=='in_band','invalid support completion')
        transition = ('COMPLETE' if self.done else
                      'CONFIRM_SECOND_READ' if self.consecutive else 'OBSERVE_NO_PULL')
        return dict(verdict,transition=transition)
