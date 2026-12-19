"""Add a passive, time-matched wide image to the original active recovery simulation."""
import phase4_support_resume as bridge
import phase4_full_packet as packet
from phase4_full_packet import camera,check

KEYS = tuple('split_wide_'+str(i) for i in range(5))


def install(sim,cam,script_handle):
    handles = bridge.lens.install(sim,cam,script_handle)
    packet.check_render(sim,handles['wide'])
    return handles


class Trial(bridge.Trial):
    def fixed_view(self):
        # Camera epoch counts camera moves only. The support epoch still counts motor pairs.
        w = self.w
        a = self.physical()
        q = tuple(w.target_of(w.view))
        check(q==packet.HOME and w.next_arm==0,'not at stationary recovery checkpoint')
        return camera.feedback.Exposure(a.stamp,a.tick,0,w.cam,q,True,True,2)

    def capture_wide(self,i,hd):
        w,d = self.w,self.data
        key = KEYS[i]
        at = self.fixed_view()
        pose = bridge.arms(w)
        eye = self.auxiliary
        check(i==len(eye.seen) and key not in d and key not in self.open_images
              and at.tick==d[hd]['steps'] and at.stamp==d[hd]['stamp']
              and eye.surface==w.receiver.targets['wide']==d['third']['render_targets']['wide'],
              'unpaired recovery shutter')
        lens = {}
        with packet.full(w.sim,eye.surface,lens),packet.format_wide():
            pixels,row = eye.expose(at)
        check(self.fixed_view()==at and bridge.arms(w)==pose and not eye.failed,
              'changed recovery during observation')
        self.open_images[key] = pixels
        d[key] = dict(row,lens=lens,hd=hd,paired_digest=d[hd]['digest'])

    def restore_support(self):
        w = self.w
        self.auxiliary = camera.Wide(w.sim,w.receiver.targets['wide'],self.fixed_view,self.data['seed'])
        self.capture_wide(0,'second_park')
        super().restore_support()

    def expose_support(self,i,policy,measure):
        # The parent has already made its decision. A refusal is still a valid observed endpoint.
        try:
            return super().expose_support(i,policy,measure)
        finally:
            hd = 'recovery_'+str(i)
            if i+1<len(KEYS) and 'event' in self.data.get(hd,{}):
                self.capture_wide(i+1,hd)
