"""Isolated S2-C disturbance placement and image-side audit. No cutting or view policy."""
import math

import numpy as np

import phase4_challenge_fixture as fixture
from phase4_challenge_fixture import require
from stage2_world_b_capture import TapePort,cut_perception

SIZE = (1280,960)
FOCAL = 640./math.tan(math.radians(35.))
RADIUS = .002


def vector(x,shape=(3,)):
    v = np.asarray(x,float)
    require(v.shape==shape and np.isfinite(v).all(),'invalid pose')
    return v


def sightline(model,q):
    """For fixture scoring only. No marker is added to the scissors."""
    pose = model.pose(q)
    yaw = pose[:,:3]@model.tip_R.T
    return pose[:,3]+yaw@(np.asarray(cut_perception.MARKER_DISTAL_OFF)-model.tip_Y)


def camera(pose):
    R,t = vector(pose[0],(3,3)),vector(pose[1])
    require(np.linalg.det(R)>0. and np.allclose(R.T@R,np.eye(3),atol=1.e-7,rtol=0.),
            'invalid camera basis')
    return R,t


def centre(target,pose):
    R,t = camera(pose)
    ray = vector(target)-t
    require(ray@R[:,2]>.035+RADIUS,'fixture behind camera or too close')
    return t+.035*ray/np.linalg.norm(ray)


def projection(world,pose,size=SIZE,focal=FOCAL):
    R,t = camera(pose)
    point = R.T@(vector(world)-t)
    wh = vector(size,(2,))
    require((wh>0).all() and math.isfinite(focal) and focal>0. and point[2]>RADIUS,'invalid projection')
    pixel = .5*(wh-1.)-point[:2]*focal/point[2]
    # Include the oblique ray and nearest possible depth in the bounding radius.
    radius = focal*RADIUS*(1.+np.linalg.norm(point[:2])/point[2])/(point[2]-RADIUS)
    margin = float(min(*pixel,*(wh-1.-pixel)))
    return dict(pixel=pixel.tolist(),depth_m=float(point[2]),radius_px=float(radius),
                margin_px=margin,contained=bool(margin>=radius))


class Obstacle:
    """Own one nonrespondable shape in the disposable scene. No fixture state enters a reader."""
    offset = TapePort.offset

    def __init__(self,trial,condition,guard):
        require(condition.scenario in ('occlusion_fixed','occlusion_moving')
                and condition.probe==trial.w.args.challenge,'wrong fixture')
        self.w,self.guard = trial.w,guard
        self.checkpoint = fixture.checkpoint(trial.data)
        self.condition = condition
        self.positions = []
        self.obstacle = None
        self.serial = 0
        self.port = trial.port

    def stationary(self):
        return self.port.closures==2 and self.port.closed() and self.port.safe()

    def properties(self):
        s,h = self.w.sim,self.obstacle
        return dict(respondable=bool(s.getObjectInt32Param(h,s.shapeintparam_respondable)),
                    collidable=bool(s.getObjectSpecialProperty(h)&s.objectspecialproperty_collidable),
                    static=bool(s.getObjectInt32Param(h,s.shapeintparam_static)),
                    renderable=bool(s.getObjectSpecialProperty(h)&s.objectspecialproperty_renderable))

    def install(self):
        before = self.guard()
        require(self.obstacle is None and self.stationary() and self.w.truth.strict and not self.w.markers
                and self.w.sim.getSimulationTime()==self.checkpoint['stamp'],'late or repeated obstacle')
        self.initial = camera(self.w.camera())
        TapePort.occlude(self)
        require(self.guard()==before and self.properties()==dict(respondable=False,collidable=False,
                static=True,renderable=True) and len(self.positions)==1,'invalid optical obstacle')
        return dict(mode=self.condition.scenario.split('_')[1],initial=self.positions[0],
                    properties=self.properties(),axis=self.axis.tolist(),origin=self.origin.tolist())

    def before_work(self):
        before = self.guard()
        require(self.obstacle is not None and self.stationary() and self.serial<4,'unexpected WORK shot')
        self.serial += 1
        if self.condition.scenario=='occlusion_moving':
            self.offset(self.serial)
        actual = self.w.sim.getObjectPosition(self.obstacle,-1)
        require(np.allclose(actual,self.positions[-1]['position'],atol=1.e-7,rtol=0.)
                and self.guard()==before,'unverified obstacle motion')
        return dict(self.positions[-1],serial=self.serial,stamp=self.w.sim.getSimulationTime())


def verify_position(record,position,target,original_pose):
    """Require native readbacks, the registered FK ray, and the signed offset waveform."""
    R,t = camera(original_pose)
    base = centre(target,(R,t))
    i = position['serial']
    require(type(i) is int and 1<=i<=4 and record['mode'] in ('fixed','moving')
            and record['properties']==dict(respondable=False,collidable=False,static=True,renderable=True)
            and np.allclose(vector(record['axis']),R[:,0],atol=1.e-7,rtol=0.)
            and np.linalg.norm(vector(record['origin'])-base)<=1.e-5
            and record['initial']['offset_m']==0.
            and np.linalg.norm(vector(record['initial']['position'])-base)<=1.e-5,'wrong sightline')
    # Fixture origin is placed from the real yaw frame. FK is an independent calibration check.
    shift = .0004*(3-abs((i+3)%12-6)) if record['mode']=='moving' else 0.
    expected = vector(record['origin'])+shift*R[:,0]
    require(fixture.same(position['offset_m'],shift)
            and np.allclose(vector(position['position']),expected,rtol=0.,atol=1.e-7),
            'wrong physical movement')
    return expected


def depth_evidence(world,pose,depth):
    """Score the observed near surface after decisions are sealed. No use in steering."""
    z = np.asarray(depth)
    require(z.shape==SIZE[::-1],'wrong working lens')
    p = projection(world,pose)
    require(p['contained'],'truncated obstacle')
    x,y = p['pixel']
    span = int(.5*FOCAL*RADIUS/np.linalg.norm(vector(world)-vector(pose[1])))
    require(span>=2,'obstacle too small')
    u,v = int(round(x)),int(round(y))
    yy,xx = np.mgrid[v-span:v+span+1,u-span:u+span+1]
    use = (xx-x)**2+(yy-y)**2<=span**2
    seen = z[yy[use],xx[use]]
    valid = np.isfinite(seen)&(seen>0.)&(abs(seen-(p['depth_m']-RADIUS))<=.003)
    return dict(p,observed=int(valid.sum()),rays=int(valid.size),visible=bool(valid.mean()>=.8))
