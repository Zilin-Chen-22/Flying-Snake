"""120-degree ring with a passive capture-and-release distal connector."""
import numpy as np
import mujoco
from simulation import Snake
from build_ring import build_ring
from shape_estimator import ShapeEstimator

def ring_observer(info):
    design=info['ring'];yaw=design['base_yaw_rad'];mount=design['station_mount_yaw_rad']
    return ShapeEstimator(base_yaw=(yaw,-yaw),mount_yaw=(mount,-mount),observed_counts=np.array([4,6,1]))

class RingSnake(Snake):
    def __init__(self,mode='fused',seed=0):
        super().__init__(mode,seed,model_builder=build_ring,estimator_factory=ring_observer)
    def reset(self,seed=0):
        super().reset(seed)
        self.dock_sites=[self.m.site(n+'_dock').id for n in ['front','rear']]
        self.latch_id=self.m.equality('tip_latch').id
        self.want_latch=True;self.start_closing_at=5.;self.latch_time=None
        self.preset='ring_wait'
        self.open_sections=np.zeros((2,3,2))
    def shape(self,name):
        if name=='ring_close':
            self.want_latch=True;self.start_closing_at=None
            self.target=np.zeros((2,3,2))
            self.target[:,:,0]=np.array(self.info['ring']['section_angles_rad'])
            self.preset=name
        else:
            self.want_latch=False;self.start_closing_at=None;self.d.eq_active[self.latch_id]=0;self.latch_time=None
            if name=='ring_open':
                self.target[:]=self.open_sections;self.preset=name
            else:super().shape(name)
    def step(self,perturb=None):
        if self.start_closing_at is not None and self.d.time>=self.start_closing_at:self.shape('ring_close')
        super().step(perturb)
        # Physical capture region of the connector; no endpoint state enters
        # the flight controller or shape observer. Engagement is a binary latch.
        if self.want_latch and not self.d.eq_active[self.latch_id]:
            separation=np.linalg.norm(self.d.site_xpos[self.dock_sites[0]]-self.d.site_xpos[self.dock_sites[1]])
            velocities=[]
            for sid in self.dock_sites:
                vel=np.zeros(6);mujoco.mj_objectVelocity(self.m,self.d,mujoco.mjtObj.mjOBJ_SITE,sid,vel,0);velocities.append(vel[3:])
            if separation<.020 and np.linalg.norm(velocities[0]-velocities[1])<.12:
                self.d.eq_active[self.latch_id]=1;self.latch_time=float(self.d.time)
    def status(self):
        result=super().status();self.geometry()
        result.update(design='ring',latched=bool(self.d.eq_active[self.latch_id]),
            estimated_dock_gap_m=float(np.linalg.norm(self.kin.site_xpos[self.dock_sites[0]]-self.kin.site_xpos[self.dock_sites[1]])))
        return result
