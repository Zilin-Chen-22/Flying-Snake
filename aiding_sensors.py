"""Synthetic pinhole flow + laser range over the stationary z=0 plane.
Truth access is confined here, as in any simulated sensor. No position/velocity
truth is exported: only noisy angular image rates and noisy slant range.
"""
import numpy as np
import mujoco

class AidingSensors:
    def __init__(self,config,seed):
        self.c=config;self.rng=np.random.default_rng(seed+9001)
        self.next_time=0.; self.drop_window=None
        self.accepted=0;self.missing=0
    @staticmethod
    def ideal(height,R,velocity_body,gyro):
        cosine=R[2,2]
        if cosine<=0: return None,None
        depth=height/cosine
        # Camera axes: x_c=x_b, y_c=-y_b, z_c=-z_b. Rates at principal point.
        flow=np.array([-velocity_body[0]/depth+gyro[1],velocity_body[1]/depth+gyro[0]])
        return float(depth),flow
    def sample(self,m,d):
        if d.time+1e-9<self.next_time: return None
        self.next_time=d.time+1/self.c['aiding_rate_hz']
        if self.drop_window and self.drop_window[0]<=d.time<self.drop_window[1]:
            self.missing+=1;return None
        sid=m.site('flow_range').id
        R=d.site_xmat[sid].reshape(3,3)
        velocity=np.zeros(6)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,sid,velocity,1)
        depth,flow=self.ideal(d.site_xpos[sid,2],R,velocity[3:],d.sensor('gyro').data)
        if depth is None or not .15<depth<4 or R[2,2]<np.cos(np.pi/4) or max(abs(flow))>5:
            self.missing+=1;return None
        # Missing packets carry no substituted truth measurements.
        if self.rng.random()<self.c['aiding_dropout_probability']:
            self.missing+=1;return None
        self.accepted+=1
        return (flow+self.rng.normal(0,self.c['flow_noise_std_rad_s'],2)+np.array(self.c['flow_bias_rad_s']),
                depth+self.rng.normal(0,self.c['range_noise_std_m'])+self.c['range_bias_m'])
