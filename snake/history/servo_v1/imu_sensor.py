"""Interval-averaged six-axis IMU for a stiff articulated implicit-step plant.
MuJoCo's instantaneous pre-step qacc is not the interval acceleration after
implicit damping. Use the actual site velocity increment as a sampled IMU,
then add the same noise/bias as the baseline. Only six numbers leave this bridge.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

class SampledIMU:
    def __init__(self,m,d,config,rng):
        self.c=config;self.rng=rng;self.sid=m.site('imu').id
        self.velocity,self.rotation,self.gyro=self.capture(m,d)
    def capture(self,m,d):
        vel=np.zeros(6)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,self.sid,vel,0)
        return vel[3:].copy(),Rotation.from_matrix(d.site_xmat[self.sid].reshape(3,3)),d.sensor('gyro').data.copy()
    def sample(self,m,d,dt):
        velocity,rotation,gyro=self.capture(m,d)
        midpoint=self.rotation*Rotation.from_rotvec((self.rotation.inv()*rotation).as_rotvec()*.5)
        accel=midpoint.inv().apply((velocity-self.velocity)/dt-np.array([0,0,-9.81]))
        rate=(self.gyro+gyro)*.5
        self.velocity,self.rotation,self.gyro=velocity,rotation,gyro
        return (rate+self.c['imu_gyro_residual_bias_rad_s']+self.rng.normal(0,self.c['imu_gyro_noise_std_rad_s'],3),
                accel+self.c['imu_accel_residual_bias_m_s2']+self.rng.normal(0,self.c['imu_accel_noise_std_m_s2'],3))
