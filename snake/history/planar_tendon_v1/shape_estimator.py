"""Reduced planar shape filter. Inputs: 6 spool encoders and 3 station IMUs.
No MuJoCo data/model, true shape, endpoint positions, or commanded shape input.
A three-section curvature model per arm supplies the 32-angle reconstruction.
"""
import numpy as np
from tendon_drive import H,COUNTS

class ShapeEstimator:
    def __init__(self):
        self.sections=np.zeros((2,3));self.P=np.tile(np.eye(3)*.01,(2,1,1))
        self.previous_encoder=None
        self.relative_rate=np.zeros(2)
    def update(self,encoders,imus,dt):
        encoded=np.linalg.solve(H,encoders.reshape(2,3).T).T
        delta=np.zeros((2,3)) if self.previous_encoder is None else encoded-self.previous_encoder
        self.previous_encoder=encoded
        central=imus[0][0]
        for i in range(2):
            # Local bending x maps to +z for front and -z for rear.
            sign=1 if i==0 else -1
            rate=sign*(imus[i+1][0][2]-central[2])
            self.relative_rate[i]=rate
            self.sections[i]+=delta[i]
            P=self.P[i]+np.eye(3)*(.003**2)*dt
            # Relative gyros observe the change of total bend, not absolute yaw.
            # Prediction blends encoder shape increments with relative gyro rate.
            correction=rate*dt-delta[i].sum()
            self.sections[i]+=COUNTS/16*correction
            # Encoder observation arrests gyro drift. R also models cable stretch/load.
            R=np.eye(3)*np.deg2rad(1.5)**2
            K=P@np.linalg.inv(P+R)
            self.sections[i]+=K@(encoded[i]-self.sections[i])
            self.P[i]=(np.eye(3)-K)@P
    @property
    def joints(self):
        return np.concatenate([np.repeat(a/COUNTS,COUNTS) for a in self.sections])
