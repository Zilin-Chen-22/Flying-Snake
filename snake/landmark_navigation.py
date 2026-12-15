"""Downward-camera observations of surveyed ground marks, separate from flow.
The sensor bridge alone accesses plant state. The EKF receives marker identity
and noisy normalized image coordinates, not true position or orientation.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from fused_navigation import FusedNavigation,skew

MARKERS=np.array([[-.3,-.3,0],[.3,-.3,0],[.3,.3,0],[-.3,.3,0]])
PIXEL_SIGMA=.002 # normalized image coordinates; about 0.6 px at focal length 300 px

def project(p,R,offset,point):
 b=R.T@(point-p)-offset
 return np.array([-b[0]/b[2],b[1]/b[2]]),-b[2]

class LandmarkSensor:
 def __init__(self,offset,seed):
  self.offset=np.array(offset);self.rng=np.random.default_rng(38100+seed);self.next_time=0.
 def sample(self,m,d):
  if d.time+1e-9<self.next_time:return []
  self.next_time=d.time+.1
  sid=m.site('flow_range').id;R=d.site_xmat[sid].reshape(3,3);p=d.site_xpos[sid]
  observations=[]
  for i,point in enumerate(MARKERS):
   uv,depth=project(p,R,np.zeros(3),point)
   if depth>.15 and np.max(np.abs(uv))<1.0:
    # Independent stream leaves existing IMU/flow samples unchanged.
    if self.rng.random()>.05:observations.append((i,uv+self.rng.normal(0,PIXEL_SIGMA,2)))
  return observations

class LandmarkNavigation(FusedNavigation):
 def correct_landmarks(self,observations):
  for i,y in observations:
   R=self.R.as_matrix();b=R.T@(MARKERS[i]-self.p)
   c=b-self.flow_sensor_offset
   if c[2]>=-.1:continue
   h=np.array([-c[0]/c[2],c[1]/c[2]])
   J=np.array([[-1/c[2],0,c[0]/c[2]**2],[0,1/c[2],-c[1]/c[2]**2]])
   H=np.zeros((2,15));H[:,:3]=-J@R.T;H[:,6:9]=J@skew(b)
   V=np.eye(2)*PIXEL_SIGMA**2;S=H@self.P@H.T+V;res=y-h
   if res@np.linalg.solve(S,res)>25:continue
   K=np.linalg.solve(S,H@self.P).T;dx=K@res;A=np.eye(15)-K@H
   self.P=A@self.P@A.T+K@V@K.T
   self.p+=dx[:3];self.v+=dx[3:6];self.R=self.R*Rotation.from_rotvec(dx[6:9]);self.ba+=dx[9:12];self.bg+=dx[12:15]
   self.omega=self.raw_gyro-self.bg
   reset=np.eye(15);reset[6:9,6:9]-=.5*skew(dx[6:9]);self.P=reset@self.P@reset.T;self.P=(self.P+self.P.T)/2
