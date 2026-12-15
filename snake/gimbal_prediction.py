"""Short-horizon gimbal/gyroscopic allocation from MJCF inertias and servo gains."""
import numpy as np
import mujoco
from scipy.linalg import expm

def skew(v):
 x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

class GimbalPrediction:
 def __init__(self,m,d,tilt_v,tilt_q,servos,sites,spin,J,rate,dt):
  full=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,d,full)
  M=full[np.ix_(tilt_v,tilt_v)]
  K=m.actuator_gainprm[servos,0];Kv=-m.actuator_biasprm[servos,2]
  D=np.diag(Kv+m.dof_damping[tilt_v]);G=np.zeros((4,4));L=np.zeros((3,4))
  for sid,w in zip(sites,spin):
   jp=np.zeros((3,m.nv));jr=jp.copy();mujoco.mj_jacSite(m,d,jp,jr,int(sid))
   B=jr[:,tilt_v];H=J*w*d.site_xmat[sid].reshape(3,3)[:,2]
   gyro=-skew(H);G+=B.T@gyro@B;L+=gyro@B
  A=np.block([[np.zeros((4,4)),np.eye(4)],[-np.linalg.solve(M,np.diag(K)),-np.linalg.solve(M,D+G)]])
  B=np.vstack([np.zeros((4,4)),np.linalg.solve(M,np.diag(K))])
  augmented=np.zeros((12,12));augmented[:8,:8]=A;augmented[:8,8:]=B
  transition=expm(augmented*dt)
  q=d.qpos[tilt_q]
  self.P=transition[:4,8:]/dt;self.b=(transition[:4,:8]@np.r_[q,rate]-q)/dt
  self.L=L;self.observed_gyro=L@rate
  # Map commands that initially saturate the physical position servo to the
  # equivalent bounded torque command for this short prediction interval.
  bounds=m.actuator_forcerange[servos]
  self.lower=q+(bounds[:,0]+Kv*rate)/K;self.upper=q+(bounds[:,1]+Kv*rate)/K
  self.mass=M;self.gyro_matrix=G
 def predict(self,f):
  f=f.reshape(2,3);angles=[];derivative=np.zeros((4,6))
  for i,v in enumerate(f):
   x,y,z=v;rho=max(np.hypot(y,z),1e-9);T2=max(v@v,1e-9)
   angles.extend([np.arctan2(-y,z),np.arctan2(x,rho)])
   derivative[2*i,3*i:3*i+3]=[0,-z/rho**2,y/rho**2]
   derivative[2*i+1,3*i:3*i+3]=[rho/T2,-x*y/(rho*T2),-x*z/(rho*T2)]
  angles=np.array(angles);mask=(angles>self.lower)&(angles<self.upper)
  velocity=self.P@np.clip(angles,self.lower,self.upper)+self.b
  return self.L@velocity,self.L@self.P@(mask[:,None]*derivative)
