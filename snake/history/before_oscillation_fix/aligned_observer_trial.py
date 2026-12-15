"""Centroidal terms from reconstructed joints and actuator feedback only.
All vectors are expressed in the A-station frame. No physical MjData access.
"""
import numpy as np
import mujoco


def composite_inertia(m,d):
    c=d.subtree_com[1].copy()
    rotations=d.ximat[1:].reshape(-1,3,3)
    local=m.body_inertia[1:]
    rotated=np.einsum('bij,bj,bkj->bik',rotations,local,rotations)
    r=d.xipos[1:]-c
    I=(rotated+m.body_mass[1:,None,None]*(np.sum(r*r,axis=1)[:,None,None]*np.eye(3)-r[:,:,None]*r[:,None,:])).sum(axis=0)
    return c,I


class CentroidalObserver:
    def __init__(self,m,shape_q,shape_v,tilt_q,tilt_v,spin_v,spool_q,spool_v,sites,J,dt):
        self.m=m;self.d=mujoco.MjData(m);self.dt=dt
        self.qidx=np.r_[shape_q,tilt_q,spool_q]
        self.vidx=np.r_[shape_v,tilt_v,spool_v]
        self.spin_v=spin_v;self.sites=sites;self.J=J
        # Keep the existing 80 ms observation span, but estimate fast gimbal
        # velocity at the CURRENT endpoint rather than delaying it by an IIR.
        self.tilt_slice=slice(len(shape_q),len(shape_q)+len(tilt_q))
        self.tilt_history=[];self.tilt_window=round(.08/dt)+1
        self.tilt_derivative_weights={}
        for n in range(2,self.tilt_window+1):
            times=np.arange(1-n,1)*dt
            design=np.column_stack([times**p for p in range(min(n,3))])
            self.tilt_derivative_weights[n]=np.linalg.pinv(design)[1]
        self.previous_q=None;self.rates=np.zeros(len(self.qidx))
        self.Idot=np.zeros((3,3));self.hdot=np.zeros(3);self.cacc=np.zeros(3)
        self.hshape=np.zeros(3);self.hshape_dot=np.zeros(3);self.rotor_gyro=np.zeros(3)
        self.h=np.zeros(3);self.hrotor=np.zeros(3);self.cvel=np.zeros(3)
    def update(self,shape,tilt,spools,spin):
        q=np.r_[shape,tilt,spools]
        if self.previous_q is not None:
            gain=1-np.exp(-self.dt/.08)
            self.rates+=gain*((q-self.previous_q)/self.dt-self.rates)
        self.tilt_history.append(np.array(tilt,copy=True))
        self.tilt_history=self.tilt_history[-self.tilt_window:]
        if len(self.tilt_history)>1:
            self.rates[self.tilt_slice]=self.tilt_derivative_weights[len(self.tilt_history)]@np.array(self.tilt_history)
        self.previous_q=q.copy()
        d=self.d;d.qpos[:]=self.m.qpos0;d.qpos[:3]=0;d.qpos[self.qidx]=q
        d.qvel[:]=0;d.qvel[self.vidx]=self.rates;d.qvel[self.spin_v]=spin
        mujoco.mj_forward(self.m,d);mujoco.mj_subtreeVel(self.m,d)
        c,I=composite_inertia(self.m,d)
        h=d.subtree_angmom[1].copy();cv=d.subtree_linvel[1].copy()
        axes=d.site_xmat[self.sites].reshape(-1,3,3)[:,:,2]
        rotor_momenta=self.J*spin[:,None]*axes
        self.hrotor=rotor_momenta.sum(axis=0)
        self.rotor_gyro=np.zeros(3)
        for sid,H in zip(self.sites,rotor_momenta):
            velocity=np.zeros(6);mujoco.mj_objectVelocity(self.m,d,mujoco.mjtObj.mjOBJ_SITE,int(sid),velocity,0)
            self.rotor_gyro+=np.cross(velocity[:3],H)
        hshape=h-self.hrotor
        if hasattr(self,'previous_I'):
            gain=1-np.exp(-self.dt/.12)
            self.Idot+=gain*((I-self.previous_I)/self.dt-self.Idot)
            self.hshape_dot+=gain*((hshape-self.hshape)/self.dt-self.hshape_dot)
            self.hdot+=gain*((h-self.h)/self.dt-self.hdot)
            self.cacc+=gain*((cv-self.cvel)/self.dt-self.cacc)
        self.previous_I=I.copy();self.h=h;self.hshape=hshape;self.cvel=cv;self.c=c;self.I=I
        return c,I
    def torque_bias(self,omega):
        # d/dt_world (I omega + h_internal), excluding I*alpha and axial
        # rotor acceleration, which is solved jointly with thrust allocation.
        return self.Idot@omega+self.hshape_dot+self.rotor_gyro+np.cross(omega,self.I@omega+self.h)
    def com_acceleration(self,omega,alpha):
        return np.cross(alpha,self.c)+np.cross(omega,np.cross(omega,self.c))+2*np.cross(omega,self.cvel)+self.cacc
