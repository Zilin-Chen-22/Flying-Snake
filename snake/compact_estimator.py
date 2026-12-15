"""Spatial encoder/relative-IMU shape observer; no plant state access.
Six encoders measure total bend about two axes on each of three trunks. Full 3D relative
orientations are propagated from station gyros; gravity corrects tilt at low
motion, and encoders anchor drift and the unobserved internal shape modes.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from compact_drive import spool_map, JOINT_STIFFNESS, COUNTS

BASE=[Rot.from_euler('y',a,degrees=True).as_matrix() for a in [90,-90,-90]]

def endpoint_rotation(sections,arm,base_yaw=(0.,0.,0.),mount_yaw=(0.,0.,0.),observed_counts=COUNTS):
    R=Rot.from_euler("z",base_yaw[arm]).as_matrix()@BASE[arm]
    for angles,n,observed in zip(sections,COUNTS,observed_counts):
        x,y=angles/n;cx,sx=np.cos(x),np.sin(x);cy,sy=np.cos(y),np.sin(y)
        Rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        Ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        R=R@np.linalg.matrix_power(Rx@Ry,int(observed))
    return R@BASE[arm].T@Rot.from_euler("z",mount_yaw[arm]).as_matrix()

class ShapeEstimator:
    def __init__(self,base_yaw=(0.,0.,0.),mount_yaw=(0.,0.,0.),observed_counts=COUNTS,spool_matrix=None):
        H=spool_map(JOINT_STIFFNESS) if spool_matrix is None else spool_matrix
        # With one spool per axis the minimum-norm estimate splits curvature equally.
        self.HINV=np.linalg.pinv(H)
        self.orientation=lambda sections,arm:endpoint_rotation(sections,arm,base_yaw,mount_yaw,observed_counts)
        self.sections=np.zeros((3,2,2))
        self.relative_R=[self.orientation(np.zeros((2,2)),arm) for arm in range(3)]
        self.correction=np.zeros((3,2,2));self.accel=np.tile([0.,0.,9.81],(4,1));self.tick=0
    def update(self,encoders,imus,dt):
        encoded=np.einsum('jk,aki->aji',self.HINV,encoders.reshape(3,-1,2))
        self.accel+=.02*(np.array([imu[1] for imu in imus])-self.accel)
        central=imus[0][0]
        for arm in range(3):
            parent=0 if arm<2 else 2
            central=imus[parent][0]
            tip=imus[arm+1][0]
            R=Rot.from_rotvec(-central*dt).as_matrix()@self.relative_R[arm]@Rot.from_rotvec(tip*dt).as_matrix()
            encoder_R=self.orientation(encoded[arm],arm)
            # Low-frequency encoder anchoring; gyros retain short-term load deflection.
            error=Rot.from_matrix(encoder_R@R.T).as_rotvec()
            R=Rot.from_rotvec(.12*dt*error).as_matrix()@R
            a0,a1=self.accel[parent],self.accel[arm+1]
            if abs(np.linalg.norm(a0)-9.81)<.5 and abs(np.linalg.norm(a1)-9.81)<.5 and np.linalg.norm(tip-R.T@central)<.2:
                g0=a0/np.linalg.norm(a0);g1=R@(a1/np.linalg.norm(a1))
                R=Rot.from_rotvec(.5*dt*np.cross(g1,g0)).as_matrix()@R
            self.relative_R[arm]=R
            if self.tick%5==0:
                # Damped orientation correction distributes information across four
                # shape coordinates; encoders determine the remaining shape modes.
                J=np.zeros((3,4));eps=1e-5
                for j in range(4):
                    pert=encoded[arm].copy();pert.flat[j]+=eps
                    J[:,j]=Rot.from_matrix(self.orientation(pert,arm)@encoder_R.T).as_rotvec()/eps
                error=Rot.from_matrix(R@encoder_R.T).as_rotvec()
                correction=J.T@np.linalg.solve(J@J.T+.04**2*np.eye(3),error)
                self.correction[arm]=np.clip(correction.reshape(2,2),-.15,.15)
        self.sections=encoded+self.correction
        self.tick+=1
    @property
    def joints(self):
        return np.concatenate([np.repeat(a/COUNTS[:,None],COUNTS,axis=0).ravel() for a in self.sections])
