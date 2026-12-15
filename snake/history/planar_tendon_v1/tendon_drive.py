"""Tensile cable plant and geared differential spools (SI units).
Only the sensor bridge exports encoder angles. Cable geometry is plant-internal.
"""
import numpy as np

RADIUS=.008
OFFSET=.012
STIFFNESS=3000.
DAMPING=2.
PRELOAD=8.
JOINT_STIFFNESS=.6
COUNTS=np.array([4,6,6])
# theta = H @ three section bend angles, including static cable compliance.
PREFIX=np.tril(np.ones((3,3)))
D=np.diag(1/COUNTS)-np.diag(1/COUNTS[1:],1)
H=OFFSET/RADIUS*PREFIX+JOINT_STIFFNESS/(2*STIFFNESS*OFFSET*RADIUS)*D

class TendonDrive:
    def __init__(self,m,d,info):
        self.dt=float(m.opt.timestep)
        self.q=np.array([m.joint(n).qposadr[0] for n in info['spools']])
        self.v=np.array([m.joint(n).dofadr[0] for n in info['spools']])
        self.motor=np.array([m.actuator(n+'_motor').id for n in info['spools']])
        self.tendon=np.array([m.tendon(n).id for n in info['cables']])
        self.pull=np.array([m.actuator(n+'_pull').id for n in info['cables']])
        self.reference=d.ten_length[self.tendon].copy()
        self.tension=np.full(12,PRELOAD)
        self.motor_torque=np.zeros(6)
        self.target=np.zeros(6)
        self.encoder_reading=np.zeros(6);self.encoder_speed=np.zeros(6)
        self.integral=np.zeros(6)
    def command(self,joint_targets):
        sections=np.array([a.sum() for arm in joint_targets.reshape(2,16) for a in np.split(arm,[4,10])]).reshape(2,3)
        self.target=(sections@H.T).ravel()
    def apply(self,d):
        theta=d.qpos[self.q];speed=d.qvel[self.v]
        signs=np.tile([1.,-1.],6)
        rest=self.reference-PRELOAD/STIFFNESS-signs*RADIUS*np.repeat(theta,2)
        rest_rate=-signs*RADIUS*np.repeat(speed,2)
        extension=d.ten_length[self.tendon]-rest
        # A slack cable exerts no force, including no viscous compression.
        self.tension=np.where(extension>0,np.maximum(0,STIFFNESS*extension+DAMPING*(d.ten_velocity[self.tendon]-rest_rate)),0.)
        self.tension=np.minimum(self.tension,80.)
        d.ctrl[self.pull]=-self.tension
        # Geared motor torque is bounded; spool load transfers opposite work.
        error=self.target-self.encoder_reading
        self.integral=np.clip(self.integral+error*self.dt,-.2,.2)
        self.motor_torque=np.clip(.35*error+.25*self.integral-.012*self.encoder_speed,-.25,.25)
        load=RADIUS*(self.tension[::2]-self.tension[1::2])
        d.ctrl[self.motor]=self.motor_torque-load
    def encoders(self,d,rng):
        reading=d.qpos[self.q].copy()+rng.normal(0,.0008,6)+np.array([.0005,-.0004,.0003,-.0005,.0004,-.0003])
        self.encoder_speed+=.12*((reading-self.encoder_reading)/self.dt-self.encoder_speed)
        self.encoder_reading=reading
        return reading.copy()
