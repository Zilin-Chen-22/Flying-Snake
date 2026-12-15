"""Tensile cable plant and geared differential spools (SI units).
Only the sensor bridge exports encoder angles. Cable geometry is plant-internal.
"""
import numpy as np

RADIUS=.008
OFFSET=.012
STIFFNESS=3000.
DAMPING=2.
PRELOAD=12.
JOINT_STIFFNESS=2.
COUNTS=np.array([4,6,6])
# theta = H @ three section bend angles, including static cable compliance.
PREFIX=np.tril(np.ones((3,3)))
D=np.diag(1/COUNTS)-np.diag(1/COUNTS[1:],1)
H=OFFSET/RADIUS*PREFIX+JOINT_STIFFNESS/(2*STIFFNESS*OFFSET*RADIUS)*D

class TendonDrive:
    def __init__(self,m,d,info):
        self.dt=float(m.opt.timestep)
        self.torque_limit=info.get("motor_torque_limit",.25)
        self.preload=info.get("tendon_preload_N",PRELOAD)
        self.q=np.array([m.joint(n).qposadr[0] for n in info['spools']])
        self.v=np.array([m.joint(n).dofadr[0] for n in info['spools']])
        self.motor=np.array([m.actuator(n+'_motor').id for n in info['spools']])
        self.tendon=np.array([m.tendon(n).id for n in info['cables']])
        self.pull=np.array([m.actuator(n+'_pull').id for n in info['cables']])
        self.reference=d.ten_length[self.tendon].copy()
        self.tension=np.full(24,self.preload)
        self.motor_torque=np.zeros(12)
        self.target=np.zeros(12)
        self.encoder_reading=np.zeros(12);self.encoder_speed=np.zeros(12)
        self.integral=np.zeros(12)
    def command(self,joint_targets):
        sections=joint_targets.reshape(2,3,2)
        self.target=np.einsum('jk,aki->aji',H,sections).ravel()
    def apply(self,d):
        theta=d.qpos[self.q];speed=d.qvel[self.v]
        signs=np.tile([1.,-1.],12)
        rest=self.reference-self.preload/STIFFNESS-signs*RADIUS*np.repeat(theta,2)
        rest_rate=-signs*RADIUS*np.repeat(speed,2)
        extension=d.ten_length[self.tendon]-rest
        # A slack cable exerts no force, including no viscous compression.
        self.tension=np.where(extension>0,np.maximum(0,STIFFNESS*extension+DAMPING*(d.ten_velocity[self.tendon]-rest_rate)),0.)
        self.tension=np.minimum(self.tension,80.)
        d.ctrl[self.pull]=-self.tension
        # Geared motor torque is bounded; spool load transfers opposite work.
        error=self.target-self.encoder_reading
        self.integral=np.clip(self.integral+error*self.dt,-.2,.2)
        self.motor_torque=np.clip(2.*error+1.*self.integral-.04*self.encoder_speed,-self.torque_limit,self.torque_limit)
        load=RADIUS*(self.tension[::2]-self.tension[1::2])
        d.ctrl[self.motor]=self.motor_torque-load
    def encoders(self,d,rng):
        reading=d.qpos[self.q].copy()+rng.normal(0,.0008,12)+np.tile([.0005,-.0004,.0003,-.0005,.0004,-.0003],2)
        self.encoder_speed+=.12*((reading-self.encoder_reading)/self.dt-self.encoder_speed)
        self.encoder_reading=reading
        return reading.copy()
