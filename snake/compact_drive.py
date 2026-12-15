"""Tensile cable plant and direct-drive differential spools (SI units).
Only the sensor bridge exports encoder angles. Cable geometry is plant-internal.
"""
import numpy as np

# FEETECH STS3032 at 6 V. Output torque in N m, speed in rad/s.
SERVO=dict(model='STS3032',voltage_V=6,mass_kg=.0206,rated_Nm=1.5*.0980665,
           stall_Nm=4.5*.0980665,no_load_rad_s=111*2*np.pi/60,
           reduction=1.,efficiency=1.)
RADIUS=.012

def spool_servo(voltage):
    # FEETECH STS3046 A/0: rated kgf cm, stall kgf cm, no-load RPM.
    rated,stall,rpm={6:(10.5,32.5,36.5),7.4:(13.5,40,45)}[voltage]
    return dict(hardware_allowance_kg=.0244,reduction=1.,efficiency=1.,model='STS3046',mass_kg=.089,voltage_V=voltage,rated_Nm=rated*.0980665,
                stall_Nm=stall*.0980665,no_load_rad_s=rpm*np.pi/30)

OFFSET=.012
STIFFNESS=3000.
DAMPING=2.
PRELOAD=12.
JOINT_STIFFNESS=.8  # preserve total bending compliance with four joints
COUNTS=np.array([2,2])
# Each antagonistic pair spans four joints. Both half-angles contribute
# equally to the single encoder reading, including static cable compliance.
def spool_map(stiffness,radius=RADIUS):
    if not np.isfinite(radius) or radius<=0:raise ValueError("Invalid effective winding radius")
    h=OFFSET+stiffness/(2*STIFFNESS*OFFSET*COUNTS.sum())
    return np.full((1,2),h/radius)

class TendonDrive:
    def __init__(self,m,d,info):
        self.radius=info["spool_radius_m"]
        self.H=spool_map(info["joint_stiffness"],self.radius)
        self.dt=float(m.opt.timestep)
        spec=info['spool_servo']
        self.gear=spec['reduction']
        self.gain=self.gear*spec['efficiency']
        self.torque_limit=spec['rated_Nm']*self.gain
        self.stall=spec['stall_Nm']*self.gain
        self.free_speed=spec['no_load_rad_s']/self.gear
        self.preload=info.get("tendon_preload_N",PRELOAD)
        self.q=np.array([m.joint(n).qposadr[0] for n in info['spools']])
        self.v=np.array([m.joint(n).dofadr[0] for n in info['spools']])
        self.motor=np.array([m.actuator(n+'_motor').id for n in info['spools']])
        self.tendon=np.array([m.tendon(n).id for n in info['cables']])
        self.pull=np.array([m.actuator(n+'_pull').id for n in info['cables']])
        self.reference=d.ten_length[self.tendon].copy()
        self.tension=np.full(len(self.tendon),self.preload)
        self.motor_torque=np.zeros(len(self.q))
        self.target=np.zeros(len(self.q))
        self.encoder_reading=np.zeros(len(self.q));self.encoder_speed=np.zeros(len(self.q))
        self.integral=np.zeros(len(self.q))
    def command(self,joint_targets):
        sections=joint_targets.reshape(3,2,2)
        self.target=np.einsum('jk,aki->aji',self.H,sections).ravel()
    def apply(self,d):
        theta=d.qpos[self.q];speed=d.qvel[self.v]
        signs=np.tile([1.,-1.],len(self.q))
        rest=self.reference-self.preload/STIFFNESS-signs*self.radius*np.repeat(theta,2)
        rest_rate=-signs*self.radius*np.repeat(speed,2)
        extension=d.ten_length[self.tendon]-rest
        # A slack cable exerts no force, including no viscous compression.
        self.tension=np.where(extension>0,np.maximum(0,STIFFNESS*extension+DAMPING*(d.ten_velocity[self.tendon]-rest_rate)),0.)
        self.tension=np.minimum(self.tension,80.)
        d.ctrl[self.pull]=-self.tension
        # Servo torque is bounded; spool load transfers opposite work.
        error=self.target-self.encoder_reading
        self.integral=np.clip(self.integral+error*self.dt,-.2,.2)
        request=2.*error+self.integral-.04*self.encoder_speed
        # Approximate a linear torque-speed envelope; cap braking at rated torque.
        available=self.stall*(1-np.sign(request)*speed/self.free_speed)
        limit=np.clip(available,0,self.torque_limit)
        self.motor_torque=np.clip(request,-limit,limit)
        load=self.radius*(self.tension[::2]-self.tension[1::2])
        d.ctrl[self.motor]=self.motor_torque-load
    def encoders(self,d,rng):
        reading=d.qpos[self.q].copy()+rng.normal(0,.0008,len(self.q))+np.tile([.0005,-.0004,.0003,-.0005,.0004,-.0003],len(self.q)//6)
        self.encoder_speed+=.12*((reading-self.encoder_reading)/self.dt-self.encoder_speed)
        self.encoder_reading=reading
        return reading.copy()
