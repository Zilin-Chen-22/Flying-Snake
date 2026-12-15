"""Dynamic morphing snake with sensor-based navigation and shape-aware allocation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from propulsion import Propulsion
from fused_navigation import FusedNavigation
from aiding_sensors import AidingSensors
from build_snake import build,ROOT
from imu_sensor import SampledIMU
from tendon_drive import TendonDrive
from shape_estimator import ShapeEstimator
PRESETS={'straight':(0,0),'left':(45,45),'right':(-45,-45),'s_left':(45,-45),'s_right':(-45,45),'front':(50,0),'rear':(0,50)}

def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

class Snake:
    def __init__(self,mode='fused',seed=0):
        self.info=build();self.m=mujoco.MjModel.from_xml_path(str(ROOT/'snake.xml'))
        self.d=mujoco.MjData(self.m);self.kin=mujoco.MjData(self.m)
        self.config=json.loads((ROOT.parent/'parameters.json').read_text());self.prop=Propulsion(self.config)
        self.mode=mode;self.mass=float(self.m.body_mass.sum());self.dt=.01;self.physics_dt=.002
        self.names=self.info['rotors'];self.shape_names=self.info['shape_joints']
        self.shape_q=np.array([self.m.joint(n).qposadr[0] for n in self.shape_names])
        self.tilt_q=np.array([self.m.joint(n+'_tilt').qposadr[0] for n in self.names])
        self.forces=np.array([self.m.actuator(n+'_force').id for n in self.names]);self.torques=np.array([self.m.actuator(n+'_reaction').id for n in self.names]);self.servos=np.array([self.m.actuator(n+'_servo').id for n in self.names])
        self.sites=np.array([self.m.site(n+'_thrust').id for n in self.names])
        self.sign=np.array([1,-1]*3);self.hover_rpm=self.prop.rpm_for_thrust(self.mass*9.81/6)
        self.reset(seed)
    def reset(self,seed=0):
        mujoco.mj_resetData(self.m,self.d);mujoco.mj_resetData(self.m,self.kin)
        self.rng=np.random.default_rng(720+seed);self.nav=FusedNavigation(self.prop,self.hover_rpm,self.physics_dt,self.config)
        self.aiding=AidingSensors(self.config,seed+900)
        self.target=np.zeros(32);self.shape_command=np.zeros(32);self.preset='straight'
        self.rpm=np.ones(6)*self.hover_rpm;self.rpm_command=self.rpm.copy();self.tilt_command=np.zeros(6)
        self.push_until=0;self.push_wrench=np.zeros(6);self.force_integral=np.zeros(3)
        mujoco.mj_forward(self.m,self.d)
        self.drive=TendonDrive(self.m,self.d,self.info);self.shape_filter=ShapeEstimator()
        self.apply_actuation();mujoco.mj_forward(self.m,self.d)
        self.allocate()
        self.imu=SampledIMU(self.m,self.d,self.config,self.rng)
        self.tip_imus=[]
        for station,bias in [('front_tip',[.0002,-.00015,.00045]),('rear_tip',[-.00015,.0002,-.00025])]:
            config=self.config|{'imu_gyro_residual_bias_rad_s':bias}
            self.tip_imus.append(SampledIMU(self.m,self.d,config,self.rng,station+'_imu',station+'_gyro'))
    def shape(self,name):
        angles=PRESETS[name];self.preset=name
        self.target=np.r_[np.ones(16)*np.deg2rad(angles[0])/16,np.ones(16)*np.deg2rad(angles[1])/16]
    def push(self):
        self.push_wrench=np.array([.8,-.5,.2,.01,-.01,.02]);self.push_until=self.d.time+.3
    def truth_state(self):
        return self.d.qpos[:3].copy(),self.d.qvel[:3].copy(),Rotation.from_quat(self.d.qpos[3:7],scalar_first=True),self.d.qvel[3:6].copy()
    def estimated_state(self):
        if self.mode=='truth':
            return self.truth_state()
        return self.nav.p.copy(),self.nav.v.copy(),self.nav.R,self.nav.omega.copy()
    def geometry(self):
        # Geometry receives reconstructed shape from the encoder + station IMU filter.
        self.kin.qpos[:]=self.m.qpos0;self.kin.qpos[:3]=0
        self.kin.qpos[self.shape_q]=self.shape_filter.joints
        self.kin.qpos[self.tilt_q]=0
        mujoco.mj_forward(self.m,self.kin)
        com=self.kin.subtree_com[1].copy();I=np.zeros((3,3))
        for b in range(1,self.m.nbody):
            R=self.kin.ximat[b].reshape(3,3);r=self.kin.xipos[b]-com
            I+=R@np.diag(self.m.body_inertia[b])@R.T+self.m.body_mass[b]*(r@r*np.eye(3)-np.outer(r,r))
        return com,I
    def allocate(self):
        p,v,rot,omega=self.estimated_state();R=rot.as_matrix()
        com,I=self.geometry()
        ep=np.array([0,0,1])-p
        self.force_integral=np.clip(self.force_integral+ep*self.dt,-.15,.15)
        acc=2.*ep-2.6*v+.15*self.force_integral
        acc=np.clip(acc,-2,2)
        Fworld=self.mass*(acc+[0,0,9.81]);z=Fworld/np.linalg.norm(Fworld)
        y=np.cross(z,[1,0,0]);y/=np.linalg.norm(y);x=np.cross(y,z)
        Rd=np.column_stack([x,y,z]);err=Rotation.from_matrix(Rd.T@R).as_rotvec()
        torque=I@(-np.array([55,55,8])*err-np.array([13,13,4])*omega)+np.cross(omega,I@omega)
        Fb=np.array([0,0,max(1.,Fworld@R[:,2])])
        desired=np.r_[Fb,torque+np.cross(com,Fb)]
        A=np.zeros((6,12))
        # Reaction ratio uses predicted motor state, not a measured aerodynamic torque.
        ratios=self.prop.torque(self.rpm_command)/np.maximum(self.prop.thrust(self.rpm_command),.01)
        for i,sid in enumerate(self.sites):
            B=self.kin.site_xmat[sid].reshape(3,3);r=self.kin.site_xpos[sid]
            for c,axis in [(i,B[:,2]),(i+6,B[:,0])]:
                A[:3,c]=axis;A[3:,c]=np.cross(r,axis)+self.sign[i]*ratios[i]*axis
        weights=np.array([1,1,1,4,4,3]);Aw=weights[:,None]*A
        nominal=np.r_[np.full(6,self.mass*9.81/6),np.zeros(6)]
        forces=np.linalg.lstsq(np.vstack([Aw,.2*np.eye(12)]),np.r_[weights*desired,.2*nominal],rcond=None)[0]
        vertical=np.clip(forces[:6],.05,float(self.prop.thrust(self.prop.max_rpm)))
        horiz=np.clip(forces[6:],-vertical*np.tan(.55),vertical*np.tan(.55))
        thrust=np.minimum(np.hypot(vertical,horiz),self.prop.thrust(self.prop.max_rpm))
        self.tilt_command=np.arctan2(horiz,vertical)
        self.rpm_command=np.array([self.prop.rpm_for_thrust(float(t)) for t in thrust])
        self.allocation_residual=float(np.linalg.norm(A@np.r_[vertical,horiz]-desired))
    def apply_actuation(self):
        self.d.ctrl[self.forces]=self.prop.thrust(self.rpm)
        self.d.ctrl[self.torques]=self.prop.torque(self.rpm)
        self.d.ctrl[self.servos]=self.tilt_command
        self.drive.command(self.shape_command)
        self.drive.apply(self.d)
    def step(self,perturb=None):
        self.shape_command+=np.clip(self.target-self.shape_command,-.012*self.dt,.012*self.dt)
        self.allocate()
        for _ in range(5):
            self.rpm=self.prop.advance(self.rpm,self.rpm_command,self.physics_dt)
            self.apply_actuation();self.d.xfrc_applied[:]=0
            # Recompute the viewer's drag spring at every physics substep.
            # sync() alone writes a force that the clearing above would erase.
            if perturb is not None:
                mujoco.mjv_applyPerturbForce(self.m,self.d,perturb)
            if self.d.time<self.push_until:self.d.xfrc_applied[1]+=self.push_wrench
            mujoco.mj_step(self.m,self.d)
            mujoco.mj_forward(self.m,self.d)
            gyro,accel=self.imu.sample(self.m,self.d,self.physics_dt)
            tip_samples=[sensor.sample(self.m,self.d,self.physics_dt) for sensor in self.tip_imus]
            self.shape_filter.update(self.drive.encoders(self.d,self.rng),[(gyro,accel)]+tip_samples,self.physics_dt)
            if self.mode!='truth':
                # Actuator predictors inherited from the baseline are not feedback inputs.
                self.nav.update(gyro,accel,np.r_[[self.hover_rpm/10000]*2,0,0])
                measurement=self.aiding.sample(self.m,self.d)
                if measurement is not None:self.nav.correct(*measurement)
        mujoco.mj_forward(self.m,self.d)
    def status(self):
        return dict(time=round(self.d.time,2),mode=self.mode,shape=self.preset,estimated_position=self.nav.p.round(3).tolist(),true_position=self.d.qpos[:3].round(3).tolist(),rpm=self.rpm.round().astype(int).tolist(),shape_estimated_deg=[float(np.rad2deg(self.shape_filter.sections[0].sum())),float(np.rad2deg(self.shape_filter.sections[1].sum()))],mass_kg=self.mass,tension_range_N=[float(self.drive.tension.min()),float(self.drive.tension.max())],spool_torque_max_Nm=float(abs(self.drive.motor_torque).max()))

if __name__=='__main__':
    s=Snake(mode='truth');print('mass',s.mass,'hover',s.hover_rpm,flush=True)
    for i in range(3000):
        if i==500:s.shape('left')
        if i==1500:s.shape('right')
        s.step()
        if (i+1)%500==0:print(s.status(),flush=True)
        if s.d.ncon:print('CONTACT',s.d.time);break
