"""Dynamic morphing snake with sensor-based navigation and shape-aware allocation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from propulsion import Propulsion
from fused_navigation import FusedNavigation
from aiding_sensors import AidingSensors
from build_snake import build,ROOT
from imu_sensor import SampledIMU
from tendon_drive import TendonDrive
from shape_estimator import ShapeEstimator
# Each arm: total local x/y bending components in degrees.
PRESETS={'straight':((0,0),(0,0)),'left':((35,0),(35,0)),
         'right':((-35,0),(-35,0)),'s_left':((35,0),(-35,0)),
         's_right':((-35,0),(35,0)),'front':((35,0),(0,0)),
         'rear':((0,0),(35,0)),'up':((0,-20),(0,20)),
         'down':((0,20),(0,-20)),'s_vertical':((0,-20),(0,-20)),
         'spatial':((25,-18),(-25,18)),'spatial_reverse':((-25,18),(25,-18))}

def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

class Snake:
    def __init__(self,mode='fused',seed=0,model_builder=build,estimator_factory=None):
        self.info=model_builder();self.estimator_factory=estimator_factory
        self.m=mujoco.MjModel.from_xml_path(self.info.get('model_path',str(ROOT/'snake.xml')))
        self.d=mujoco.MjData(self.m);self.kin=mujoco.MjData(self.m)
        self.config=json.loads((ROOT.parent/'parameters.json').read_text());self.prop=Propulsion(self.config)
        self.mode=mode;self.mass=float(self.m.body_mass.sum());self.dt=.01;self.physics_dt=.002
        self.names=self.info['rotors'];self.shape_names=self.info['shape_joints']
        self.shape_q=np.array([self.m.joint(n).qposadr[0] for n in self.shape_names])
        self.shape_v=np.array([self.m.joint(n).dofadr[0] for n in self.shape_names])
        self.tilt_q=np.array([self.m.joint(n+'_tilt').qposadr[0] for n in self.names])
        self.forces=np.array([self.m.actuator(n+'_force').id for n in self.names]);self.torques=np.array([self.m.actuator(n+'_reaction').id for n in self.names]);self.servos=np.array([self.m.actuator(n+'_servo').id for n in self.names])
        self.sites=np.array([self.m.site(n+'_thrust').id for n in self.names])
        self.sign=np.array([1,-1]*3);self.hover_rpm=self.prop.rpm_for_thrust(self.mass*9.81/6)
        self.reset(seed)
    def reset(self,seed=0):
        mujoco.mj_resetData(self.m,self.d);mujoco.mj_resetData(self.m,self.kin)
        self.rng=np.random.default_rng(720+seed);self.nav=FusedNavigation(self.prop,self.hover_rpm,self.physics_dt,self.config)
        self.aiding=AidingSensors(self.config,seed+900)
        self.target=np.zeros((2,3,2));self.shape_command=np.zeros((2,3,2));self.preset='straight';self.shape_trim=np.zeros((2,3,2))
        self.rpm=np.ones(6)*self.hover_rpm;self.rpm_command=self.rpm.copy();self.tilt_command=np.zeros(6)
        self.push_until=0;self.push_wrench=np.zeros(6);self.force_integral=np.zeros(3);self.allocated=None;self.allocation_failures=0
        mujoco.mj_forward(self.m,self.d)
        self.drive=TendonDrive(self.m,self.d,self.info);self.shape_filter=ShapeEstimator() if self.estimator_factory is None else self.estimator_factory(self.info)
        self.apply_actuation();mujoco.mj_forward(self.m,self.d)
        self.allocate()
        self.imu=SampledIMU(self.m,self.d,self.config,self.rng)
        self.tip_imus=[]
        for station,bias in [('front_tip',[.0002,-.00015,.00045]),('rear_tip',[-.00015,.0002,-.00025])]:
            config=self.config|{'imu_gyro_residual_bias_rad_s':bias}
            self.tip_imus.append(SampledIMU(self.m,self.d,config,self.rng,station+'_imu',station+'_gyro'))
    def shape(self,name):
        angles=PRESETS[name];self.preset=name
        self.target=np.deg2rad(np.array(angles))[:,None,:]*np.array([4,6,6])[None,:,None]/16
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
        torque=I@(-np.array([35,20,8])*err-np.array([10,9,4])*omega)+np.cross(omega,I@omega)
        Fb=np.array([0,0,max(1.,Fworld@R[:,2])])
        desired=np.r_[Fb,torque+np.cross(com,Fb)]
        A=np.zeros((6,12));Bshape=np.zeros((64,12));lateral=np.zeros((12,12))
        # Reaction ratio uses predicted motor state, not a measured aerodynamic torque.
        ratios=self.prop.torque(self.rpm_command)/np.maximum(self.prop.thrust(self.rpm_command),.01)
        for i,sid in enumerate(self.sites):
            jacp=np.zeros((3,self.m.nv));jacr=np.zeros((3,self.m.nv))
            mujoco.mj_jacSite(self.m,self.kin,jacp,jacr,int(sid))
            B=self.kin.site_xmat[sid].reshape(3,3);r=self.kin.site_xpos[sid]
            for c,axis in [(i,B[:,2]),(i+6,B[:,0])]:
                lateral[2*i:2*i+2,c]=axis[:2]
                A[:3,c]=axis;A[3:,c]=np.cross(r,axis)+self.sign[i]*ratios[i]*axis
                Bshape[:,c]=(jacp[:,self.shape_v].T+self.sign[i]*ratios[i]*jacr[:,self.shape_v].T)@axis
        weights=np.array([10,10,10,12,12,10]);Aw=weights[:,None]*A
        nominal=np.r_[np.full(6,self.mass*9.81/6),np.zeros(6)]
        cost=np.vstack([Aw,4*Bshape,3*lateral,.7*np.eye(12)])
        rhs=np.r_[weights*desired,4*self.kin.qfrc_bias[self.shape_v],np.zeros(12),.7*nominal]
        Q=cost.T@cost;linear=cost.T@rhs
        limit=float(self.prop.thrust(self.prop.max_rpm));tangent=np.tan(.55)
        C=np.block([[tangent*np.eye(6),-np.eye(6)],[tangent*np.eye(6),np.eye(6)]])
        def disk_jac(f):return np.column_stack([-2*np.diag(f[:6]),-2*np.diag(f[6:])])
        solution=minimize(lambda f:.5*f@Q@f-linear@f,
            nominal if self.allocated is None else self.allocated,
            jac=lambda f:Q@f-linear,method='SLSQP',
            bounds=[(.05,limit)]*6+[(-limit,limit)]*6,
            constraints=[{'type':'ineq','fun':lambda f:C@f,'jac':lambda f:C},
                         {'type':'ineq','fun':lambda f:limit**2-f[:6]**2-f[6:]**2,'jac':disk_jac}],
            options={'ftol':1e-7,'maxiter':60})
        forces=solution.x
        if not solution.success:self.allocation_failures+=1
        # Numerical feasibility projection also makes optimizer failure bounded.
        vertical=np.clip(forces[:6],.05,limit)
        horiz=np.clip(forces[6:],-vertical*tangent,vertical*tangent)
        scale=np.minimum(1.,limit/np.maximum(np.hypot(vertical,horiz),1e-6))
        vertical*=scale;horiz*=scale;self.allocated=np.r_[vertical,horiz]
        thrust=np.hypot(vertical,horiz)
        self.tilt_command=np.arctan2(horiz,vertical)
        self.rpm_command=np.array([self.prop.rpm_for_thrust(float(t)) for t in thrust])
        self.allocation_residual=float(np.linalg.norm(A@np.r_[vertical,horiz]-desired))
    def apply_actuation(self):
        self.d.ctrl[self.forces]=self.prop.thrust(self.rpm)
        self.d.ctrl[self.torques]=self.prop.torque(self.rpm)
        self.d.ctrl[self.servos]=self.tilt_command
        self.drive.command(self.shape_command+self.shape_trim)
        self.drive.apply(self.d)
    def step(self,perturb=None):
        self.shape_command+=np.clip(self.target-self.shape_command,-np.array([4,6,6])[None,:,None]*.008*self.dt,np.array([4,6,6])[None,:,None]*.008*self.dt)
        self.shape_trim=np.clip(self.shape_trim+.2*(self.shape_command-self.shape_filter.sections)*self.dt,-.08,.08)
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
        return dict(time=round(self.d.time,2),mode=self.mode,shape=self.preset,estimated_position=self.estimated_state()[0].round(3).tolist(),true_position=self.d.qpos[:3].round(3).tolist(),rpm=self.rpm.round().astype(int).tolist(),shape_estimated_deg=[float(np.rad2deg(self.shape_filter.sections[0,:,0].sum())),float(np.rad2deg(self.shape_filter.sections[1,:,0].sum()))],shape_spatial_deg=np.rad2deg(self.shape_filter.sections.sum(axis=1)).tolist(),mass_kg=self.mass,tension_range_N=[float(self.drive.tension.min()),float(self.drive.tension.max())],spool_torque_max_Nm=float(abs(self.drive.motor_torque).max()))

if __name__=='__main__':
    s=Snake(mode='truth');print('mass',s.mass,'hover',s.hover_rpm,flush=True)
    for i in range(3000):
        if i==500:s.shape('left')
        if i==1500:s.shape('right')
        s.step()
        if (i+1)%500==0:print(s.status(),flush=True)
        if s.d.ncon:print('CONTACT',s.d.time);break
