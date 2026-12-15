"""Dynamic morphing snake with sensor-based navigation and shape-aware allocation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from propulsion import Propulsion
from landmark_navigation import LandmarkNavigation as FusedNavigation, LandmarkSensor
from aiding_sensors import AidingSensors
from build_compact import build
from build_snake import ROOT
from imu_sensor import SampledIMU
from compact_drive import TendonDrive, COUNTS
from compact_estimator import ShapeEstimator
from centroidal import CentroidalObserver, composite_inertia
from gimbal_prediction import GimbalPrediction
from priority_allocation import allocate_priority
# Each arm: total local x/y bending components in degrees.
PRESETS={
 'straight':((0,0),(0,0),(0,0)),
 'left':((20,0),(-20,0),(-20,0)), 'right':((-20,0),(20,0),(20,0)),
 's_left':((20,0),(20,0),(-20,0)), 's_right':((-20,0),(-20,0),(20,0)),
 'front':((20,0),(0,0),(0,0)), 'rear':((0,0),(0,0),(20,0)),
 'up':((0,15),(0,0),(0,-15)), 'down':((0,-15),(0,0),(0,15)),
 's_vertical':((0,15),(0,10),(0,15)),
 'spatial':((15,10),(-10,8),(-15,-10)), 'spatial_reverse':((-15,-10),(10,-8),(15,10))}

def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

class CompactSnake:
    def __init__(self,mode='fused',seed=0,model_builder=build,estimator_factory=None,dynamic_compensation=True,baseline=False):
        self.baseline=baseline
        self.morph_rate=.12
        self.close_scale=1.035
        self.dynamic_compensation=dynamic_compensation
        self.info=model_builder();self.estimator_factory=estimator_factory
        self.m=mujoco.MjModel.from_xml_path(self.info.get('model_path',str(ROOT/'snake.xml')))
        self.d=mujoco.MjData(self.m);self.kin=mujoco.MjData(self.m)
        self.config=json.loads((ROOT.parent/'parameters.json').read_text())
        self.config['flow_sensor_offset_m']=self.info.get('flow_sensor_offset_m',[0,0,-.085])
        spin=self.info['rotor_dynamics']
        self.config.update(motor_model=spin['motor_model'],thrust_curve='pchip',
                           reaction_kq_Nm_per_rad_s_squared=spin['reaction_kq_Nm_per_rad_s_squared'],
                           motor_time_constant_s=spin['speed_time_constant_s'])
        self.prop=Propulsion(self.config)
        self.mode=mode;self.mass=float(self.m.body_mass.sum());self.dt=.01;self.physics_dt=.002
        self.names=self.info['rotors'];self.shape_names=self.info['shape_joints']
        self.shape_q=np.array([self.m.joint(n).qposadr[0] for n in self.shape_names])
        self.shape_v=np.array([self.m.joint(n).dofadr[0] for n in self.shape_names])
        self.tilt_q=np.array([self.m.joint(n+'_'+axis).qposadr[0] for n in self.names for axis in ['roll','pitch']])
        self.forces=np.array([self.m.actuator(n+'_force').id for n in self.names]);self.torques=np.array([self.m.actuator(n+'_reaction').id for n in self.names]);self.servos=np.array([self.m.actuator(n+'_'+axis+'_servo').id for n in self.names for axis in ['roll','pitch']])
        self.tilt_v=np.array([self.m.joint(n+'_'+axis).dofadr[0] for n in self.names for axis in ['roll','pitch']])
        self.mounts=np.array([self.m.body(n+'_plane_mount').id for n in self.names])
        self.sites=np.array([self.m.site(n+'_thrust').id for n in self.names])
        self.spin_v=np.array([self.m.joint(n+'_spin').dofadr[0] for n in self.names])
        self.spin_motors=np.array([self.m.actuator(n+'_spin_motor').id for n in self.names])
        self.spin_config=self.info['rotor_dynamics']
        self.sign=np.array([1,-1]);self.hover_rpm=self.prop.rpm_for_thrust(self.mass*9.81/2)
        self.reset(seed)
    def reset(self,seed=0):
        mujoco.mj_resetData(self.m,self.d);mujoco.mj_resetData(self.m,self.kin)
        self.rng=np.random.default_rng(720+seed);self.nav=FusedNavigation(self.prop,self.hover_rpm,self.physics_dt,self.config)
        self.aiding=AidingSensors(self.config,seed+900)
        self.landmarks=LandmarkSensor(self.config["flow_sensor_offset_m"],seed)
        self.latch_id=self.m.equality('compact_latch').id;self.want_latch=False
        self.dock_sites=[self.m.site(n+'_imu').id for n in ['left','right']]
        self.target=np.zeros((3,2,2));self.shape_command=np.zeros((3,2,2));self.preset='straight';self.shape_trim=np.zeros((3,2,2))
        self.d.qvel[self.spin_v]=-self.sign*self.hover_rpm*2*np.pi/60
        self.spin_motor_torque=np.zeros(2)
        self.rpm=np.ones(2)*self.hover_rpm;self.rpm_command=self.rpm.copy();self.tilt_command=np.zeros(4)
        self.push_until=0;self.push_wrench=np.zeros(6);self.force_integral=np.zeros(3);self.allocated=None;self.allocation_failures=0;self.allocation_fallbacks=0
        mujoco.mj_forward(self.m,self.d)
        self.drive=TendonDrive(self.m,self.d,self.info);self.shape_filter=ShapeEstimator(spool_matrix=self.drive.H) if self.estimator_factory is None else self.estimator_factory(self.info)
        self.feedback_rng=np.random.default_rng(19700+seed)
        self.tilt_feedback=np.zeros(4);self.speed_feedback=-self.sign*self.rpm*2*np.pi/60;self.raw_speed_feedback=self.speed_feedback.copy()
        self.centroidal=CentroidalObserver(self.m,self.shape_q,self.shape_v,self.tilt_q,self.tilt_v,self.spin_v,self.drive.q,self.drive.v,self.sites,self.spin_config['spin_inertia_kg_m2'],self.dt)
        self.previous_support=None;self.desired_rate=np.zeros(3);self.alpha_command=np.zeros(3);self.angular_accel=np.zeros(3);self.previous_omega=None
        self.previous_com_reference=None;self.com_reference_velocity=np.zeros(3);self.com_reference_acceleration=np.zeros(3)
        self.apply_actuation();mujoco.mj_forward(self.m,self.d)
        self.allocate()
        self.imu=SampledIMU(self.m,self.d,self.config,self.rng)
        self.tip_imus=[]
        for station,bias in [('left',[.0002,-.00015,.00045]),('middle',[-.00015,.0002,-.00025]),('right',[.0001,.0001,-.0001])]:
            config=self.config|{'imu_gyro_residual_bias_rad_s':bias}
            self.tip_imus.append(SampledIMU(self.m,self.d,config,self.rng,station+'_imu',station+'_imu_gyro'))
    def prop_centers(self,data=None):
        d=self.d if data is None else data
        return d.site_xpos[self.sites].copy()
    def shape(self,name):
        self.want_latch=name=='ring_close'
        if name=='ring_close':
            self.preset=name;self.target=np.zeros((3,2,2))
            self.target[:,:,0]=np.array(self.info["ring_sections_rad"])
            return
        self.d.eq_active[self.latch_id]=0
        angles=PRESETS['straight' if name=='ring_open' else name];self.preset=name
        self.target=np.deg2rad(np.array(angles))[:,None,:]*COUNTS[None,:,None]/COUNTS.sum()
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
        self.kin.qpos[self.tilt_q]=self.tilt_feedback
        mujoco.mj_forward(self.m,self.kin)
        return composite_inertia(self.m,self.kin)
    def sample_actuator_feedback(self):
        # Dedicated encoder/ESC sensor bridge; independent RNG preserves IMU trials.
        self.tilt_feedback=self.d.qpos[self.tilt_q].copy()+self.feedback_rng.normal(0,.0005,4)+np.array([.0003,-.0002,.0002,-.0003])
        observed=self.d.qvel[self.spin_v].copy()+self.feedback_rng.normal(0,.5,2)
        self.raw_speed_feedback=observed.copy()
        self.speed_feedback+=(1-np.exp(-self.dt/.02))*(observed-self.speed_feedback)
    def allocate(self):
        p,v,rot,omega=self.estimated_state();R=rot.as_matrix()
        com,I=self.geometry()
        self.centroidal.update(self.shape_filter.joints,self.tilt_feedback,self.drive.encoder_reading,self.speed_feedback)
        points=self.kin.site_xpos[self.sites];line=points[1]-points[0];line/=np.linalg.norm(line)
        normal=points.mean(axis=0)-com;normal-=line*(normal@line);normal/=np.linalg.norm(normal)
        tangent=np.cross(normal,line);tangent/=np.linalg.norm(tangent)
        support=np.column_stack([line,tangent,normal])
        # Control the centroidal translation directly. The reference COM follows
        # the shape-dependent trim while the requested A-station position stays fixed.
        # Feeding measured angular acceleration into the desired attitude created
        # an acceleration feedback loop through the position and attitude controllers.
        reference_offset=support.T@com
        old_reference_velocity=self.com_reference_velocity.copy()
        if self.previous_com_reference is not None:
            self.com_reference_velocity+=(1-np.exp(-self.dt/.08))*((reference_offset-self.previous_com_reference)/self.dt-self.com_reference_velocity)
            self.com_reference_acceleration+=(1-np.exp(-self.dt/.12))*((self.com_reference_velocity-old_reference_velocity)/self.dt-self.com_reference_acceleration)
        self.previous_com_reference=reference_offset.copy()
        com_position=p+R@com
        com_velocity=v+R@(np.cross(omega,com)+self.centroidal.cvel)
        ep=np.array([0,0,1])+reference_offset-com_position
        self.force_integral=np.clip(self.force_integral+ep*self.dt,-.5,.5)
        # Follow the moving COM reference with enough bandwidth to arrest
        # lateral motion as the two thrust axes return to a straight line.
        kp,kd=(3.,3.5) if self.baseline else (9.,5.)
        acc=np.clip(kp*ep-kd*(com_velocity-self.com_reference_velocity)+.25*self.force_integral+self.com_reference_acceleration,-2,2)
        if self.previous_omega is not None:
            self.angular_accel+=(1-np.exp(-self.dt/.12))*((omega-self.previous_omega)/self.dt-self.angular_accel)
        self.previous_omega=omega.copy()
        Fworld=self.mass*(acc+[0,0,9.81]);z=Fworld/np.linalg.norm(Fworld)
        y=np.cross(z,[1,0,0]);y/=np.linalg.norm(y);x=np.cross(y,z)
        Rd=np.column_stack([x,y,z])@np.column_stack([line,tangent,normal]).T;err=Rotation.from_matrix(Rd.T@R).as_rotvec()
        # Feed forward only the changing support geometry. Differentiating the
        # full position-feedback attitude would feed navigation noise back as rate.
        support=np.column_stack([line,tangent,normal])
        if self.previous_support is not None:
            relative_rate=Rotation.from_matrix(support.T@self.previous_support).as_rotvec()/self.dt
            rate_world=np.column_stack([x,y,z])@relative_rate
            tau=.30 if self.baseline else .12
            self.desired_rate+=(1-np.exp(-self.dt/tau))*(rate_world-self.desired_rate)
        self.previous_support=support.copy()
        rate_error=omega-R.T@self.desired_rate
        # Roll about the station line couples strongly to lateral acceleration.
        roll_p,roll_d=(25.,12.) if self.baseline else (120.,22.)
        alpha=-np.array([roll_p,20,8])*err-np.array([roll_d,12,6])*rate_error
        self.alpha_command=alpha.copy()
        gyro_predictor=GimbalPrediction(self.m,self.kin,self.tilt_v,self.tilt_q,self.servos,self.sites,self.speed_feedback,self.spin_config['spin_inertia_kg_m2'],self.centroidal.rates[self.centroidal.tilt_slice],self.dt)
        # Shape-induced gyro stays in the bias; commanded gimbal gyro is solved
        # with the candidate thrust direction and its physical servo response.
        bias=self.centroidal.torque_bias(omega)-gyro_predictor.observed_gyro
        torque=I@alpha+(bias if self.dynamic_compensation else np.cross(omega,I@omega))
        Fb=R.T@Fworld;desired=np.r_[Fworld,torque]
        A=np.zeros((6,6));Bshape=np.zeros((len(self.shape_v),6))
        ratios=self.prop.torque(self.rpm_command)/np.maximum(self.prop.thrust(self.rpm_command),.01)
        for i,sid in enumerate(self.sites):
            jp=np.zeros((3,self.m.nv));jr=jp.copy();mujoco.mj_jacSite(self.m,self.kin,jp,jr,int(sid))
            B=self.kin.xmat[self.mounts[i]].reshape(3,3);r=self.kin.site_xpos[sid];sl=slice(3*i,3*i+3)
            A[:3,sl]=B;A[3:,sl]=(skew(r)+self.sign[i]*ratios[i]*np.eye(3))@B
            Bshape[:,sl]=(jp[:,self.shape_v].T+self.sign[i]*ratios[i]*jr[:,self.shape_v].T)@B
        # Torque tracking is about COM, independent of any unmatched force.
        A[3:]-=skew(com)@A[:3]
        A[:3]=R@A[:3]
        weights=np.array([5,5,10,60,30,30]);Aw=weights[:,None]*A
        nominal=np.tile([0,0,self.mass*9.81/2],2)
        cost=np.vstack([Aw,.25*Bshape,.03*np.eye(6)])
        rhs=np.r_[weights*desired,.25*self.kin.qfrc_bias[self.shape_v],.03*nominal]
        limit=float(self.prop.thrust(self.prop.max_rpm));tan=np.tan(.65)
        def limits(f):
            f=f.reshape(2,3)
            return np.r_[limit**2-np.sum(f*f,axis=1),tan**2*f[:,2]**2-np.sum(f[:,:2]**2,axis=1)]
        # Candidate thrust changes target speed and therefore the motor reaction.
        # Include this in the solve, rather than feeding back a delayed spin derivative.
        axes=self.kin.site_xmat[self.sites].reshape(2,3,3)[:,:,2]
        J=self.spin_config['spin_inertia_kg_m2'];tau=self.spin_config['speed_time_constant_s']
        # Motor acceleration depends on the current ESC sample, not the lagged
        # momentum-observer speed. Filtering this difference overpredicts reaction.
        measured=self.raw_speed_feedback;drag=-np.sign(measured)*self.prop.torque(np.abs(measured)*60/(2*np.pi))
        motor_limit=self.spin_config['motor_torque_limit_Nm']
        def residual_jac(f):
            residual=cost@f-rhs;jac=cost.copy()
            if self.dynamic_compensation:
                gyro,gyro_jac=gyro_predictor.predict(f)
                residual[3:6]-=weights[3:6]*gyro
                jac[3:6]-=weights[3:6,None]*gyro_jac
                for i in range(2):
                    sl=slice(3*i,3*i+3);T=float(np.linalg.norm(f[sl]))
                    rpm=self.prop.rpm_for_thrust(float(np.clip(T,0,limit)))
                    target=-self.sign[i]*rpm*2*np.pi/60
                    raw=J*(target-measured[i])/tau-drag[i]
                    hacc=np.clip(raw,-motor_limit,motor_limit)+drag[i]
                    residual[3:6]-=weights[3:6]*hacc*axes[i]
                    if abs(raw)<motor_limit and 0<T<limit:
                        slope=self.prop.thrust_slope(rpm)
                        dh=-self.sign[i]*J/tau*(2*np.pi/60)/max(slope,1e-8)
                        jac[3:6,sl]-=weights[3:6,None]*np.outer(axes[i],dh*f[sl]/T)
            return residual,jac
        def objective(f):
            residual,jac=residual_jac(f)
            return .5*residual@residual,jac.T@residual
        self.allocation_objective=objective
        result,diagnostic=allocate_priority(residual_jac,self.allocated,nominal,limit,tan)
        self.allocation_diagnostic=diagnostic
        self.allocation_fallbacks=getattr(self,'allocation_fallbacks',0)+diagnostic['fallbacks']
        if not diagnostic['feasible']:self.allocation_failures+=1
        f=result.reshape(2,3)
        thrust=np.linalg.norm(f,axis=1);u=f/thrust[:,None]
        self.tilt_command=np.column_stack([np.arctan2(-u[:,1],u[:,2]),np.arcsin(np.clip(u[:,0],-1,1))]).ravel()
        self.rpm_command=np.array([self.prop.rpm_for_thrust(float(t)) for t in thrust]);self.allocated=f.ravel()
        residual,_=residual_jac(f.ravel())
        self.predicted_gimbal_gyro=gyro_predictor.predict(f.ravel())[0]
        self.predicted_spin_accel_torque=((cost@f.ravel()-rhs)[3:6]-residual[3:6])/weights[3:6]-self.predicted_gimbal_gyro
        self.allocation_residual=float(np.linalg.norm(residual[:6]/weights))
    def apply_actuation(self):
        # Actual motor encoder/ESC speed; no prescribed speed overwrite.
        signed_speed=self.d.qvel[self.spin_v]
        self.rpm=np.abs(signed_speed)*60/(2*np.pi)
        J=self.spin_config['spin_inertia_kg_m2'];tau=self.spin_config['speed_time_constant_s']
        drag=-np.sign(signed_speed)*self.prop.torque(self.rpm)
        target=-self.sign*self.rpm_command*2*np.pi/60
        limit=self.spin_config['motor_torque_limit_Nm']
        self.spin_motor_torque=np.clip(J*(target-signed_speed)/tau-drag,-limit,limit)
        self.d.ctrl[self.spin_motors]=self.spin_motor_torque
        self.d.ctrl[self.forces]=self.prop.thrust(self.rpm)
        self.d.ctrl[self.torques]=drag/self.sign
        # Plant-only STS3032 torque/speed envelope, separate from sensor feedback.
        spec=self.info['vector_servo']
        q=self.d.qpos[self.tilt_q];v=self.d.qvel[self.tilt_v]
        kp=self.m.actuator_gainprm[self.servos,0]
        kv=-self.m.actuator_biasprm[self.servos,2]
        torque=kp*(self.tilt_command-q)-kv*v
        bound=np.clip(spec['stall_Nm']*(1-np.sign(torque)*v/spec['no_load_rad_s']),0,spec['rated_Nm'])
        self.d.ctrl[self.servos]=q+(kv*v+np.clip(torque,-bound,bound))/kp
        self.drive.command(self.shape_command+self.shape_trim)
        self.drive.apply(self.d)
    def step(self,perturb=None):
        # Keep the geometric docking solution separate from cable compliance trim.
        target=self.target*self.close_scale if self.want_latch else self.target
        increment=COUNTS[None,:,None]*self.morph_rate*self.dt
        self.shape_command+=np.clip(target-self.shape_command,-increment,increment)
        self.shape_trim=np.clip(self.shape_trim+.2*(self.shape_command-self.shape_filter.sections)*self.dt,-.08,.08)
        self.sample_actuator_feedback()
        self.allocate()
        for _ in range(5):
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
                self.nav.correct_landmarks(self.landmarks.sample(self.m,self.d))
        mujoco.mj_forward(self.m,self.d)
        if self.want_latch and not self.d.eq_active[self.latch_id]:
            gap=np.linalg.norm(self.d.site_xpos[self.dock_sites[0]]-self.d.site_xpos[self.dock_sites[1]])
            velocities=[]
            for sid in self.dock_sites:
                vel=np.zeros(6);mujoco.mj_objectVelocity(self.m,self.d,mujoco.mjtObj.mjOBJ_SITE,sid,vel,0);velocities.append(vel[3:])
            if gap<.02 and np.linalg.norm(velocities[0]-velocities[1])<.12:self.d.eq_active[self.latch_id]=1
    def status(self):
        self.geometry()
        return dict(design="compact",latched=bool(self.d.eq_active[self.latch_id]),estimated_dock_gap_m=float(np.linalg.norm(self.kin.site_xpos[self.dock_sites[0]]-self.kin.site_xpos[self.dock_sites[1]])),time=round(self.d.time,2),mode=self.mode,shape=self.preset,estimated_position=self.estimated_state()[0].round(3).tolist(),true_position=self.d.qpos[:3].round(3).tolist(),rpm=self.rpm.round().astype(int).tolist(),shape_estimated_deg=np.rad2deg(self.shape_filter.sections[:,:,0].sum(axis=1)).tolist(),shape_spatial_deg=np.rad2deg(self.shape_filter.sections.sum(axis=1)).tolist(),mass_kg=self.mass,tension_range_N=[float(self.drive.tension.min()),float(self.drive.tension.max())],spin_motor_torque_Nm=self.spin_motor_torque.tolist(),spin_inertia_kg_m2=self.spin_config["spin_inertia_kg_m2"],spool_torque_max_Nm=float(abs(self.drive.motor_torque).max()),servo_torque_max_Nm=float(abs(self.drive.motor_torque).max()/self.drive.gain),servo_model=self.info["spool_servo"]["model"],spool_reduction=self.drive.gear,spool_radius_mm=self.drive.radius*1000)

if __name__=='__main__':
    s=CompactSnake(mode='truth');print('mass',s.mass,'hover',s.hover_rpm,flush=True)
    for i in range(3000):
        if i==500:s.shape('left')
        if i==1500:s.shape('right')
        s.step()
        if (i+1)%500==0:print(s.status(),flush=True)
        if s.d.ncon:print('CONTACT',s.d.time);break
