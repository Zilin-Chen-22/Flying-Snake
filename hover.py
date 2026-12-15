"""RPM propulsion, full-state benchmark and six-axis-only inertial feedback."""
import argparse, json, time
from queue import SimpleQueue
from pathlib import Path
import numpy as np
import mujoco
from scipy.linalg import solve_discrete_are
from build_model import build
from propulsion import Propulsion
from imu_navigation import ImuNavigation
from fused_navigation import FusedNavigation
from aiding_sensors import AidingSensors
ROOT=Path(__file__).resolve().parent
PUSHES = {
    'I': [0.6,0,0,0,0,0], 'K': [-0.6,0,0,0,0,0],
    'J': [0,0.6,0,0,0,0], 'L': [0,-0.6,0,0,0,0],
    'U': [0,0,0.6,0,0,0], 'O': [0,0,-0.6,0,0,0],
    'T': [0,0,0,0,0.015,0], 'Y': [0,0,0,0,0,0.015],
}

class Simulation:
    def __init__(self,initial=True,mode='truth',config=None):
        self.config=json.loads((ROOT/'parameters.json').read_text()) if config is None else config.copy()
        self.mode=mode
        self.prop=Propulsion(self.config)
        build()
        self.m=mujoco.MjModel.from_xml_path(str(ROOT/'model.xml'))
        self.d=mujoco.MjData(self.m)
        self.mass=float(self.m.body_mass.sum())
        self.hover_thrust=self.mass*9.81/2
        self.hover_rpm=self.prop.rpm_for_thrust(self.hover_thrust)
        self.u0=np.array([self.hover_rpm/10000]*2+[0.,0.])
        self.q0=self.m.qpos0.copy()
        self.n=2*self.m.nv+2
        self.substeps=5; self.dt=self.m.opt.timestep*self.substeps
        self.low=np.array([0,0,-.610865,-.610865])
        self.high=np.array([self.prop.max_rpm/10000]*2+[.610865,.610865])
        self.reset(False)
        self.A,self.B=self.linearize()
        Q=np.diag([35,35,60,100,100,60,1,1,12,12,18,6,6,5,.03,.03,.5,.5])
        # Input speed is scaled by 10000 rpm; weights match old thrust scale locally.
        slope=float((self.prop.thrust(self.hover_rpm+1)-self.prop.thrust(self.hover_rpm-1))/2*10000)
        R=np.diag([.7*slope**2]*2+[8.,8.])
        P=solve_discrete_are(self.A,self.B,Q,R)
        self.K=np.linalg.solve(R+self.B.T@P@self.B,self.B.T@P@self.A)
        self.poles=np.linalg.eigvals(self.A-self.B@self.K)
        self.reset(initial)
    def reset(self,initial=True,seed=0):
        mujoco.mj_resetData(self.m,self.d)
        self.rpm=np.full(2,self.hover_rpm); self.command=self.u0.copy()
        self.push_until=0.; self.push_wrench=np.zeros(6)
        self.rng=np.random.default_rng(self.config['seed']+seed)
        self.nav=(FusedNavigation(self.prop,self.hover_rpm,self.m.opt.timestep,self.config)
                  if self.mode=='fused' else ImuNavigation(self.prop,self.hover_rpm,self.m.opt.timestep))
        self.aiding=AidingSensors(self.config,self.config['seed']+seed)
        # IMU mode starts level at an assumed local origin, zero initial velocity.
        # It is NEVER initialized from truth position/orientation/velocity.
        if initial and self.mode=='truth':
            dx=np.zeros(self.m.nv); dx[:6]=[.12,-.08,-.15,.07,-.09,.06]
            if seed:
                rng=np.random.default_rng(seed)
                dx[:3]=rng.uniform(-.2,.2,3); dx[3:6]=rng.uniform(-.15,.15,3)
            mujoco.mj_integratePos(self.m,self.d.qpos,dx,1.)
        self.set_actuation(self.d,self.rpm,self.command)
        mujoco.mj_forward(self.m,self.d)
    def state(self,d=None,rpm=None):
        """Ground truth: used ONLY by benchmark feedback and evaluation."""
        d=self.d if d is None else d; rpm=self.rpm if rpm is None else rpm
        dq=np.zeros(self.m.nv)
        mujoco.mj_differentiatePos(self.m,dq,1.,self.q0,d.qpos)
        return np.r_[dq,d.qvel,(rpm-self.hover_rpm)/10000]
    def set_actuation(self,d,rpm,command):
        d.ctrl[:2]=self.prop.thrust(rpm)
        d.ctrl[2:4]=command[2:]
        d.ctrl[4:6]=self.prop.torque(rpm)
    def transition(self,x,u):
        d=mujoco.MjData(self.m); d.qpos[:]=self.q0
        mujoco.mj_integratePos(self.m,d.qpos,x[:self.m.nv],1.)
        d.qvel[:]=x[self.m.nv:2*self.m.nv]
        rpm=self.hover_rpm+x[-2:]*10000
        command=self.u0+u
        for _ in range(self.substeps):
            rpm=self.prop.advance(rpm,command[:2]*10000,self.m.opt.timestep)
            self.set_actuation(d,rpm,command); mujoco.mj_step(self.m,d)
        return self.state(d,rpm)
    def linearize(self):
        e=1e-5; z=np.zeros(self.n); u=np.zeros(4)
        A=np.column_stack([(self.transition(z+np.eye(self.n)[i]*e,u)-self.transition(z-np.eye(self.n)[i]*e,u))/(2*e) for i in range(self.n)])
        B=np.column_stack([(self.transition(z,u+np.eye(4)[i]*e)-self.transition(z,u-np.eye(4)[i]*e))/(2*e) for i in range(4)])
        return A,B
    def push(self,wrench,duration=.3):
        self.push_wrench=np.asarray(wrench,dtype=float).copy(); self.push_until=self.d.time+duration
    def imu_sample(self):
        # Only this sensor bridge reads MuJoCo sensor data; estimator sees six floats.
        gyro=self.d.sensor('gyro').data.copy()
        accel=self.d.sensor('accelerometer').data.copy()
        if self.mode in ('imu','fused'):
            gyro+=np.array(self.config['imu_gyro_residual_bias_rad_s'])+self.rng.normal(0,self.config['imu_gyro_noise_std_rad_s'],3)
            accel+=np.array(self.config['imu_accel_residual_bias_m_s2'])+self.rng.normal(0,self.config['imu_accel_noise_std_m_s2'],3)
        return gyro,accel
    def feedback(self):
        return self.state() if self.mode=='truth' else self.nav.state()
    def step(self,wind=True):
        self.command=np.clip(self.u0-self.K@self.feedback(),self.low,self.high)
        for _ in range(self.substeps):
            self.d.xfrc_applied[:]=0
            if wind and 5 <= self.d.time < 5.3:
                self.d.xfrc_applied[1,:]=[.35,-.25,.1,.005,-.004,.003]
            if self.d.time<self.push_until: self.d.xfrc_applied[1,:]+=self.push_wrench
            self.rpm=self.prop.advance(self.rpm,self.command[:2]*10000,self.m.opt.timestep)
            self.set_actuation(self.d,self.rpm,self.command)
            if self.mode!='truth':
                # Recompute accelerations at current state with current actuator/external force.
                mujoco.mj_forward(self.m,self.d)
                gyro,accel=self.imu_sample()
                if self.mode=='fused':
                    self.nav.raw_gyro=gyro.copy()
                    measurement=self.aiding.sample(self.m,self.d)
                    if measurement is not None: self.nav.correct(*measurement)
                self.nav.update(gyro,accel,self.command)
            mujoco.mj_step(self.m,self.d)
        mujoco.mj_forward(self.m,self.d)

def test():
    from validate import run_validation
    run_validation()
    from validate_fused import run_validation as run_fused_validation
    run_fused_validation()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--test',action='store_true'); parser.add_argument('--mode',choices=['truth','imu-ideal','imu','fused'],default='fused'); parser.add_argument('--headless',action='store_true'); parser.add_argument('--seconds',type=float,default=20); args=parser.parse_args()
    (ROOT/'results').mkdir(exist_ok=True)
    if args.test: return test()
    if args.headless:
        from validate import flight, OUT
        OUT.mkdir(parents=True,exist_ok=True)
        print(json.dumps(flight(Simulation(mode=args.mode),seconds=args.seconds,label='manual_'+args.mode,out_dir=ROOT/'results'/('v3' if args.mode=='fused' else 'v2')),indent=2))
        return
    import mujoco.viewer
    s=Simulation(mode=args.mode); events=SimpleQueue()
    def key(k):
        if 0 <= k < 128: events.put(chr(k).upper())
    print(f'Mass {s.mass:.3f} kg | mode={s.mode} | hover {s.hover_rpm:.0f} rpm, {s.hover_thrust:.3f} N/rotor | R: reset | I/K: +/-X, J/L: +/-Y, U/O: +/-Z | T: pitch torque, Y: yaw torque | close: exit',flush=True)
    with mujoco.viewer.launch_passive(s.m,s.d,key_callback=key) as v:
        v.cam.lookat[:]=[0,0,.85]; v.cam.distance=1.8; v.cam.azimuth=135; v.cam.elevation=-22
        while v.is_running():
            start=time.monotonic()
            with v.lock():
                while not events.empty():
                    event=events.get()
                    if event=='R': s.reset()
                    elif event in PUSHES:
                        s.push(PUSHES[event])
                        print(f'Push {event}: {PUSHES[event]} for 0.3 s at t={s.d.time:.2f}',flush=True)
                s.step()
                # Visible arrows are decorations, forces are applied by site actuators.
                v.user_scn.ngeom=0
                for side in ['left','right']:
                    sid=s.m.site(side+'_thrust').id
                    p=s.d.site_xpos[sid].copy(); axis=s.d.site_xmat[sid].reshape(3,3)[:,2]
                    g=v.user_scn.geoms[v.user_scn.ngeom]
                    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.3,.95,.5,1.]))
                    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.006,p,p+axis*.14)
                    v.user_scn.ngeom+=1
                if s.d.time < s.push_until and np.linalg.norm(s.push_wrench[:3]) > 0:
                    p=s.d.xipos[1].copy()
                    g=v.user_scn.geoms[v.user_scn.ngeom]
                    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([1.,.2,.2,1.]))
                    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.01,p,p+s.push_wrench[:3]*.4)
                    v.user_scn.ngeom+=1
            v.sync()
            if int(s.d.time/s.dt) % 100 == 0:
                # Truth is printed for evaluation only, never routed to IMU feedback.
                print(f't={s.d.time:.1f}s rpm={s.rpm.round(0)} true_p={s.d.qpos[:3].round(3)} est_p={s.nav.p.round(3)}',flush=True)
            time.sleep(max(0,s.dt-(time.monotonic()-start)))
if __name__=='__main__': main()
