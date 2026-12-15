"""Angular momentum conservation and analytic gyro check on actual MJCF."""
import json
from pathlib import Path
import numpy as np
import mujoco
from compact_simulation import CompactSnake

def momentum(m,d):
 mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d);return d.subtree_angmom[1].copy()
def run(outdir=None):
 s=CompactSnake();m=s.m;d=s.d;m.opt.gravity[:]=0
 d.qvel[:]=0;d.ctrl[:]=0;H0=momentum(m,d);d.ctrl[s.spin_motors[0]]=-.015
 for _ in range(50):mujoco.mj_step(m,d)
 H1=momentum(m,d)
 err=float(np.linalg.norm(H1-H0));speed=float(d.qvel[s.spin_v[0]]);body_rate=float(d.qvel[5])
 assert speed<0 and body_rate>0
 assert err<2e-6,(err,H1)
 # Reverse motor torque brakes the rotor and reverses the body's response.
 before=d.qvel[5];d.ctrl[s.spin_motors[0]]=.015
 for _ in range(25):mujoco.mj_step(m,d)
 assert d.qvel[5]<before
 # Odd-in-spin bias force equals J_r^T (Omega x H). This checks the
 # gyroscopic coupling at the actual gimbal, including its ancestor joints.
 mujoco.mj_resetData(m,d);d.ctrl[:]=0
 roll=m.joint('rotor_a_roll').dofadr[0];d.qvel[roll]=1.2
 biases=[]
 for sign in [1,-1]:
  d.qvel[s.spin_v[0]]=sign*2000.;mujoco.mj_forward(m,d);biases.append(d.qfrc_bias.copy())
 d.qvel[s.spin_v[0]]=2000.;mujoco.mj_forward(m,d)
 sid=s.sites[0];vel=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,int(sid),vel,0)
 axis=d.site_xmat[sid].reshape(3,3)[:,2];H=s.spin_config['spin_inertia_kg_m2']*2000*axis
 tau=np.cross(vel[:3],H);jp=np.zeros((3,m.nv));jr=jp.copy();mujoco.mj_jacSite(m,d,jp,jr,int(sid))
 actual=(biases[0]-biases[1])/2;expected=jr.T@tau
 gyro_error=float(np.max(np.abs(actual-expected)))
 assert gyro_error<1e-8,(gyro_error,actual,expected)
 result=dict(passed=True,spinup_total_angular_momentum_error=err,spinup_rotor_speed_rad_s=speed,spinup_body_z_rate_rad_s=body_rate,braking_reverses_reaction=True,gyro_torque_Nm=tau.tolist(),gyro_generalized_force_error=gyro_error,spin_inertia_kg_m2=s.spin_config['spin_inertia_kg_m2'])
 out=Path(__file__).parent/'results_spin' if outdir is None else Path(outdir)
 out.mkdir(parents=True,exist_ok=True);(out/'physics_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
 return result
if __name__=='__main__':run()
