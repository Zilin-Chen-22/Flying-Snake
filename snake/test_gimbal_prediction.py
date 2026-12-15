import json
from pathlib import Path
import numpy as np
import mujoco
from scipy.integrate import solve_ivp
from compact_simulation import CompactSnake
from gimbal_prediction import GimbalPrediction
ROOT=Path(__file__).parent;s=CompactSnake();m=s.m;d=s.kin
s.tilt_feedback[:]=[.12,-.18,-.13,.14];s.geometry()
rate=np.array([.2,-.3,.1,.25]);spin=np.array([-1900.,1800.]);J=s.spin_config['spin_inertia_kg_m2']
p=GimbalPrediction(m,d,s.tilt_v,s.tilt_q,s.servos,s.sites,spin,J,rate,s.dt)
biases=[]
for sign in [1,-1]:
 d.qvel[:]=0;d.qvel[s.tilt_v]=rate;d.qvel[s.spin_v]=sign*spin
 mujoco.mj_forward(m,d);biases.append(d.qfrc_bias[s.tilt_v].copy())
error=float(np.max(abs((biases[0]-biases[1])/2-p.gyro_matrix@rate)));assert error<1e-9
assert abs(rate@p.gyro_matrix@rate)<1e-12
K=m.actuator_gainprm[s.servos,0];D=-m.actuator_biasprm[s.servos,2]+m.dof_damping[s.tilt_v]
q=d.qpos[s.tilt_q].copy();command=q+np.array([.02,-.01,.015,-.025])
def rhs(t,x):return np.r_[x[4:],np.linalg.solve(p.mass,K*(command-x[:4])-D*x[4:]-p.gyro_matrix@x[4:])]
solution=solve_ivp(rhs,[0,s.dt],np.r_[q,rate],rtol=1e-11,atol=1e-12)
velocity_error=float(np.max(abs((solution.y[:4,-1]-q)/s.dt-(p.P@command+p.b))));assert velocity_error<1e-8
s.allocate();f=np.array([.2,-.1,6.,.1,.2,5.]);_,analytic=s.allocation_objective(f);eps=1e-5
numeric=np.array([(s.allocation_objective(f+np.eye(6)[j]*eps)[0]-s.allocation_objective(f-np.eye(6)[j]*eps)[0])/(2*eps) for j in range(6)])
grad_error=float(np.max(abs(numeric-analytic)));assert grad_error<1e-5
result=dict(passed=True,gyro_matrix_error=error,mean_velocity_prediction_error=velocity_error,allocation_gradient_error=grad_error)
(ROOT/'results_oscillation/gimbal_prediction_checks.json').write_text(json.dumps(result,indent=2));print(result)
