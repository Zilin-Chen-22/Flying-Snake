"""An actuator-consistency test at the observed oscillation frequency."""
import json
from pathlib import Path
import numpy as np
from compact_simulation import CompactSnake
ROOT=Path(__file__).parent
s=CompactSnake();dt=s.dt;J=s.spin_config['spin_inertia_kg_m2'];tau=s.spin_config['speed_time_constant_s']
g=1-np.exp(-dt/.02);speed=filtered=2000.;rows=[]
for i in range(5000):
 t=i*dt;command=2000+100*np.sin(2*np.pi*.37*t)
 filtered+=g*(speed-filtered)
 actual=J*(command-speed)/tau
 old_prediction=J*(command-filtered)/tau
 raw_prediction=J*(command-speed)/tau
 rows.append([t,actual,old_prediction,raw_prediction])
 speed=command+(speed-command)*np.exp(-dt/tau)
a=np.array(rows)[1000:];old_gain=float(np.linalg.lstsq(a[:,1,None],a[:,2],rcond=None)[0][0])
old_error=float(np.sqrt(np.mean((a[:,2]-a[:,1])**2)/np.mean(a[:,1]**2)))
new_error=float(np.max(abs(a[:,3]-a[:,1])))
assert old_error>.3 and new_error<1e-12
# Verify the production allocator's analytic gradient with the split speed inputs.
s.raw_speed_feedback+=np.array([20.,-30.]);f=np.array([.2,-.1,6.,.1,.2,5.]);s.allocate()
_,jac=s.allocation_objective(f);eps=1e-5
numeric=np.array([(s.allocation_objective(f+np.eye(6)[j]*eps)[0]-s.allocation_objective(f-np.eye(6)[j]*eps)[0])/(2*eps) for j in range(6)])
err=float(np.max(abs(numeric-jac)));assert err<1e-5
r=dict(passed=True,frequency_Hz=.37,filtered_prediction_gain=old_gain,filtered_relative_rms_error=old_error,raw_prediction_error_Nm=new_error,allocation_gradient_error=err)
(ROOT/'results_oscillation/motor_prediction_checks.json').write_text(json.dumps(r,indent=2));np.savetxt(ROOT/'results_oscillation/motor_prediction.csv',a,delimiter=',');print(r)
