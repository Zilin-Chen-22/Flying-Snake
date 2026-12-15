"""Isolate residual compensation coupling from an identical noisy checkpoint."""
import copy,json,types,importlib.util
from pathlib import Path
import numpy as np
import mujoco
from compact_simulation import CompactSnake
from centroidal import composite_inertia
ROOT=Path(__file__).parent;OUT=ROOT/'results_oscillation/residual';OUT.mkdir(parents=True,exist_ok=True)
# A diagnostic-only copy permits omission of just the axial prediction, while
# retaining every other dynamic term. Default production source is untouched.
source=(ROOT/'history/before_oscillation_fix/com_coordinate_revision.py').read_text()
source=source.replace('        def residual_jac(f):','        def residual_jac(f):').replace('            if self.dynamic_compensation:\n                for i in range(2):','            if self.dynamic_compensation and not getattr(self,"omit_spin_prediction",False):\n                for i in range(2):')
module=types.ModuleType('residual_probe');module.__file__=str(ROOT/'compact_simulation.py');exec(compile(source,module.__file__,'exec'),module.__dict__)
observer_spec=importlib.util.spec_from_file_location('before_observer',ROOT/'history/before_oscillation_fix/centroidal.py')
observer=importlib.util.module_from_spec(observer_spec);observer_spec.loader.exec_module(observer)
module.CentroidalObserver=observer.CentroidalObserver
s=module.CompactSnake(seed=0)
for i in range(5500):
 if i==500:s.shape('ring_close')
 s.step()
 if i%1000==0:print('warmup',s.d.time,flush=True)
del s.allocation_objective
for variant in ['unchanged','no_hshape_dot','no_rotor_gyro','no_Idot','no_spin_prediction','raw_speed_feedback']:
 t=copy.deepcopy(s)
 if variant in ['no_hshape_dot','no_rotor_gyro','no_Idot']:
  original=t.centroidal.torque_bias
  def torque_bias(w):
   remove={'no_hshape_dot':t.centroidal.hshape_dot,'no_rotor_gyro':t.centroidal.rotor_gyro,'no_Idot':t.centroidal.Idot@w}[variant]
   return original(w)-remove
  t.centroidal.torque_bias=torque_bias
 if variant=='no_spin_prediction':t.omit_spin_prediction=True
 if variant=='raw_speed_feedback':
  sample=t.sample_actuator_feedback
  def feedback():
   # Recover the same synthetic encoder sample by exactly undoing the IIR.
   previous=t.speed_feedback.copy();sample();g=1-np.exp(-t.dt/.02)
   t.speed_feedback=previous+(t.speed_feedback-previous)/g
  t.sample_actuator_feedback=feedback
 t.push();rows=[]
 for i in range(3000):
  if i==1000:t.shape('ring_open')
  t.step()
  rows.append(np.r_[t.d.time,t.d.qpos[:3],t.nav.p,t.nav.omega,t.centroidal.hshape_dot,t.centroidal.rotor_gyro,t.predicted_spin_accel_torque,t.speed_feedback,t.d.qvel[t.spin_v]])
 a=np.array(rows);e=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
 r=dict(variant=variant,peak=float(e.max()),tail_rms=float(np.sqrt(np.mean(e[-1000:]**2))),contacts=t.d.ncon,failures=t.allocation_failures)
 np.savetxt(OUT/(variant+'.csv'),a,delimiter=',');(OUT/(variant+'.json')).write_text(json.dumps(r,indent=2));print(r,flush=True)
