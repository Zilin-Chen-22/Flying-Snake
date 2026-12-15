"""Matched-state causal probes; omitted terms are diagnostic only."""
import copy,json,time,importlib.util
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location('before_oscillation',Path(__file__).parent/'history/before_oscillation_fix/compact_simulation.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
observer_spec=importlib.util.spec_from_file_location('before_observer',Path(__file__).parent/'history/before_oscillation_fix/centroidal.py')
observer=importlib.util.module_from_spec(observer_spec);observer_spec.loader.exec_module(observer)
module.CentroidalObserver=observer.CentroidalObserver
CompactSnake=module.CompactSnake
ROOT=Path(__file__).parent/'results_oscillation';ROOT.mkdir(exist_ok=True)
s=CompactSnake(seed=0)
for i in range(5500):
 if i==500:s.shape('ring_close')
 s.step()
 if i%1000==0:print('warmup',s.d.time,flush=True)
# A callable objective captures its owner and is rebuilt by allocate each tick.
del s.allocation_objective
for variant in ['unchanged','no_alpha_lever','no_com_accel','no_momentum_bias','no_shape_rate']:
 t=copy.deepcopy(s)
 if variant=='no_alpha_lever':
  original=t.centroidal.com_acceleration
  t.centroidal.com_acceleration=lambda w,a:original(w,np.zeros(3))
 if variant=='no_com_accel':t.centroidal.com_acceleration=lambda w,a:np.zeros(3)
 if variant=='no_momentum_bias':t.centroidal.torque_bias=lambda w:np.cross(w,t.centroidal.I@w)
 if variant=='no_shape_rate':
  original_allocate=t.allocate
  def allocate():
   t.previous_support=None;t.desired_rate[:]=0;original_allocate()
  t.allocate=allocate
 t.push();rows=[]
 for i in range(3000):
  if i==1000:t.shape('ring_open')
  t.step()
  rows.append(np.r_[t.d.time,t.d.qpos[:3],t.nav.p,t.nav.omega,t.angular_accel,t.centroidal.cacc,t.centroidal.hshape_dot,t.predicted_spin_accel_torque,t.rpm,t.tilt_command])
 a=np.array(rows);error=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
 r=dict(variant=variant,peak=float(error.max()),tail_rms=float(np.sqrt(np.mean(error[-1000:]**2))),contacts=t.d.ncon,failures=t.allocation_failures)
 np.savetxt(ROOT/(variant+'.csv'),a,delimiter=',');(ROOT/(variant+'.json')).write_text(json.dumps(r,indent=2));print(r,flush=True)
