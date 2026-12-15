import copy,json,types
from pathlib import Path
import numpy as np
source=(Path(__file__).parent/"history/before_closed_drift/compact_simulation.py").read_text()
module=types.ModuleType("closed_before");module.__file__=str(Path(__file__).with_name("compact_simulation.py"));exec(compile(source,module.__file__,"exec"),module.__dict__)
CompactSnake=module.CompactSnake
ROOT=Path(__file__).parent;OUT=ROOT/'results_closed_drift';OUT.mkdir(exist_ok=True)
s=CompactSnake(seed=0)
for i in range(16500):
 if i in [500,11500]:s.shape('ring_close')
 if i==6500:s.shape('ring_open')
 if i in [5500,9000]:s.push()
 s.step()
 if i%2000==0:print('warmup',s.d.time,flush=True)
del s.allocation_objective
for variant in ['unchanged','truth_nav','truth_shape','fixed_shape_reference','direct_force']:
 t=copy.deepcopy(s)
 if variant=='truth_nav':t.estimated_state=t.truth_state
 if variant=='truth_shape':
  class TruthShape(type(t.shape_filter)):
   @property
   def joints(self):return t.d.qpos[t.shape_q].copy()
  t.shape_filter.__class__=TruthShape
 if variant in ['fixed_shape_reference','direct_force']:
  source=(ROOT/'history/before_closed_drift/compact_simulation.py').read_text()
  if variant=='fixed_shape_reference':
   source=source.replace('reference_offset=support.T@com','reference_offset=self.frozen_offset')
   t.frozen_offset=t.previous_com_reference.copy()
  else:source=source.replace('Fb=normal*max(1.,Fworld@(R@normal))','Fb=R.T@Fworld')
  mod=types.ModuleType('probe');mod.__file__=str(ROOT/'compact_simulation.py');exec(compile(source,mod.__file__,'exec'),mod.__dict__)
  t.allocate=types.MethodType(mod.CompactSnake.allocate,t)
 t.push();rows=[]
 for i in range(1000):
  t.step();rows.append(np.r_[t.d.time,t.d.qpos[:3],t.nav.p,t.d.qvel[:3],t.nav.v,t.allocation_residual])
 a=np.array(rows);e=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
 r=dict(variant=variant,peak=float(e.max()),last5_rms=float(np.sqrt(np.mean(e[-500:]**2))),nav_rms=float(np.sqrt(np.mean(np.sum((a[:,1:4]-a[:,4:7])**2,axis=1)))),contacts=t.d.ncon,failures=t.allocation_failures)
 np.savetxt(OUT/(variant+'.csv'),a,delimiter=',');(OUT/(variant+'.json')).write_text(json.dumps(r,indent=2));print(r,flush=True)
