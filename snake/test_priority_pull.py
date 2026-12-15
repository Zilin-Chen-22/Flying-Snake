import types,json,copy
from pathlib import Path
import numpy as np
import mujoco
from compact_simulation import CompactSnake
ROOT=Path(__file__).parent;OUT=ROOT/'results_priority/pull';OUT.mkdir(exist_ok=True)
source=(ROOT/'history/before_closed_drift/compact_simulation.py').read_text();mod=types.ModuleType('old');mod.__file__=str(ROOT/'compact_simulation.py');exec(compile(source,mod.__file__,'exec'),mod.__dict__)
results=[]
for label,cls in [('priority',CompactSnake)]:
 s=cls()
 for _ in range(500):s.step()
 del s.allocation_objective
 for body,axis,offset in [('frame',1,.20),('right_tip',1,.50),('right_tip',2,.50)]:
  t=copy.deepcopy(s);scene=mujoco.MjvScene(t.m,maxgeom=1000);mujoco.mjv_updateScene(t.m,t.d,mujoco.MjvOption(),None,mujoco.MjvCamera(),mujoco.mjtCatBit.mjCAT_ALL,scene)
  p=mujoco.MjvPerturb();p.select=t.m.body(body).id;mujoco.mjv_initPerturb(t.m,t.d,scene,p);p.active=mujoco.mjtPertBit.mjPERT_TRANSLATE;p.refselpos[axis]+=offset
  rows=[];peak_force=0.;contact=False
  for i in range(1000):
   if i==200:p.active=0;p.active2=0
   t.step(perturb=p);peak_force=max(peak_force,float(np.linalg.norm(t.d.xfrc_applied[p.select,:3])))
   rows.append(np.r_[t.d.time,t.d.qpos[:3],t.nav.p,t.d.qpos[3:7],t.allocation_residual]);contact|=bool(t.d.ncon)
   if contact or not np.isfinite(t.d.qpos).all():break
  a=np.array(rows);err=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
  r=dict(version=label,body=body,axis=axis,offset=offset,peak_force=peak_force,peak_error=float(err.max()),final_error=float(err[-1]),contact=contact,failures=t.allocation_failures,fallbacks=t.allocation_fallbacks,end=float(t.d.time));results.append(r)
  np.savetxt(OUT/f'{label}_{body}_{axis}_{offset}.csv',a,delimiter=',');(OUT/'comparison.json').write_text(json.dumps(results,indent=2));print(r,flush=True)
