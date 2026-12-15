"""Force both optimization stages to fail around mouse release."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
import compact_simulation as module
from priority_allocation import allocate_priority
s=module.CompactSnake()
for _ in range(500):s.step()
scene=mujoco.MjvScene(s.m,maxgeom=1000);mujoco.mjv_updateScene(s.m,s.d,mujoco.MjvOption(),None,mujoco.MjvCamera(),mujoco.mjtCatBit.mjCAT_ALL,scene)
p=mujoco.MjvPerturb();p.select=s.m.body('right_tip').id;mujoco.mjv_initPerturb(s.m,s.d,scene,p);p.active=mujoco.mjtPertBit.mjPERT_TRANSLATE;p.refselpos[1]+=.5
bad=lambda *a,**kw:SimpleNamespace(success=False,x=np.full(6,np.nan))
rows=[]
for i in range(1000):
 if i==190:module.allocate_priority=lambda *a,**kw:allocate_priority(*a,**kw,solver=bad)
 if i==200:p.active=0;p.active2=0
 if i==210:module.allocate_priority=allocate_priority
 s.step(perturb=p);rows.append(np.r_[s.d.time,s.d.qpos[:3],s.allocation_diagnostic['feasible']])
 if s.d.ncon:break
module.allocate_priority=allocate_priority
a=np.array(rows);r=dict(forced_failure_cycles=20,contact=bool(s.d.ncon),all_commands_feasible=bool(np.all(a[:,-1])),fallbacks=s.allocation_fallbacks,final_error=float(np.linalg.norm(s.d.qpos[:3]-[0,0,1])),end=float(s.d.time))
OUT=Path(__file__).parent/'results_priority';np.savetxt(OUT/'fault.csv',a,delimiter=',');(OUT/'fault.json').write_text(json.dumps(r,indent=2));print(r);assert not r['contact'] and r['all_commands_feasible'] and r['end']>14.99
