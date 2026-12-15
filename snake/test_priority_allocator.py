import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from priority_allocation import allocate_priority
A=np.eye(6);A[3]=[1,0,0,1,0,0]
y=np.array([4.,0.,6.,.8,0.,6.])
def residual(f):return A@f-y,A
nominal=np.array([0.,0.,6.,0.,0.,6.])
f,d=allocate_priority(residual,None,nominal,10,np.tan(.65))
assert d['feasible'] and abs(f[0]+f[3]-.8)<1e-5
# Invalid 'success' and explicit failure must not become an actuator command.
checks=[]
for solver in [lambda *a,**k:SimpleNamespace(success=False,x=np.full(6,1e6)),lambda *a,**k:SimpleNamespace(success=True,x=np.full(6,np.nan))]:
 out,info=allocate_priority(residual,np.full(6,np.nan),nominal,10,np.tan(.65),solver=solver)
 assert info['feasible'] and info['fallbacks']==2 and np.all(np.isfinite(out))
 assert np.linalg.norm(residual(out)[0][[2,3,4,5]])<=np.linalg.norm(residual(nominal)[0][[2,3,4,5]])+1e-6
 checks.append(info)
r={'priority_conflict_preserved':True,'invalid_solver_results_rejected':True,'fallbacks':checks}
Path(__file__).with_name('results_priority').joinpath('allocator_checks.json').write_text(json.dumps(r,indent=2));print(r)
