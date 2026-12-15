"""Check COM coordinate transport used by the position controller."""
import json,hashlib,ast
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from compact_simulation import CompactSnake
ROOT=Path(__file__).parent
s=CompactSnake();rng=np.random.default_rng(29);errors=[]
for _ in range(5):
 s.shape_filter.sections[:]=rng.normal(0,.1,(3,2,2));s.tilt_feedback[:]=rng.normal(0,.1,4)
 s.centroidal.update(s.shape_filter.joints,s.tilt_feedback,np.zeros(12),s.speed_feedback)
 c=s.centroidal.c;cv=s.centroidal.cvel
 R=Rotation.from_rotvec(rng.normal(0,.3,3));p=rng.normal(0,.2,3);v=rng.normal(0,.1,3);w=rng.normal(0,.2,3)
 d=mujoco.MjData(s.m);d.qpos[:]=s.centroidal.d.qpos;d.qvel[:]=s.centroidal.d.qvel
 d.qpos[:3]=p;d.qpos[3:7]=R.as_quat(scalar_first=True);d.qvel[:3]=v;d.qvel[3:6]=w
 mujoco.mj_forward(s.m,d);mujoco.mj_subtreeVel(s.m,d)
 error=max(np.max(abs(d.subtree_com[1]-(p+R.apply(c)))),np.max(abs(d.subtree_linvel[1]-(v+R.apply(np.cross(w,c)+cv)))))
 assert error<1e-10;errors.append(float(error))
class Forbidden:
 def __getattribute__(self,n):raise AssertionError('Plant read '+n)
plant=s.d;s.d=Forbidden()
try:s.allocate()
finally:s.d=plant
def equations(path):
 tree=ast.parse(path.read_text())
 return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in ['composite_inertia','torque_bias','com_acceleration']}
assert equations(ROOT/'centroidal.py')==equations(ROOT/'history/before_oscillation_fix/centroidal.py')
r=dict(passed=True,max_coordinate_transport_error=max(errors),momentum_model_unchanged=True,controller_plant_isolation=True)
(ROOT/'results_oscillation/coordinate_checks.json').write_text(json.dumps(r,indent=2));print(r)
