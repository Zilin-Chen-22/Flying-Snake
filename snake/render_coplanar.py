from pathlib import Path
import numpy as np,mujoco
from PIL import Image
ROOT=Path(__file__).parent;OUT=ROOT/'results_coplanar'
m=mujoco.MjModel.from_xml_path(str(ROOT/'compact.xml'));d=mujoco.MjData(m)
with mujoco.Renderer(m,height=800,width=1200) as r:
 for source,key,name,elevation,distance in [('open/fused_0_snapshots.npz','0','open_side',-12,1.55),('ring/snapshots.npz','17000','closed',-65,1.05)]:
  d.qpos[:]=np.load(OUT/source)[key];mujoco.mj_forward(m,d)
  cam=mujoco.MjvCamera();cam.lookat[:]=d.subtree_com[1]+[0,0,.04];cam.azimuth=100;cam.elevation=elevation;cam.distance=distance
  r.update_scene(d,camera=cam);Image.fromarray(r.render()).save(OUT/(name+'.png'))
