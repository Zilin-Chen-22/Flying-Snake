from pathlib import Path
import numpy as np,mujoco
from PIL import Image
ROOT=Path(__file__).parent;OUT=ROOT/'results_spin'
m=mujoco.MjModel.from_xml_path(str(ROOT/'compact.xml'));d=mujoco.MjData(m)
c=mujoco.MjvCamera();c.distance=1.65;c.azimuth=110;c.elevation=-35
with mujoco.Renderer(m,height=800,width=1200) as r:
 for source,key,name in [('open/fused_0_snapshots.npz','0','open_grid'),('ring_0/snapshots.npz','17000','ring_grid')]:
  d.qpos[:]=np.load(OUT/source)[key];mujoco.mj_forward(m,d);c.lookat[:]=d.subtree_com[1]
  r.update_scene(d,camera=c);Image.fromarray(r.render()).save(OUT/(name+'.png'))
