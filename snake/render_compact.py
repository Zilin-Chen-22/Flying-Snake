from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
ROOT=Path(__file__).parent;OUT=ROOT/'results_compact'
m=mujoco.MjModel.from_xml_path(str(ROOT/'compact.xml'));d=mujoco.MjData(m)
states=np.load(OUT/'fused_0_snapshots.npz');renderer=mujoco.Renderer(m,height=800,width=1200)
try:
 for key,name in [('0','straight'),('10','spatial')]:
  d.qpos[:]=states[key];mujoco.mj_forward(m,d)
  cam=mujoco.MjvCamera();cam.lookat[:]=d.qpos[:3]+[.10,0,0];cam.distance=1.25;cam.azimuth=105;cam.elevation=-30
  renderer.update_scene(d,camera=cam);Image.fromarray(renderer.render()).save(OUT/(name+'.png'))
finally:renderer.close()
