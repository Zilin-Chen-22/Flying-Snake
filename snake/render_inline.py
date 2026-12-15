"""Render saved physical states, without opening the desktop viewer."""
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
ROOT=Path(__file__).parent
OUT=ROOT/'results_inline'
m=mujoco.MjModel.from_xml_path(str(ROOT/'compact.xml'));d=mujoco.MjData(m)
r=mujoco.Renderer(m,height=800,width=1200)
try:
    for filename,key,name,distance,elevation in [
        ('open/fused_0_snapshots.npz','0','open',1.7,-40),
        ('ring/snapshots.npz','17000','closed',1.15,-65)]:
        d.qpos[:]=np.load(OUT/filename)[key];mujoco.mj_forward(m,d)
        cam=mujoco.MjvCamera();cam.lookat[:]=d.subtree_com[1]+[0,0,.035]
        cam.distance=distance;cam.azimuth=100;cam.elevation=elevation
        r.update_scene(d,camera=cam)
        Image.fromarray(r.render()).save(OUT/(name+'.png'))
finally:r.close()
