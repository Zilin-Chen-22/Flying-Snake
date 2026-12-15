"""Offscreen snapshots and scientific plots; never manipulates desktop windows."""
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
m=mujoco.MjModel.from_xml_path(str(ROOT/'snake.xml'));d=mujoco.MjData(m)
renderer=mujoco.Renderer(m,height=720,width=1280)
cam=mujoco.MjvCamera();cam.lookat[:]=[0,0,.95];cam.distance=2.45;cam.azimuth=115;cam.elevation=-30
snapshots=np.load(OUT/'snapshots_fused_0.npz')
for key in snapshots.files:
    if not any(key.endswith(x) for x in ['straight','left','s_left']):continue
    d.qpos[:]=snapshots[key];mujoco.mj_forward(m,d)
    renderer.update_scene(d,camera=cam)
    plt.imsave(OUT/(key+'.png'),renderer.render())
renderer.close()
fig,axs=plt.subplots(3,1,figsize=(11,9),layout='constrained',sharex=True)
for seed in range(3):
    a=np.loadtxt(OUT/f'fused_{seed}.csv',delimiter=',')
    axs[0].plot(a[:,0],np.linalg.norm(a[:,1:4]-[0,0,1],axis=1),label=f'Seed {seed}')
    axs[1].plot(a[:,0],a[:,3]-1)
    if seed==0:
        axs[2].plot(a[:,0],np.rad2deg(a[:,10]),label='Front actual')
        axs[2].plot(a[:,0],np.rad2deg(a[:,11]),label='Rear actual')
        axs[2].plot(a[:,0],np.rad2deg(a[:,12]),'--',label='Front target',alpha=.6)
        axs[2].plot(a[:,0],np.rad2deg(a[:,13]),'--',label='Rear target',alpha=.6)
for ax,label in zip(axs,['True position error [m]','True height error [m]','Total bend angle [deg]']):
    ax.set_ylabel(label);ax.grid(alpha=.2)
    for t in [5,17,29,41,53,65,77]:ax.axvline(t,color='gray',alpha=.2)
axs[0].legend();axs[2].legend(ncol=2);axs[2].set_xlabel('Time [s]')
fig.suptitle('Six rotors + two 16-disk trunks: sensor-fused hover during morphing')
fig.savefig(OUT/'morphing_validation.png',dpi=180)
