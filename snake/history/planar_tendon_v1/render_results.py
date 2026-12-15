"""Offscreen tendon-model snapshots and validation plots; no desktop UI."""
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results_tendon'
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
fig,axs=plt.subplots(5,1,figsize=(11,12),layout='constrained',sharex=True)
for seed in range(3):
    a=np.loadtxt(OUT/f'fused_{seed}.csv',delimiter=',')
    axs[0].plot(a[:,0],np.linalg.norm(a[:,1:4]-[0,0,1],axis=1),label=f'Seed {seed}')
    axs[1].plot(a[:,0],a[:,3]-1)
    if seed==0:
        estimate=a[:,26:32].reshape(-1,2,3).sum(axis=2)
        axs[2].plot(a[:,0],np.rad2deg(a[:,10]),label='Front true')
        axs[2].plot(a[:,0],np.rad2deg(estimate[:,0]),'--',label='Front estimated')
        axs[2].plot(a[:,0],np.rad2deg(a[:,12]),':',label='Front target',color='black',alpha=.6)
        axs[3].plot(a[:,0],np.rad2deg(estimate[:,0]-a[:,10]),label='Front')
        axs[3].plot(a[:,0],np.rad2deg(estimate[:,1]-a[:,11]),label='Rear')
        axs[4].fill_between(a[:,0],a[:,32:44].min(axis=1),a[:,32:44].max(axis=1),alpha=.35,label='12-cable tension range')
for ax,label in zip(axs,['Position error [m]','Height error [m]','Total bend [deg]','Bend estimate error [deg]','Cable tension [N]']):
    ax.set_ylabel(label);ax.grid(alpha=.2)
    for t in [5,17,29,41,53,65,77]:ax.axvline(t,color='gray',alpha=.2)
    for t in [13,37,61,83]:ax.axvline(t,color='red',alpha=.16,linestyle='--')
axs[0].legend(ncol=3);axs[2].legend(ncol=3);axs[3].legend(ncol=2);axs[4].legend();axs[4].set_xlabel('Time [s] (red dashed: external pushes)')
fig.suptitle('Tendon-driven snake: spool encoders + station IMUs, no joint-angle feedback')
fig.savefig(OUT/'morphing_validation.png',dpi=160)
