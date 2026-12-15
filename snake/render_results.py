"""Offscreen spatial-model snapshots and scientific validation plots."""
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results_spatial'
m=mujoco.MjModel.from_xml_path(str(ROOT/'snake.xml'));d=mujoco.MjData(m)
renderer=mujoco.Renderer(m,height=720,width=1280)
cam=mujoco.MjvCamera();cam.lookat[:]=[0,0,1];cam.distance=2.45;cam.azimuth=115;cam.elevation=-25
snapshots=np.load(OUT/'snapshots_fused_0.npz')
for key in snapshots.files:
    d.qpos[:]=snapshots[key];mujoco.mj_forward(m,d)
    renderer.update_scene(d,camera=cam)
    plt.imsave(OUT/(key+'.png'),renderer.render())
renderer.close()
fig,axs=plt.subplots(6,1,figsize=(11,14),layout='constrained',sharex=True)
for seed in range(3):
    a=np.loadtxt(OUT/f'fused_{seed}.csv',delimiter=',')
    axs[0].plot(a[:,0],np.linalg.norm(a[:,1:4]-[0,0,1],axis=1),label=f'Seed {seed}')
    axs[1].plot(a[:,0],a[:,3]-1)
    if seed==0:
        for arm in range(2):
            for axis,color in enumerate(['#2166ac','#d6604d']):
                c=10+arm*2+axis;name=['x','y'][axis]
                axs[2+arm].plot(a[:,0],np.rad2deg(a[:,c]),color=color,label=name+' true')
                axs[2+arm].plot(a[:,0],np.rad2deg(a[:,c+8]),'--',color=color,alpha=.7,label=name+' estimated')
                axs[2+arm].plot(a[:,0],np.rad2deg(a[:,c+4]),':',color=color,alpha=.5)
        e=np.load(OUT/'errors_fused_0.npz')
        axs[4].plot(a[:,0],e['orientation_error_deg'][:,0],label='Front tip')
        axs[4].plot(a[:,0],e['orientation_error_deg'][:,1],label='Rear tip')
        axs[5].fill_between(a[:,0],a[:,34:58].min(axis=1),a[:,34:58].max(axis=1),alpha=.35,label='24-cable tension range')
for ax,label in zip(axs,['Position error [m]','Height error [m]','Front bend [deg]','Rear bend [deg]','Tip attitude error [deg]','Cable tension [N]']):
    ax.set_ylabel(label);ax.grid(alpha=.2)
    for t in [8,22,36,50,64,78,92,106]:ax.axvline(t,color='gray',alpha=.2)
    for t in [18,46,74,102]:ax.axvline(t,color='red',alpha=.15,linestyle='--')
for i in [0,2,3,4,5]:axs[i].legend(ncol=4)
axs[5].set_xlabel('Time [s] (red dashed: external pushes; dotted: shape targets)')
fig.suptitle('Spatial flying snake: 12 spool motors, 24 tendons, encoder + three-IMU shape observer')
fig.savefig(OUT/'spatial_validation.png',dpi=150)
