"""Actual ring trajectory snapshots and plots, rendered offscreen."""
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results_ring'
m=mujoco.MjModel.from_xml_path(str(ROOT/'ring.xml'));d=mujoco.MjData(m)
renderer=mujoco.Renderer(m,height=800,width=1200)
cam=mujoco.MjvCamera();cam.azimuth=90;cam.elevation=-55
snapshots=np.load(OUT/'snapshots_fused_0.npz')
for name in snapshots.files:
    d.qpos[:]=snapshots[name];mujoco.mj_forward(m,d)
    closed=('40s' in name or '119s' in name)
    cam.lookat[:]=d.qpos[:3]+[0,.20 if closed else .08,0]
    cam.distance=1.6 if closed else 2.6
    renderer.update_scene(d,camera=cam);plt.imsave(OUT/(name+'.png'),renderer.render())
renderer.close()
fig,axs=plt.subplots(5,1,figsize=(11,11),sharex=True,layout='constrained')
for mode,seed,color in [('fused',0,'#246eaa'),('fused',1,'#d67a2b'),('truth',0,'#777777')]:
    a=np.loadtxt(OUT/f'{mode}_{seed}.csv',delimiter=',');t=a[:,0]
    axs[0].plot(t,np.linalg.norm(a[:,1:4]-[0,0,1],axis=1),color=color,label=f'{mode}, seed {seed}')
    axs[1].plot(t,a[:,3]-1,color=color)
    if mode=='fused' and seed==0:
        axs[2].plot(t,a[:,7],label='Distal gap')
        for j,label in enumerate(['Joint station','Body station 1','Body station 2']):
            mask=a[:,8]>0
            axs[3].plot(t,np.where(mask,a[:,9+j],np.nan),label=label)
        axs[4].fill_between(t,a[:,24:48].min(1),a[:,24:48].max(1),alpha=.35,label='24-tendon tension range')
for ax,y in zip(axs,['Position error [m]','Height error [m]','Distal gap [m]','Station angle error [deg]','Tendon tension [N]']):
    ax.set_ylabel(y);ax.grid(alpha=.2)
    for begin,end in [(27.22,50),(102.21,125)]:ax.axvspan(begin,end,color='#777',alpha=.08)
    for t in [35,65,112]:ax.axvline(t,color='#c55',ls='--',alpha=.3)
for i in [0,2,3,4]:axs[i].legend(ncol=3)
axs[4].set_xlabel('Time [s] (shaded: latched; red dashed: pushes)')
fig.suptitle('Body-mounted transverse rotor stations: close, release, and reclose while hovering')
fig.savefig(OUT/'ring_validation.png',dpi=160)
