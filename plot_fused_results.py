from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/v3'
fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for seed in range(4):
 label=f'fused_seed{seed}'+('_outage' if seed==3 else '')
 a=np.loadtxt(OUT/(label+'.csv'),delimiter=',');t=a[:,0]
 axs[0,0].plot(t,np.linalg.norm(a[:,1:4]-[0,0,1],axis=1),label=f'Seed {seed}'+(' + outage' if seed==3 else ''))
 axs[0,1].plot(t,a[:,3]-1)
 axs[1,0].plot(t,np.linalg.norm(a[:,7:10],axis=1)*180/np.pi)
 axs[1,1].plot(t,np.linalg.norm(a[:,1:4]-a[:,4:7],axis=1))
for ax,title,y in zip(axs.ravel(),['True position error','True height error','True attitude error','Position estimation error'],['Distance [m]','Height error [m]','Rotation norm [deg]','Distance [m]']):
 ax.set(title=title,xlabel='Time [s]',ylabel=y);ax.grid(alpha=.2)
 for t in [5,15,30,45]:ax.axvspan(t,t+.3,color='gray',alpha=.2)
 ax.axvspan(25,25.5,color='orange',alpha=.15)
axs[0,0].legend(fontsize=8)
fig.suptitle('Noisy IMU + optical flow + range: 4 x 60 s\nGray: external disturbances. Orange: 0.5 s aiding outage (seed 3 only).',fontsize=11)
fig.savefig(OUT/'fused_hover.png',dpi=180)
