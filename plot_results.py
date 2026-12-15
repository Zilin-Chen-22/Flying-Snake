"""Optional static research plots; requires matplotlib, not needed to fly."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results/v2'
r=json.loads((OUT/'validation.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
with (ROOT/'reference/thrust_data.csv').open() as f: rows=list(csv.DictReader(f))
for ax,fit in zip(axes,r['fits']):
 data=[x for x in rows if x['model']==fit['model']]
 rpm=np.array([float(x['rpm']) for x in data]); thrust=np.array([float(x['thrust_g'])*.00981 for x in data])
 n=np.linspace(0,fit['rpm_max'],400);s=n/10000
 T=sum(c*s**p for c,p in zip(fit['coefficients'],[2,3,4]))
 ax.scatter(rpm,thrust,c='black',label='Supplied measurements',s=25)
 ax.plot(n,T,label='Monotone least-squares fit')
 ax.set(xlabel='Motor speed [rpm]',ylabel='Thrust [N]',title=fit['model']+'\nRMSE = %.3f N'%fit['rmse_N'])
 ax.grid(alpha=.2);ax.legend()
fig.savefig(OUT/'thrust_fit.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for name,label,color in [('truth_HULK2204.5-1750KV_0','Full state','#2868ac'),('imu_ideal','Ideal six-axis IMU','#6f53a5'),('imu_noisy_0','IMU + residual bias/noise','#cd592a')]:
 a=np.loadtxt(OUT/(name+'.csv'),delimiter=','); t=a[:,0]
 axes[0,0].plot(t,np.linalg.norm(a[:,1:4]-[0,0,1],axis=1),label=label,color=color)
 axes[0,1].plot(t,a[:,3],label=label,color=color)
 axes[1,0].plot(t,np.linalg.norm(a[:,4:7],axis=1)*180/np.pi,label=label,color=color)
 if name!='truth_HULK2204.5-1750KV_0':
  axes[1,1].plot(t,np.linalg.norm(a[:,1:4]-a[:,7:10],axis=1),label=label,color=color)
 if name=='imu_noisy_0': axes[0,1].plot(t,a[:,9],ls='--',color=color,label='Noisy IMU estimated height')
for ax,title,y in zip(axes.ravel(),['True position error','True / estimated height','True attitude error','Navigation estimation error'],['Distance [m]','Height [m]','Rotation-vector norm [deg]','Distance [m]']):
 ax.set(title=title,xlabel='Time [s]',ylabel=y);ax.grid(alpha=.2);ax.axvspan(5,5.3,color='gray',alpha=.15);ax.legend(fontsize=8)
fig.suptitle('Same propulsion and LQR; gray interval = external disturbance\nFull state starts with a pose offset; IMU starts level at rest. Noisy trace ends at first ground contact.',fontsize=10)
fig.savefig(OUT/'hover_comparison.png',dpi=180)
