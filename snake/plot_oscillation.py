from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;OUT=ROOT/'results_oscillation'
fig,axes=plt.subplots(2,2,figsize=(12,6),layout='constrained')
for seed in [0,1]:
 for path,label,color in [(ROOT/'results_centroidal'/f'current_{seed}'/'trace.csv','Before: acceleration feedback','#8d97a5'),(OUT/f'implicit_{seed}'/'trace.csv','After: COM + coupled gyro prediction','#006f83')]:
  a=np.loadtxt(path,delimiter=',');e=100*np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
  for col,(lo,hi) in enumerate([(55,85),(165,175)]):
   mask=(a[:,0]>=lo)&(a[:,0]<=hi);axes[seed,col].plot(a[mask,0],e[mask],color=color,label=label,lw=1.5)
   axes[seed,col].grid(alpha=.2);axes[seed,col].set(xlabel='Simulation time (s)',ylabel='A-station position error (cm)',title=f'Seed {seed}: '+('first push / unlock' if col==0 else 'last push / closed ring'))
axes[0,0].legend(frameon=False,fontsize=8);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
