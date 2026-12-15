from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;OUT=ROOT/'results_priority'
fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for seed in [0,1]:
 for path,label,color in [(ROOT/'results_closed_drift'/f'landmark_{seed}','Restored allocation','#9299a3'),(ROOT/'results_closed_drift'/f'vector_{seed}','Unrestricted vector','#c18d32'),(OUT/f'priority_{seed}','Priority vector','#006f83')]:
  a=np.loadtxt(path/'trace.csv',delimiter=',');e=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)*100;m=a[:,0]>165
  axes[0,seed].plot(a[m,0],e[m],label=label,color=color);axes[0,seed].set(title=f'Closed ring, seed {seed}',xlabel='Time (s)',ylabel='Position error (cm)');axes[0,seed].grid(alpha=.2)
for col,(body,offset) in enumerate([('frame',.2),('right_tip',.5)]):
 for path,label,color in [(ROOT/'results_interaction/isolate'/f'landmark_only_{body}_1_{offset}.csv','Restored allocation','#9299a3'),(ROOT/'results_interaction/pull'/f'current_{body}_1_{offset}.csv','Unrestricted (contact)','#c18d32'),(OUT/'pull'/f'priority_{body}_1_{offset}.csv','Priority vector','#006f83')]:
  a=np.loadtxt(path,delimiter=',');axes[1,col].plot(a[:,0],100*np.linalg.norm(a[:,1:4]-[0,0,1],axis=1),label=label,color=color)
 axes[1,col].axvspan(5,7,color='#ddd',alpha=.4);axes[1,col].set(title=f'Sustained pull: {body}',xlabel='Time (s)',ylabel='Position error (cm)');axes[1,col].grid(alpha=.2)
axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=8);fig.savefig(OUT/'comparison.png',dpi=160)
