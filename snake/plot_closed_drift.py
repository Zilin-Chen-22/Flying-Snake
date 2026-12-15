from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;OUT=ROOT/'results_closed_drift'
fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
for seed in [0,1]:
 for path,label,color in [(ROOT/'results_oscillation'/f'implicit_{seed}','Before','#8d97a5'),(OUT/f'landmark_{seed}','Landmark aiding only','#c18d32'),(OUT/f'vector_{seed}','Landmarks + full force allocation','#006f83')]:
  a=np.loadtxt(path/'trace.csv',delimiter=',');mask=a[:,0]>=165;a=a[mask]
  for j in range(3):
   values=(a[:,1:4]-[0,0,1])[:,j]*100
   axes[seed,j].plot(a[:,0],values,label=label,color=color,lw=1.4)
   axes[seed,j].set(title=f'Seed {seed}: {"xyz"[j]} error',xlabel='Time (s)',ylabel='Position error (cm)');axes[seed,j].grid(alpha=.2)
axes[0,0].legend(fontsize=8);fig.savefig(OUT/'comparison.png',dpi=160)
