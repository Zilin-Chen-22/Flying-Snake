"""Static comparison figure from matched trials; no GUI."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent/'results_centroidal'
fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
for seed,ax in enumerate(axes):
    for name,label,color in [('baseline','Previous controller','#8b96a7'),('current','Momentum compensation + retuned position loop','#006d85')]:
        a=np.loadtxt(ROOT/f'{name}_{seed}'/'trace.csv',delimiter=',')
        error=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)*100
        ax.plot(a[:,0],error,label=label,color=color,lw=1.5)
    for start,end in [(5,65),(115,175)]:ax.axvspan(start,end,color='#4daab3',alpha=.07)
    for t in [55,90,165]:ax.axvline(t,color='#be7840',ls=':',lw=1)
    ax.set_ylabel('Position error (cm)');ax.set_title(f'Noise seed {seed}',loc='left');ax.grid(alpha=.18)
axes[0].legend(frameon=False,fontsize=9);axes[-1].set_xlabel('Simulation time (s); shaded: closing/closed; dotted: external push')
fig.savefig(ROOT/'comparison.png',dpi=160)
plt.close(fig)
