from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
data=json.loads((P/'results.json').read_text());rows=data['runs']
names=['straight','bend_x','spatial','bend_large','spatial_large']
labels=['Straight','Bend (30, 0) deg','Spatial (30, 20) deg','Bend (90, 0) deg','Spatial (60, 60) deg']
fig,axs=plt.subplots(2,5,figsize=(17,7),layout='constrained')
for j,(name,label) in enumerate(zip(names,labels)):
    rr=[r for r in rows if r['shape']==name and r['mode']=='position_hold' and r['feasible']]
    base=next(r for r in rr if r['drive']=='2v4')
    selected=sorted([r for r in rr if r['drive']=='4v4' and r['cy']==32],key=lambda r:r['cx'])
    for k,col in [('Kxx','#2077ad'),('Kyy','#e08c24')]:
        axs[0,j].plot([r['cx'] for r in selected],[r[k] for r in selected],'o-',label=k,color=col)
        axs[0,j].axhline(base[k],ls='--',lw=1,color=col)
    axs[0,j].set(title=label,xlabel='Pair-X common tension [N]',ylabel='Stiffness [N/m]')
    axs[0,j].set_ylim(0,max(r[k] for r in rr for k in ['Kxx','Kyy'])*1.15)
    axs[0,j].grid(alpha=.2);axs[0,j].legend(fontsize=8)
    vals=np.full((4,4),np.nan)
    for r in rr:
        if r['drive']=='4v4':vals[[8,16,32,48].index(r['cy']),[8,16,32,48].index(r['cx'])]=100*(r['ratio']/base['ratio']-1)
    axs[1,j].imshow(vals,origin='lower',vmin=-3,vmax=3,cmap='RdBu_r')
    axs[1,j].set(xticks=range(4),xticklabels=[8,16,32,48],yticks=range(4),yticklabels=[8,16,32,48],xlabel='Pair-X common tension [N]',ylabel='Pair-Y common tension [N]')
    for y in range(4):
        for x in range(4):axs[1,j].text(x,y,'invalid' if np.isnan(vals[y,x]) else f'{vals[y,x]:+.2f}%',ha='center',va='center',fontsize=8)
fig.suptitle('Locked motor positions: 2-motor baseline vs independent 4-motor preload\nTop: common Y = 32 N; dashed = 2-motor baseline. Bottom: anisotropy-ratio change vs baseline.',fontsize=13)
fig.savefig(P/'comparison.png',dpi=170)
print('saved',P/'comparison.png')
for name in names:
 for mode in ['position_hold','force_hold']:
  rr=[r for r in rows if r['shape']==name and r['mode']==mode and r['feasible'] and r['stable']]
  base=next(r for r in rr if r['drive']=='2v4')
  print(name,mode,'baseline',*[round(base[k],5) for k in ['Kxx','Kyy','ratio']], 'ratio-range',min(r['ratio'] for r in rr),max(r['ratio'] for r in rr),'max_delta_pct',max(abs(r['ratio']/base['ratio']-1)*100 for r in rr))
print('verification',max(r['hessian_step_relative'] for r in rows),max(r['hessian_asym_relative'] for r in rows),max(r['Tmax'] for r in rows))
