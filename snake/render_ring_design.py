"""Deterministic engineering layout from the model, not an AI-generated image."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from ring_simulation import RingSnake
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results_ring';OUT.mkdir(exist_ok=True)
s=RingSnake();fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
for closed,ax in zip([False,True],axes):
    s.shape_filter.sections[:]=0
    if closed:s.shape_filter.sections[:,:,0]=s.info['ring']['section_angles_rad']
    s.geometry();d=s.kin
    for arm,color in [('front','#2878ad'),('rear','#d67a2b')]:
        points=np.array([d.xpos[s.m.body(f'{arm}_diskbody_{i}').id] for i in range(1,17)]+[d.site_xpos[s.m.site(arm+'_dock').id]])
        ax.plot(points[:,0],points[:,1],'-o',ms=3,lw=3,color=color)
    ax.plot([-.07,.07],[0,0],lw=5,color='#485567')
    for k,station in enumerate(['center','front_tip','rear_tip']):
        ids=[s.m.site(station+'_'+str(i)+'_thrust').id for i in range(2)]
        points=d.site_xpos[ids];mid=points.mean(0)
        ax.plot(points[:,0],points[:,1],lw=5,color='#45566a')
        for j,p in enumerate(points):ax.add_patch(Circle(p[:2],.06223,fc=['#47a9c8','#e9a05a'][j],ec='#33465b',alpha=.55))
        ax.text(mid[0],mid[1]+.028,['Joint station','Body station 1','Body station 2'][k],ha='center',fontsize=9)
    tips=d.site_xpos[s.dock_sites]
    ax.scatter(tips[:,0],tips[:,1],marker='s',s=45,color='#c74545',zorder=5)
    if closed:
        center=np.array([0,s.info['ring']['center_y_m']])
        ax.add_patch(Circle(center,s.info['ring']['radius_m'],fill=False,ls='--',ec='#aaa'))
        for station in ['center','front_tip','rear_tip']:
            pp=d.site_xpos[s.m.site(station+'_imu').id,:2]
            ax.plot([center[0],pp[0]],[center[1],pp[1]],':',color='#999')
        ax.text(0,.52,'Distal latch',ha='center',color='#b33b3b')
        ax.set_title('Closed ring: stations at approximately 120 deg')
    else:
        ax.set_title('Open: side stations on the bodies, free tips beyond')
    ax.set_aspect('equal');ax.grid(alpha=.15);ax.set_xlabel('x [m]');ax.set_ylabel('y [m]');ax.margins(.15)
fig.suptitle('Preserved transverse twin-rotor modules | 200 mm rotor spacing | 453 mm ring diameter')
fig.savefig(OUT/'layout.png',dpi=170)
