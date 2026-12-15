"""Compare equal-length three-trunk configurations without overwriting the default MJCF."""
from pathlib import Path
import tempfile
import numpy as np
from compact_simulation import CompactSnake
from build_compact import build

LENGTHS=(60,66,72,75,78,80,84,90,96)

def trial(cm,seed=0,mode='straight'):
    with tempfile.TemporaryDirectory() as directory:
        def variant():
            info=build(cm/300,Path(directory))
            # Reproduce the common 60 cm controller used in the initial sweep.
            if mode in ('straight','bend'):info['joint_stiffness']=.8
            return info
        s=CompactSnake(seed=seed,model_builder=variant)
        assert np.isclose(np.linalg.norm(np.diff(s.d.site_xpos[s.dock_sites],axis=0)),cm/100+.336)
        if mode=='geometry':return geometry(s,cm)
        if mode=='close':
            target=geometry(s,cm)
            s.info['ring_sections_rad']=target['sections_rad']
            s.reset(seed)
            return closure(s,cm)
        rows=[]
        for i in range(1500):
            if mode in ('bend','calibrated') and i==300:s.shape('left')
            if i==800:s.push()
            s.step()
            p=s.d.qpos[:3]-[0,0,1]
            rows.append([np.linalg.norm(p),abs(p[2]),max(abs(s.tilt_command)),max(s.rpm)])
            if s.d.ncon or not np.isfinite(p).all():break
        a=np.array(rows)
        print(cm,seed,s.mass,len(a),s.allocation_failures,s.d.ncon,'peak before',a[:800].max(0),'at push',a[min(799,len(a)-1)],'peak after',a[800:].max(0) if len(a)>800 else None,'end',a[-1],flush=True)

def closure(s,cm):
    peak=0
    for i in range(7200):
        if i==500:s.shape('ring_close')
        if i==6500:s.shape('ring_open')
        s.step()
        peak=max(peak,np.linalg.norm(s.d.qpos[:3]-[0,0,1]))
        if i%1000==999 or i in (6499,7199) or s.d.ncon:
            print(cm,i+1,round(np.linalg.norm(np.diff(s.d.site_xpos[s.dock_sites],axis=0)),5),s.d.eq_active[0],peak,s.allocation_failures,s.d.ncon,flush=True)
        if s.d.ncon:break

def geometry(s,cm):
    from scipy.optimize import root
    from check_inline import clearances
    import mujoco
    def errors(x):
        s.d.qpos[s.shape_q[::2]]=np.repeat(x/2,2)
        mujoco.mj_forward(s.m,s.d)
        return np.r_[np.diff(s.d.site_xpos[s.dock_sites],axis=0)[0,:2],x.sum()-2*np.pi]
    fit=root(lambda x:errors(np.repeat(x/2,2)),[1.8,2.3,2.18])
    fit.x=np.repeat(fit.x/2,2)
    assert fit.success and max(abs(errors(fit.x)))<1e-7
    gap=errors(fit.x)
    result=dict(sections_rad=fit.x.reshape(3,2).tolist(),tip_gap_m=float(np.linalg.norm(gap[:2])),
                rotor_center_distance_m=float(np.linalg.norm(np.diff(s.prop_centers(),axis=0))),
                docking_orientation_error_rad=float(abs(gap[2])))
    def margin(f):
        errors(fit.x*f)
        return clearances(s,s.d)[0]
    print(cm,'min clearance mm',min(map(margin,np.linspace(0,1,51)))*1000,'peak angle',max(fit.x)/2)
    return result

if __name__=='__main__':
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['straight','bend','geometry','close','calibrated'])
    parser.add_argument('lengths',nargs='*',type=int,default=LENGTHS)
    args=parser.parse_args()
    n=len(args.lengths)
    seed=int(args.mode in ('bend','calibrated'))
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(trial,args.lengths,[seed]*n,[args.mode]*n))
