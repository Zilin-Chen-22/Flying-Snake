"""Close, latch, disturb, release, and reclose the body-mounted rotor ring."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ring_simulation import RingSnake
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results_ring'

def trial(mode='fused',seed=0,seconds=125):
    s=RingSnake(mode,seed);rows=[];snapshots={};events=[];contacts=0
    min_prop_gap=100.;min_backbone_gap=100.;max_motor=0.;previous=False;max_joint=0.
    skeleton=[g for g in range(s.m.ngeom) if any(s.m.geom(g).name.startswith(prefix) for prefix in ['front_disk_','rear_disk_','front_rod_','rear_rod_'])]
    for i in range(round(seconds/s.dt)):
        if i==5000:s.shape('ring_open');events.append([s.d.time,'unlock'])
        if i==8000:s.shape('ring_close');events.append([s.d.time,'close_again'])
        if i in [3500,6500,11200]:s.push()
        s.step()
        latched=bool(s.d.eq_active[s.latch_id])
        if latched and not previous:events.append([s.d.time,'latched'])
        previous=latched
        gap=float(np.linalg.norm(np.diff(s.d.site_xpos[s.dock_sites],axis=0)))
        root_R=Rotation.from_quat(s.d.qpos[3:7],scalar_first=True).as_matrix()
        centers=s.d.site_xpos[s.sites]+.025*s.d.site_xmat[s.sites].reshape(6,3,3)[:,:,2]
        distances=np.linalg.norm(centers[:,None]-centers[None,:],axis=2)+np.eye(6)*100
        min_prop_gap=min(min_prop_gap,float(distances.min()-.12446))
        # Conservative spheres enclose the entire rotating propeller and each
        # backbone geom. A positive gap certifies nonintersection for this pair.
        distances=np.linalg.norm(centers[:,None]-s.d.geom_xpos[skeleton][None,:],axis=2)
        clearance=distances-.06224-s.m.geom_rbound[skeleton][None,:]
        min_backbone_gap=min(min_backbone_gap,float(clearance.min()))
        pods=(s.d.site_xpos[s.sites].reshape(3,2,3).mean(1)-s.d.qpos[:3])@root_R
        radial=pods[:,:2]-[0,s.info['ring']['center_y_m']]
        angles=np.mod(np.rad2deg(np.arctan2(radial[:,0],-radial[:,1])),360)
        angles[angles>359.999]=0
        angular_error=(angles-np.array([0,120,240])+180)%360-180
        s.geometry();esterror=np.linalg.norm((s.d.site_xpos[s.sites]-s.d.qpos[:3])@root_R-s.kin.site_xpos[s.sites],axis=1).max()
        max_motor=max(max_motor,float(abs(s.drive.motor_torque).max()));max_joint=max(max_joint,float(abs(s.d.qpos[s.shape_q]).max()))
        rows.append(np.r_[s.d.time,s.d.qpos[:3],s.nav.p,gap,int(latched),angular_error,s.rpm,s.tilt_command,s.drive.tension,esterror])
        if i in [300,4000,7600,11900]:snapshots[f'{mode}_{seed}_{i//100}s']=s.d.qpos.copy()
        if s.d.ncon:contacts+=1;break
    a=np.array(rows);position=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
    settled=((a[:,0]>40)&(a[:,0]<49))|((a[:,0]>115)&(a[:,0]<125))
    report=dict(mode=mode,seed=seed,duration=float(s.d.time),mass_kg=s.mass,max_position_error_m=float(position.max()),final_position_error_m=float(position[-1]),max_height_error_m=float(abs(a[:,3]-1).max()),latch_events=events,final_latched=bool(a[-1,8]),final_dock_gap_m=float(a[-1,7]),max_latched_gap_m=float(a[a[:,8]>0,7].max()) if (a[:,8]>0).any() else None,max_settled_station_angle_error_deg=float(abs(a[settled,9:12]).max()) if settled.any() else None,minimum_propeller_clearance_m=min_prop_gap,minimum_propeller_backbone_clearance_m=min_backbone_gap,max_motor_torque_Nm=max_motor,max_joint_angle_deg=float(np.rad2deg(max_joint)),max_rotor_position_estimation_error_m=float(a[:,-1].max()),tension_range_N=[float(a[:,24:48].min()),float(a[:,24:48].max())],contacts=contacts,allocation_failures=s.allocation_failures)
    checks=dict(no_contact=contacts==0,completed=s.d.time>=seconds-.01,position=report['max_position_error_m']<.35,height=report['max_height_error_m']<.15,propeller_clearance=min_prop_gap>.025,backbone_clearance=min_backbone_gap>.015,motor_limit=max_motor<=.6)
    if seconds>=120:checks.update(latched_twice=sum(e[1]=='latched' for e in events)==2,final_latched=report['final_latched'],final_gap=report['final_dock_gap_m']<.003,station_spacing=report['max_settled_station_angle_error_deg']<7,returned_hover=report['final_position_error_m']<.15)
    report['checks']={k:bool(v) for k,v in checks.items()};report['passed']=all(checks.values())
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT/f'{mode}_{seed}.csv',a,delimiter=',',header='time,true_x,true_y,true_z,est_x,est_y,est_z,gap,latched,angle_error_center,angle_error_front,angle_error_rear,'+','.join(f'rpm{i}' for i in range(6))+','+','.join(f'tilt{i}' for i in range(6))+','+','.join(f'tension{i}' for i in range(24))+',max_rotor_estimation_error')
    np.savez(OUT/f'snapshots_{mode}_{seed}.npz',**snapshots)
    (OUT/f'{mode}_{seed}.json').write_text(json.dumps(report,indent=2));return report

def validate():
    runs=[]
    for mode,seed in [('truth',0),('fused',0),('fused',1)]:
        r=trial(mode,seed);runs.append(r);print(json.dumps(r),flush=True);assert r['passed'],r
    (OUT/'validation.json').write_text(json.dumps(dict(design='three transverse rotor modules on the snake bodies',runs=runs),indent=2))
if __name__=='__main__':validate()
