"""Matched open-close-open-close trials with noisy sensors and fixed disturbances."""
import argparse,json,importlib.util
from pathlib import Path
import numpy as np
from compact_simulation import CompactSnake
ROOT=Path(__file__).parent

def run(version='current',seed=0,seconds=175,outdir=None):
    archived={'baseline':'compact_simulation.py','enhanced':'centroidal_first_trial.py','enhanced_shape_rate':'centroidal_shape_rate_trial.py','enhanced_tuned':'centroidal_command_accel_trial.py','measured_accel_trial':'centroidal_measured_accel_trial.py'}
    if version in archived:
        spec=importlib.util.spec_from_file_location('before_centroidal',ROOT/'history/before_centroidal'/archived[version])
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        if version!='baseline':
            observer_spec=importlib.util.spec_from_file_location('old_centroidal',ROOT/'history/before_centroidal/centroidal_numeric_derivative.py')
            observer=importlib.util.module_from_spec(observer_spec);observer_spec.loader.exec_module(observer)
            old.CentroidalObserver=observer.CentroidalObserver
        s=old.CompactSnake(seed=seed)
    else:s=CompactSnake(seed=seed,dynamic_compensation=version!='tilt_only')
    out=(ROOT/'results_centroidal' if outdir is None else Path(outdir))/f'{version}_{seed}';out.mkdir(parents=True,exist_ok=True)
    rows=[];snap={};events=[];last=False;maxp=0.;clear=100.;max_torque=0.;peak_h=0.;peak_hrotor=0.;peak_comp=0.
    for i in range(round(seconds/s.dt)):
        if i in [500,11500]:s.shape('ring_close')
        if i==6500:s.shape('ring_open')
        if i in [5500,9000,16500]:s.push()
        s.step();latched=bool(s.d.eq_active[s.latch_id])
        if latched!=last:events.append([float(s.d.time),latched])
        last=latched
        error=s.d.qpos[:3]-[0,0,1];maxp=max(maxp,float(np.linalg.norm(error)))
        gap=float(np.linalg.norm(np.diff(s.d.site_xpos[s.dock_sites],axis=0)))
        clear=min(clear,float(np.linalg.norm(np.diff(s.prop_centers(),axis=0))-s.spin_config['prop_diameter_m']))
        max_torque=max(max_torque,float(abs(s.drive.motor_torque).max()))
        if hasattr(s,'centroidal'):
            peak_h=max(peak_h,float(np.linalg.norm(s.centroidal.h-s.centroidal.hrotor)))
            peak_hrotor=max(peak_hrotor,float(np.linalg.norm(s.centroidal.hrotor)))
            peak_comp=max(peak_comp,float(np.linalg.norm(s.centroidal.Idot@s.nav.omega+s.centroidal.hdot+np.cross(s.nav.omega,s.centroidal.h))))
        rows.append(np.r_[s.d.time,s.d.qpos[:3],s.nav.p,gap,int(latched),s.rpm,s.tilt_command,s.allocation_residual])
        if i in [6000,11000,17000]:snap[str(i)]=s.d.qpos.copy()
        if i%1000==0:print(version,seed,round(s.d.time,1),'gap',round(gap,4),'peak',round(maxp,4),flush=True)
        if s.d.ncon or not np.isfinite(s.d.qpos).all():break
    a=np.array(rows);e=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
    r=dict(version=version,seed=seed,duration=float(s.d.time),max_position_error_m=float(e.max()),rms_position_error_m=float(np.sqrt(np.mean(e*e))),max_height_error_m=float(abs(a[:,3]-1).max()),final_position_error_m=float(e[-1]),navigation_error_rms_m=float(np.sqrt(np.mean(np.sum((a[:,1:4]-a[:,4:7])**2,axis=1)))),latch_events=events,final_gap_m=gap,min_prop_clearance_m=clear,contacts=int(s.d.ncon),allocation_failures=s.allocation_failures,max_spool_torque_Nm=max_torque,peak_internal_nonspin_momentum=peak_h,peak_rotor_momentum=peak_hrotor,peak_filtered_momentum_bias_diagnostic_Nm=peak_comp)
    if not hasattr(s,'centroidal'):
        for key in ['peak_internal_nonspin_momentum','peak_rotor_momentum','peak_filtered_momentum_bias_diagnostic_Nm']:r[key]=None
    r['passed']=bool(s.d.time>=seconds-.01 and maxp<.5 and r['max_height_error_m']<.2 and clear>.02 and not s.d.ncon and not s.allocation_failures and (seconds<175 or (last and gap<.003 and sum(x[1] for x in events)==2)))
    out.mkdir(parents=True,exist_ok=True)
    np.savetxt(out/'trace.csv',a,delimiter=',',header='time,x,y,z,estimated_x,estimated_y,estimated_z,gap,latched,rpm_a,rpm_b,roll_a,pitch_a,roll_b,pitch_b,allocation_residual')
    np.savez(out/'snapshots.npz',**snap);(out/'validation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2),flush=True)
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--version',choices=['current','baseline','tilt_only','enhanced','enhanced_shape_rate','enhanced_tuned','measured_accel_trial','damped'],default='current');p.add_argument('--seed',type=int,default=0);p.add_argument('--seconds',type=float,default=175);a=p.parse_args();run(a.version,a.seed,a.seconds)
