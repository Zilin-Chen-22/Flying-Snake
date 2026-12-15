"""Reproducible headless physics, data-path and observability checks."""
import json
from pathlib import Path
import numpy as np
import mujoco
from hover import Simulation, PUSHES
from propulsion import Propulsion
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'v2'

def flight(s,seconds=20,wind=True,label='run',out_dir=None):
    out_dir=OUT if out_dir is None else out_dir
    out_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; contact_time=None
    for _ in range(round(seconds/s.dt)):
        s.step(wind=wind)
        truth=s.state(); est=s.feedback()
        rows.append(np.r_[s.d.time,s.d.qpos[:3],truth[3:6],s.nav.p,s.nav.R.as_rotvec(),s.rpm,s.command[:2]*10000,s.command[2:],truth[6:8]])
        assert np.isfinite(rows[-1]).all(),label
        if s.d.ncon:
            contact_time=float(s.d.time); break
    a=np.asarray(rows)
    np.savetxt(out_dir/(label+'.csv'),a,delimiter=',',header='time,true_x,true_y,true_z,true_rot_x,true_rot_y,true_rot_z,estimated_x,estimated_y,estimated_z,estimated_rot_x,estimated_rot_y,estimated_rot_z,rpm_L,rpm_R,cmd_rpm_L,cmd_rpm_R,cmd_tilt_L,cmd_tilt_R,tilt_L,tilt_R')
    return dict(label=label,mode=s.mode,elapsed_s=float(s.d.time),contact_time_s=contact_time,final_position_error_m=float(np.linalg.norm(truth[:3])),final_estimated_position_error_m=float(np.linalg.norm(est[:3])),final_attitude_deg=float(np.linalg.norm(truth[3:6])*180/np.pi),max_attitude_deg=float(np.max(np.linalg.norm(a[:,4:7],axis=1))*180/np.pi),max_tilt_deg=float(np.max(np.abs(a[:,-2:]))*180/np.pi),rpm_min=float(a[:,13:15].min()),rpm_max=float(a[:,13:15].max()),final_true_position=s.d.qpos[:3].tolist())

def run_validation():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'parameters.json').read_text()); fits=[]; runs=[]
    for motor in ['HULK2204.5-1750KV','HULK2204.5-2450KV']:
        c=cfg|{'motor_model':motor}; p=Propulsion(c); fits.append(p.report())
        grid=np.linspace(0,p.max_rpm,1000)
        assert p.thrust(0)==0 and np.all(np.diff(p.thrust(grid))>=0)
        assert np.isclose(p.thrust(p.rpm_for_thrust(2.31516)),2.31516)
        assert np.isclose(p.torque(2*1000),4*p.torque(1000))
        assert np.isclose(p.advance(0,1000,p.tau),1000*(1-np.exp(-1)))
        s=Simulation(mode='truth',config=c)
        for seed in range(6 if '1750' in motor else 1):
            s.reset(True,seed)
            r=flight(s,label=f'truth_{motor}_{seed}')
            assert r['contact_time_s'] is None and r['final_position_error_m']<.005,r
            runs.append(r)
    s=Simulation(initial=False,mode='imu-ideal')
    # Sensor conventions: hover gives +g specific force, free fall gives zero.
    assert np.allclose(s.d.sensor('accelerometer').data,[0,0,9.81],atol=1e-7)
    s.d.ctrl[:]=0; mujoco.mj_forward(s.m,s.d)
    assert np.linalg.norm(s.d.sensor('accelerometer').data)<1e-7
    s.reset(False)
    # IMU feedback must survive removal of truth-state API.
    real_state=s.state
    s.state=lambda *a,**k: (_ for _ in ()).throw(AssertionError('truth leakage'))
    s.step(wind=False)
    s.state=real_state
    s.reset(False)
    r=flight(s,label='imu_ideal'); runs.append(r)
    assert r['contact_time_s'] is None and r['final_position_error_m']<.01,r
    # All interactive push directions, including attitude torques, on IMU-only feedback.
    for key,wrench in PUSHES.items():
        s.reset(False); s.push(wrench)
        r=flight(s,seconds=10,wind=False,label=f'imu_ideal_push_{key}')
        assert r['contact_time_s'] is None and r['final_position_error_m']<.015 and r['final_attitude_deg']<1,r
        runs.append(r)
    for seed in range(3):
        s=Simulation(mode='imu'); s.reset(False,seed)
        runs.append(flight(s,label=f'imu_noisy_{seed}'))
    # Same IMU stream and same controls under uniform translation/constant velocity.
    a=Simulation(False,'imu-ideal'); b=Simulation(False,'imu-ideal')
    b.d.qpos[0]+=.4; b.d.qvel[0]=.05
    mujoco.mj_forward(b.m,b.d)
    max_control_gap=0.; max_sensor_gap=0.
    for _ in range(500):
        a.step(False); b.step(False)
        max_control_gap=max(max_control_gap,float(np.max(abs(a.command-b.command))))
        max_sensor_gap=max(max_sensor_gap,float(np.max(abs(a.d.sensordata-b.d.sensordata))))
    assert max_control_gap<1e-6 and max_sensor_gap<1e-6
    assert abs((b.d.qpos[0]-a.d.qpos[0])-.65)<1e-6
    observability=dict(test='x0 offset 0.4 m plus vx0 0.05 m/s, 5 s',final_true_position_gap_m=float(b.d.qpos[0]-a.d.qpos[0]),max_control_gap=max_control_gap,max_imu_gap=max_sensor_gap)
    # kq sensitivity: keep the nominal controller while changing the plant coefficient.
    sensitivity=[]
    s=Simulation(mode='truth')
    for multiplier in [0.,.5,2.]:
        s.prop.kq=cfg['reaction_kq_Nm_per_rad_s_squared']*multiplier
        s.reset(True)
        r=flight(s,label=f'kq_{multiplier}')
        assert r['contact_time_s'] is None and r['final_position_error_m']<.01,r
        sensitivity.append(r)
    report=dict(mujoco=mujoco.__version__,config=cfg,fits=fits,mass_kg=s.mass,hover_rpm=s.hover_rpm,hover_thrust_N=s.hover_thrust,max_closed_loop_pole=float(max(abs(s.poles))),sensor_conventions='hover +g, freefall zero: passed',imu_feedback_truth_api_blocked_test='passed',observability=observability,runs=runs,kq_sensitivity=sensitivity)
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__': run_validation()
