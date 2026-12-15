"""No-window regression tests for noisy IMU + angular flow + slant range."""
import json
from pathlib import Path
import numpy as np
import mujoco
from hover import Simulation,PUSHES
from aiding_sensors import AidingSensors
OUT=Path(__file__).resolve().parent/'results/v3'

def flight(s,seed,seconds=60,dropout=False):
    s.reset(False,seed)
    if dropout:s.aiding.drop_window=(25.,25.5)
    rows=[]
    for i in range(round(seconds/s.dt)):
        if i in (1500,3000,4500):
            s.push(PUSHES[{1500:'I',3000:'T',4500:'Y'}[i]])
        s.step()
        x=s.state()
        rows.append(np.r_[s.d.time,s.d.qpos[:3],s.nav.p,x[3:6],s.nav.R.as_rotvec(),s.nav.ba,s.nav.bg])
        assert np.isfinite(rows[-1]).all()
        assert not s.d.ncon, ('contact',seed,s.d.time)
    a=np.asarray(rows);pos_err=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
    label=f'fused_seed{seed}'+('_outage' if dropout else '')
    np.savetxt(OUT/(label+'.csv'),a,delimiter=',',header='time,true_x,true_y,true_z,est_x,est_y,est_z,true_rx,true_ry,true_rz,est_rx,est_ry,est_rz,ba_x,ba_y,ba_z,bg_x,bg_y,bg_z')
    r=dict(label=label,seconds=seconds,final_position_error_m=float(pos_err[-1]),max_position_error_m=float(max(pos_err)),last_10s_position_rms_m=float(np.sqrt(np.mean(pos_err[-1000:]**2))),max_height_error_m=float(max(abs(a[:,3]-1))),last_10s_height_rms_m=float(np.sqrt(np.mean((a[-1000:,3]-1)**2))),final_attitude_error_deg=float(np.linalg.norm(a[-1,7:10])*180/np.pi),final_true_position=s.d.qpos[:3].tolist(),aiding_packets=s.aiding.accepted,missing_packets=s.aiding.missing,ekf_rejected=s.nav.rejected)
    assert r['final_position_error_m']<.15 and r['last_10s_height_rms_m']<.025,r
    assert np.min(np.linalg.eigvalsh(s.nav.P))>-1e-10
    return r

def run_validation():
    OUT.mkdir(parents=True,exist_ok=True)
    # Pinhole axis/rotation signs and metric scale, independently specified cases.
    depth,flow=AidingSensors.ideal(2,np.eye(3),np.array([1.,2.,0.]),np.zeros(3))
    assert depth==2 and np.allclose(flow,[-.5,1.])
    _,rot_flow=AidingSensors.ideal(1,np.eye(3),np.zeros(3),np.array([.1,.2,0]))
    assert np.allclose(rot_flow,[.2,.1])
    s=Simulation(False,'fused')
    state=s.state
    s.state=lambda *a,**k: (_ for _ in ()).throw(AssertionError('truth feedback leak'))
    for _ in range(100):s.step(False)
    s.state=state
    # Sensor packets invariant to horizontal translation: no hidden position sensor.
    a=Simulation(False,'fused');b=Simulation(False,'fused')
    b.d.qpos[:2]+=[.4,-.3];mujoco.mj_forward(b.m,b.d)
    pa=a.aiding.sample(a.m,a.d);pb=b.aiding.sample(b.m,b.d)
    assert np.allclose(pa[0],pb[0]) and np.isclose(pa[1],pb[1])
    # Out-of-range sensor returns missing, never synthetic zero velocity.
    b.d.qpos[2]=5;mujoco.mj_forward(b.m,b.d);b.aiding.next_time=0
    assert b.aiding.sample(b.m,b.d) is None
    results=[flight(s,seed) for seed in range(3)]
    results.append(flight(s,3,dropout=True))
    report=dict(config=s.config,imu_truth_api_blocked='passed',horizontal_translation_invariance='passed',flow_axis_and_rotation_tests='passed',out_of_range_missing='passed',runs=results)
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':run_validation()
