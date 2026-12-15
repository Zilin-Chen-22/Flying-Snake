from pathlib import Path
import json,urllib.request,urllib.error
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from simulation import Snake,PRESETS
from panel import Panel
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results_tendon'
SCHEDULE={0:'straight',5:'left',17:'right',29:'s_left',41:'s_right',53:'front',65:'rear',77:'straight'}

def trial(mode='fused',seed=0,seconds=90):
    s=Snake(mode,seed);rows=[];events=[];snapshots={};settled_errors=[];minimum_rotor_spacing=10.;shape_errors=[];tip_errors=[];com_errors=[];tensions=[];motor_torques=[]
    for i in range(round(seconds/s.dt)):
        if i%100==0 and i//100 in SCHEDULE:
            name=SCHEDULE[i//100];s.shape(name);events.append([round(s.d.time,2),name])
        if i in [1300,3700,6100,8300]:s.push()
        s.step()
        points=s.d.site_xpos[s.sites]
        distances=np.linalg.norm(points[:,None]-points[None,:],axis=2)+np.eye(6)*100
        minimum_rotor_spacing=min(minimum_rotor_spacing,float(distances.min()))
        rot=Rotation.from_quat(s.d.qpos[3:7],scalar_first=True).as_rotvec()
        actual=np.array([s.d.qpos[s.shape_q[:16]].sum(),s.d.qpos[s.shape_q[16:]].sum()])
        goal=np.array([s.target[:16].sum(),s.target[16:].sum()])
        q_est=s.shape_filter.joints
        shape_errors.append(np.rad2deg(q_est-s.d.qpos[s.shape_q]))
        # Evaluation only: transform true geometry to the root frame for comparison.
        root_R=Rotation.from_quat(s.d.qpos[3:7],scalar_first=True).as_matrix()
        true_sites=(s.d.site_xpos[s.sites]-s.d.qpos[:3])@root_R
        s.geometry()
        tip_errors.append(np.linalg.norm(true_sites-s.kin.site_xpos[s.sites],axis=1))
        true_com=(s.d.subtree_com[1]-s.d.qpos[:3])@root_R
        com_errors.append(np.linalg.norm(true_com-s.kin.subtree_com[1]))
        tensions.append(s.drive.tension.copy());motor_torques.append(s.drive.motor_torque.copy())
        rows.append(np.r_[s.d.time,s.d.qpos[:3],s.nav.p,rot,actual,goal,s.rpm,s.tilt_command,s.shape_filter.sections.ravel(),s.drive.tension])
        if i in [1600,2800,4000,5200,6400,7600,8900]:settled_errors.append(float(max(abs(np.rad2deg(actual-goal)))))
        if i in [100,1600,2800,4000,5200]:snapshots[f'{mode}_{seed}_{s.preset}']=s.d.qpos.copy()
        assert np.isfinite(rows[-1]).all(),(mode,seed,s.d.time)
        assert not s.d.ncon,('contact',mode,seed,s.d.time)
    a=np.array(rows);err=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
    report=dict(mode=mode,seed=seed,duration=seconds,mass_kg=s.mass,max_position_error_m=float(err.max()),final_position_error_m=float(err[-1]),max_height_error_m=float(abs(a[:,3]-1).max()),max_attitude_deg=float(np.rad2deg(np.linalg.norm(a[:,7:10],axis=1)).max()),rpm_range=[float(a[:,14:20].min()),float(a[:,14:20].max())],max_rotor_tilt_deg=float(np.rad2deg(abs(a[:,20:26])).max()),final_shape_deg=np.rad2deg(a[-1,10:12]).tolist(),events=events,estimator_rejections=s.nav.rejected,max_settled_shape_error_deg=max(settled_errors,default=0),minimum_rotor_center_spacing_m=minimum_rotor_spacing)
    total_errors=np.array(shape_errors).reshape(-1,2,16).sum(axis=2)
    report.update(max_total_shape_estimation_error_deg=float(abs(total_errors).max()),rms_joint_estimation_error_deg=float(np.sqrt(np.mean(np.array(shape_errors)**2))),max_rotor_position_estimation_error_m=float(np.max(tip_errors)),max_com_estimation_error_m=float(np.max(com_errors)),tension_range_N=[float(np.min(tensions)),float(np.max(tensions))],max_motor_torque_Nm=float(np.max(np.abs(motor_torques))))
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT/f'{mode}_{seed}.csv',a,delimiter=',',header='time,true_x,true_y,true_z,est_x,est_y,est_z,rot_x,rot_y,rot_z,front_angle,rear_angle,front_goal,rear_goal,'+','.join(f'rpm{i}' for i in range(6))+','+','.join(f'tilt{i}' for i in range(6))+','+','.join(f'section_est{i}' for i in range(6))+','+','.join(f'tension{i}' for i in range(12)))
    np.savez(OUT/f'snapshots_{mode}_{seed}.npz',**snapshots)
    (OUT/f'{mode}_{seed}.json').write_text(json.dumps(report,indent=2))
    np.savez(OUT/f'errors_{mode}_{seed}.npz',joint_error_deg=shape_errors,rotor_error_m=tip_errors,com_error_m=com_errors)
    # After the last transition: position, height and shape must settle, not just remain airborne.
    assert report['max_position_error_m']<.35,report
    assert report['max_height_error_m']<.15,report
    assert report['max_total_shape_estimation_error_deg']<5,report
    assert report['max_rotor_position_estimation_error_m']<.06,report
    assert report['max_motor_torque_Nm']<=.25 and report['tension_range_N'][0]>=0,report
    assert report['max_settled_shape_error_deg']<3 and minimum_rotor_spacing>.125,report
    if seconds>=90:
        assert report['final_position_error_m']<.15 and max(abs(np.rad2deg(a[-1,10:12])))<2,report
    return report

def verify_interfaces():
    from test_mouse_perturb import verify_mouse_perturb
    mouse_checks=verify_mouse_perturb()
    # Exercise the actual loopback button endpoint without opening a browser.
    panel=Panel()
    try:
        with urllib.request.urlopen(panel.url) as r:assert '整体左弯' in r.read().decode()
        for command in list(PRESETS)+['auto','hold','push','reset']:
            req=urllib.request.Request(panel.url+'api/command',data=json.dumps({'command':command}).encode(),headers={'X-Control-Token':panel.token,'Content-Type':'application/json'})
            with urllib.request.urlopen(req) as r:assert r.status==200
            assert panel.events.get()==command
        try:
            urllib.request.urlopen(urllib.request.Request(panel.url+'api/command',data=b'{"command":"left"}'))
            raise AssertionError('Missing token accepted')
        except urllib.error.HTTPError as e:assert e.code==403
    finally:panel.close()
    # No global truth feedback in fused mode; shape filter accepts sensors only.
    isolated=Snake('fused')
    isolated.truth_state=lambda: (_ for _ in ()).throw(AssertionError('truth feedback leak'))
    for _ in range(20):isolated.step()
    # The entire flight allocation must work without access to the physical MjData.
    physical=isolated.d
    class NoPlantAccess:
        def __getattr__(self,name):raise AssertionError('Plant feedback leak: '+name)
    isolated.d=NoPlantAccess()
    isolated.allocate()
    isolated.d=physical
    assert not any(n+'_drive' in [isolated.m.actuator(i).name for i in range(isolated.m.nu)] for n in isolated.shape_names)
    assert len(isolated.info['cables'])==12 and len(isolated.info['spools'])==6
    # Same sensor values yield the same reconstruction, regardless of plant state.
    from shape_estimator import ShapeEstimator
    f1,f2=ShapeEstimator(),ShapeEstimator()
    imus=[(np.zeros(3),np.array([0,0,9.81])) for _ in range(3)]
    moved=[(np.zeros(3),np.array([0,0,9.81])),(np.array([0,0,.1]),np.array([0,0,9.81])),imus[2]]
    f1.update(np.zeros(6),imus,.002);f2.update(np.zeros(6),moved,.002)
    assert f2.sections[0].sum()>f1.sections[0].sum()
    # Tendons can pull but cannot push; exercise a deliberately slack cable.
    old=physical.ten_length.copy()
    physical.ten_length[isolated.drive.tendon]=isolated.drive.reference-.02
    isolated.drive.apply(physical)
    assert np.all(isolated.drive.tension==0)
    physical.ten_length[:]=old
    # Virtual work: one cable's pull must create -T*dL/dq on the passive joint.
    probe=mujoco.MjData(isolated.m);model=isolated.m
    mujoco.mj_forward(model,probe)
    tid=model.tendon('front_cable_2_plus').id
    uid=model.actuator('front_cable_2_plus_pull').id
    joint=model.joint('front_bend_8')
    probe.ctrl[uid]=-3.;mujoco.mj_forward(model,probe)
    torque=probe.qfrc_actuator[joint.dofadr[0]];length=probe.ten_length[tid]
    probe.qpos[joint.qposadr[0]]+=1e-6;mujoco.mj_forward(model,probe)
    derivative=(probe.ten_length[tid]-length)/1e-6
    assert abs(torque+3*derivative)<1e-6
    return dict(panel_endpoints='passed',flight_feedback_isolation='passed',slack_cable='passed',cable_virtual_work='passed',mouse_perturb=mouse_checks)

def validate():
    checks=verify_interfaces()
    runs=[]
    for mode,seed in [('truth',0),('fused',0),('fused',1),('fused',2)]:
        r=trial(mode,seed);runs.append(r);print(json.dumps(r),flush=True)
    report=dict(architecture='two tendon-driven HKU 16-disk trunks, 3 twin-rotor stations',**checks,shape_filter_inputs='six spool encoders + three noisy six-axis IMUs; planar gyro fusion',runs=runs)
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':validate()
