from pathlib import Path
import json,urllib.request,urllib.error
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from simulation import Snake,PRESETS
from panel import Panel
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results_spatial'
SCHEDULE={0:'straight',8:'left',22:'right',36:'up',50:'down',64:'s_vertical',78:'spatial',92:'spatial_reverse',106:'straight'}
PUSH_TIMES=[18,46,74,102]

def trial(mode='fused',seed=0,seconds=120):
    s=Snake(mode,seed);rows=[];snapshots={};settled=[];qerrors=[];rotor_errors=[];com_errors=[];orientation_errors=[]
    minimum_spacing=10.;max_q=0.;max_motor=0.;contacts=0
    for i in range(round(seconds/s.dt)):
        if i%100==0 and i//100 in SCHEDULE:s.shape(SCHEDULE[i//100])
        if i in [t*100 for t in PUSH_TIMES]:s.push()
        s.step()
        q=s.d.qpos[s.shape_q].reshape(2,16,2)
        actual=q.sum(axis=1);goal=s.target.sum(axis=1);est=s.shape_filter.sections.sum(axis=1)
        qerrors.append(np.rad2deg(s.shape_filter.joints-s.d.qpos[s.shape_q]))
        base_R=Rotation.from_quat(s.d.qpos[3:7],scalar_first=True).as_matrix()
        s.geometry()
        rotor_errors.append(np.linalg.norm((s.d.site_xpos[s.sites]-s.d.qpos[:3])@base_R-s.kin.site_xpos[s.sites],axis=1))
        com_errors.append(np.linalg.norm((s.d.subtree_com[1]-s.d.qpos[:3])@base_R-s.kin.subtree_com[1]))
        oe=[]
        for name in ['front_tip','rear_tip']:
            sid=s.m.site(name+'_imu').id
            true_R=base_R.T@s.d.site_xmat[sid].reshape(3,3)
            estimated_R=s.kin.site_xmat[sid].reshape(3,3)
            oe.append(np.rad2deg(np.linalg.norm(Rotation.from_matrix(estimated_R.T@true_R).as_rotvec())))
        orientation_errors.append(oe)
        points=s.d.site_xpos[s.sites];dist=np.linalg.norm(points[:,None]-points[None,:],axis=2)+np.eye(6)*100
        minimum_spacing=min(minimum_spacing,float(dist.min()))
        max_q=max(max_q,float(abs(q).max()));max_motor=max(max_motor,float(abs(s.drive.motor_torque).max()))
        rot=Rotation.from_matrix(base_R).as_rotvec()
        rows.append(np.r_[s.d.time,s.d.qpos[:3],s.nav.p,rot,actual.ravel(),goal.ravel(),est.ravel(),s.rpm,s.tilt_command,s.drive.tension])
        if i in [(t+12)*100 for t in SCHEDULE if t>0]:settled.append(float(abs(np.rad2deg(actual-goal)).max()))
        if i in [500,4800,9000]:snapshots[f'{mode}_{seed}_{s.preset}']=s.d.qpos.copy()
        if s.d.ncon:contacts+=1;break
        if not np.isfinite(rows[-1]).all():break
    a=np.array(rows);err=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
    r=dict(mode=mode,seed=seed,duration=float(s.d.time),mass_kg=s.mass,max_position_error_m=float(err.max()),final_position_error_m=float(err[-1]),max_height_error_m=float(abs(a[:,3]-1).max()),final_5s_position_rms_m=float(np.sqrt(np.mean(err[-500:]**2))),max_attitude_deg=float(np.rad2deg(np.linalg.norm(a[:,7:10],axis=1)).max()),max_settled_shape_error_deg=max(settled,default=0),max_total_component_estimation_error_deg=float(np.rad2deg(abs(a[:,18:22]-a[:,10:14])).max()),rms_joint_estimation_error_deg=float(np.sqrt(np.mean(np.array(qerrors)**2))),max_rotor_position_estimation_error_m=float(np.max(rotor_errors)),max_com_estimation_error_m=float(np.max(com_errors)),max_tip_orientation_error_deg=float(np.max(orientation_errors)),rpm_range=[float(a[:,22:28].min()),float(a[:,22:28].max())],max_tilt_deg=float(np.rad2deg(abs(a[:,28:34])).max()),tension_range_N=[float(a[:,34:58].min()),float(a[:,34:58].max())],max_motor_torque_Nm=max_motor,max_joint_angle_deg=float(np.rad2deg(max_q)),minimum_rotor_spacing_m=minimum_spacing,contacts=contacts,allocation_failures=s.allocation_failures,final_shape_deg=np.rad2deg(a[-1,10:14]).tolist())
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT/f'{mode}_{seed}.csv',a,delimiter=',',header='time,true_x,true_y,true_z,est_x,est_y,est_z,rot_x,rot_y,rot_z,'+','.join(f'{g}_{arm}_{axis}' for g in ['actual','goal','estimated'] for arm in ['front','rear'] for axis in ['x','y'])+','+','.join(f'rpm{i}' for i in range(6))+','+','.join(f'tilt{i}' for i in range(6))+','+','.join(f'tension{i}' for i in range(24)))
    np.savez(OUT/f'snapshots_{mode}_{seed}.npz',**snapshots)
    np.savez(OUT/f'errors_{mode}_{seed}.npz',joint_error_deg=qerrors,rotor_error_m=rotor_errors,com_error_m=com_errors,orientation_error_deg=orientation_errors)
    checks=dict(no_contact=contacts==0,completed=s.d.time>=seconds-.01,position=r['max_position_error_m']<.4,height=r['max_height_error_m']<.15,shape=r['max_settled_shape_error_deg']<5,rotor_estimate=r['max_rotor_position_estimation_error_m']<.08,orientation_estimate=r['max_tip_orientation_error_deg']<8,joint_limits=r['max_joint_angle_deg']<12.5)
    if seconds>=120:checks['settled']=r['final_5s_position_rms_m']<.12 and max(abs(np.array(r['final_shape_deg'])))<3
    checks={k:bool(v) for k,v in checks.items()}
    r['checks']=checks;r['passed']=all(checks.values())
    (OUT/f'{mode}_{seed}.json').write_text(json.dumps(r,indent=2))
    return r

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
    assert len(isolated.info['cables'])==24 and len(isolated.info['spools'])==12
    assert len(isolated.shape_q)==64 and isolated.m.ntendon==24
    # Same sensor values yield the same reconstruction, regardless of plant state.
    from shape_estimator import ShapeEstimator
    f1,f2=ShapeEstimator(),ShapeEstimator()
    imus=[(np.zeros(3),np.array([0,0,9.81])) for _ in range(3)]
    moved=[(np.zeros(3),np.array([0,0,9.81])),(np.array([0,0,.1]),np.array([0,0,9.81])),imus[2]]
    f1.update(np.zeros(12),imus,.002);f2.update(np.zeros(12),moved,.002)
    assert np.linalg.norm(f2.sections-f1.sections)>1e-8
    # Tendons can pull but cannot push; exercise a deliberately slack cable.
    old=physical.ten_length.copy()
    physical.ten_length[isolated.drive.tendon]=isolated.drive.reference-.02
    isolated.drive.apply(physical)
    assert np.all(isolated.drive.tension==0)
    physical.ten_length[:]=old
    # Virtual work: one cable's pull must create -T*dL/dq on the passive joint.
    for axis in ['x','y']:
        probe=mujoco.MjData(isolated.m);model=isolated.m
        mujoco.mj_forward(model,probe)
        tid=model.tendon(f'front_cable_2_{axis}_plus').id
        uid=model.actuator(f'front_cable_2_{axis}_plus_pull').id
        joint=model.joint(f'front_bend_8_{axis}')
        probe.ctrl[uid]=-3.;mujoco.mj_forward(model,probe)
        torque=probe.qfrc_actuator[joint.dofadr[0]];length=probe.ten_length[tid]
        probe.qpos[joint.qposadr[0]]+=1e-6;mujoco.mj_forward(model,probe)
        derivative=(probe.ten_length[tid]-length)/1e-6
        assert torque>.01 and abs(torque+3*derivative)<1e-6
    # Check ordered spatial rotations against independent MuJoCo kinematics.
    from shape_estimator import endpoint_rotation
    isolated.shape_filter.sections[:]=np.deg2rad([[[5,3],[2,-4],[-2,5]],[[3,4],[2,3],[1,-4]]])
    isolated.geometry()
    for arm,name in enumerate(['front_tip','rear_tip']):
        sid=isolated.m.site(name+'_imu').id
        np.testing.assert_allclose(isolated.kin.site_xmat[sid].reshape(3,3),endpoint_rotation(isolated.shape_filter.sections[arm],arm),atol=1e-10)
    return dict(panel_endpoints='passed',flight_feedback_isolation='passed',slack_cable='passed',cable_virtual_work_both_axes='passed',spatial_kinematics='passed',mouse_perturb=mouse_checks)

def validate():
    checks=verify_interfaces()
    runs=[]
    for mode,seed in [('truth',0),('fused',0),('fused',1),('fused',2)]:
        r=trial(mode,seed);runs.append(r);print(json.dumps(r),flush=True)
        assert r['passed'],r
    report=dict(architecture='two spatial 16-disk trunks, 12 spool motors, 24 tendons, 3 twin-rotor stations',**checks,shape_filter_inputs='twelve spool encoders + three noisy six-axis IMUs; spatial relative orientation fusion',runs=runs)
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':validate()
