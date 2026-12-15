from pathlib import Path
import json,urllib.request,urllib.error
import numpy as np
from scipy.spatial.transform import Rotation
from simulation import Snake,PRESETS
from panel import Panel
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
SCHEDULE={0:'straight',5:'left',17:'right',29:'s_left',41:'s_right',53:'front',65:'rear',77:'straight'}

def trial(mode='fused',seed=0,seconds=90):
    s=Snake(mode,seed);rows=[];events=[];snapshots={};settled_errors=[];minimum_rotor_spacing=10.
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
        rows.append(np.r_[s.d.time,s.d.qpos[:3],s.nav.p,rot,actual,goal,s.rpm,s.tilt_command])
        if i in [1600,2800,4000,5200,6400,7600,8900]:settled_errors.append(float(max(abs(np.rad2deg(actual-goal)))))
        if i in [100,1600,2800,4000,5200]:snapshots[f'{mode}_{seed}_{s.preset}']=s.d.qpos.copy()
        assert np.isfinite(rows[-1]).all(),(mode,seed,s.d.time)
        assert not s.d.ncon,('contact',mode,seed,s.d.time)
    a=np.array(rows);err=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
    report=dict(mode=mode,seed=seed,duration=seconds,mass_kg=s.mass,max_position_error_m=float(err.max()),final_position_error_m=float(err[-1]),max_height_error_m=float(abs(a[:,3]-1).max()),max_attitude_deg=float(np.rad2deg(np.linalg.norm(a[:,7:10],axis=1)).max()),rpm_range=[float(a[:,14:20].min()),float(a[:,14:20].max())],max_rotor_tilt_deg=float(np.rad2deg(abs(a[:,20:26])).max()),final_shape_deg=np.rad2deg(a[-1,10:12]).tolist(),events=events,estimator_rejections=s.nav.rejected,max_settled_shape_error_deg=max(settled_errors,default=0),minimum_rotor_center_spacing_m=minimum_rotor_spacing)
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT/f'{mode}_{seed}.csv',a,delimiter=',',header='time,true_x,true_y,true_z,est_x,est_y,est_z,rot_x,rot_y,rot_z,front_angle,rear_angle,front_goal,rear_goal,'+','.join(f'rpm{i}' for i in range(6))+','+','.join(f'tilt{i}' for i in range(6)))
    np.savez(OUT/f'snapshots_{mode}_{seed}.npz',**snapshots)
    # After the last transition: position, height and shape must settle, not just remain airborne.
    assert report['max_position_error_m']<.35,report
    assert report['max_height_error_m']<.15,report
    assert report['max_settled_shape_error_deg']<3 and minimum_rotor_spacing>.125,report
    if seconds>=90:
        assert report['final_position_error_m']<.15 and max(abs(np.rad2deg(a[-1,10:12])))<2,report
    return report

def validate():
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
    # No global truth feedback in fused mode: geometry only copies noisy shape encoders.
    isolated=Snake('fused')
    isolated.truth_state=lambda: (_ for _ in ()).throw(AssertionError('truth feedback leak'))
    for _ in range(20):isolated.step()
    runs=[]
    for mode,seed in [('truth',0),('fused',0),('fused',1),('fused',2)]:
        r=trial(mode,seed);runs.append(r);print(json.dumps(r),flush=True)
    report=dict(architecture='two HKU 16-disk trunks, 3 twin-rotor stations',panel_endpoints='passed',runs=runs)
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':validate()
