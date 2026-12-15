"""Open-loop reaction torque check. No flight allocation or stabilization."""
import json
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from compact_simulation import CompactSnake

def run():
    reports=[]
    for name,speeds,reaction in [('A_only',[1,0],True),('B_only',[0,1],True),('opposite_pair',[1,1],True),('A_spin_only_no_air_forces',[1,0],False)]:
        s=CompactSnake();s.rpm_command=np.array(speeds)*s.hover_rpm;s.d.qvel[s.spin_v]=-s.sign*s.rpm_command*2*np.pi/60;s.tilt_command[:]=0
        s.apply_actuation()
        if not reaction:
            s.m.opt.gravity[:]=0;s.d.ctrl[s.forces]=0;s.d.ctrl[s.torques]=0;s.d.ctrl[s.spin_motors]=0
        mujoco.mj_forward(s.m,s.d)
        initial_torque=float(s.d.qfrc_actuator[5])
        mujoco.mj_subtreeVel(s.m,s.d);initial_momentum=float(s.d.subtree_angmom[1,2])
        for _ in range(100):
            s.drive.encoders(s.d,s.rng);s.apply_actuation()
            if not reaction:
                s.d.ctrl[s.forces]=0;s.d.ctrl[s.torques]=0
                error=-s.sign*s.rpm_command*2*np.pi/60-s.d.qvel[s.spin_v]
                s.d.ctrl[s.spin_motors]=np.clip(s.spin_config['spin_inertia_kg_m2']*error/s.spin_config['speed_time_constant_s'],-.25,.25)
            mujoco.mj_step(s.m,s.d);mujoco.mj_forward(s.m,s.d)
        mujoco.mj_subtreeVel(s.m,s.d)
        reports.append(dict(case=name,rpm=s.rpm.tolist(),initial_z_torque_Nm=initial_torque,duration_s=float(s.d.time),root_yaw_deg=float(Rotation.from_quat(s.d.qpos[3:7],scalar_first=True).as_euler('xyz',degrees=True)[2]),root_local_z_rate_deg_s=float(np.rad2deg(s.d.qvel[5])),total_z_angular_momentum=float(s.d.subtree_angmom[1,2]),change_z_angular_momentum=float(s.d.subtree_angmom[1,2])-initial_momentum))
    assert reports[0]['initial_z_torque_Nm']>.01
    assert reports[1]['initial_z_torque_Nm']<-.01
    assert abs(reports[2]['initial_z_torque_Nm'])<1e-9
    assert reports[0]['change_z_angular_momentum']>.001
    assert reports[1]['change_z_angular_momentum']<-.001
    assert abs(reports[3]['change_z_angular_momentum'])<1e-5
    result=dict(flight_control_enabled=False,passed=True,runs=reports)
    path=Path(__file__).parent/'results_compact'/'reaction_check.json';path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
