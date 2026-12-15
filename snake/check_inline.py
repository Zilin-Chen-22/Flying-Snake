"""Inline geometry, sensor extrinsic and controller/plant boundary checks."""
import json
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from compact_simulation import CompactSnake, PRESETS
from test_mouse_perturb import verify_mouse_perturb
from test_rotor_spin import run as check_spin

ROOT=Path(__file__).parent
OUT=ROOT/'results_inline'

def clearances(s,d):
    centers=s.prop_centers(d)
    # A sphere around the swept propeller disk bounds every tilt orientation.
    values=[]
    for side in ['left','middle','right']:
        for i in range(1,s.info['disks_per_segment']+1):
            rod=s.m.geom(f'{side}_rod_{i}').id
            center=d.geom_xpos[rod];axis=d.geom_xmat[rod].reshape(3,3)[:,2]
            half=s.m.geom_size[rod,1]
            closest=center+np.clip((centers-center)@axis,-half,half)[:,None]*axis
            values.extend(np.linalg.norm(centers-closest,axis=1)-s.spin_config['prop_diameter_m']/2-s.m.geom_size[rod,0])
            disk=s.m.geom(f'{side}_disk_{i}').id
            radius=np.linalg.norm(s.m.geom_size[disk,:2])
            values.extend(np.linalg.norm(centers-d.geom_xpos[disk],axis=1)-s.spin_config['prop_diameter_m']/2-radius)
    return float(min(values)),float(np.linalg.norm(centers[1]-centers[0])-s.spin_config['prop_diameter_m'])

def run():
    OUT.mkdir(exist_ok=True)
    s=CompactSnake();d=mujoco.MjData(s.m)
    mujoco.mj_forward(s.m,d)
    disks=[s.m.geom(i) for i in range(s.m.ngeom) if '_disk_' in s.m.geom(i).name]
    assert len(disks)==12
    for side in ['left','middle','right']:
        ids=[s.m.geom(f'{side}_disk_{i}').id for i in range(1,5)]
        np.testing.assert_allclose(s.m.geom_size[ids,0],.040)
        np.testing.assert_allclose(abs(np.diff(d.geom_xpos[ids,0])),.07)
        np.testing.assert_allclose(np.linalg.norm(d.body(side+'_tip').xpos-d.body(side+'_base').xpos),.28)
    for name in s.names:
        np.testing.assert_allclose(s.m.geom(name+'_sweep').size[0],.06475)
        np.testing.assert_allclose(s.m.body(name+'_spinning').mass+s.m.body(name+'_motor_mount').mass,.04161)
    centers=s.prop_centers(d)
    np.testing.assert_allclose(centers,[[0,0,1],[.28+.168,0,1]],atol=1e-9)
    straight_span=float(np.linalg.norm(np.diff(d.site_xpos[s.dock_sites],axis=0)))
    assert abs(straight_span-1.176)<1e-9
    minimum=100.;pair=100.;worst=None
    for name in list(PRESETS)+['ring_close']:
        s.shape(name)
        for fraction in np.linspace(0,1,51):
            d.qpos[:]=s.m.qpos0
            d.qpos[s.shape_q]=np.repeat(s.target/2,2,axis=1).ravel()*fraction
            mujoco.mj_forward(s.m,d)
            a,b=clearances(s,d)
            if a<minimum:minimum=a;worst=[name,float(fraction)]
            pair=min(pair,b)
    gap=float(np.linalg.norm(np.diff(d.site_xpos[s.dock_sites],axis=0)))
    assert gap<1e-6
    assert minimum>0 and pair>.02,(minimum,pair,worst)
    # Inspect real dynamic snapshots too, including gravity-induced sag.
    dynamic_min=np.inf;dynamic_pair=np.inf
    for path in [OUT/'open/fused_0_snapshots.npz',OUT/'ring/snapshots.npz']:
        if path.exists():
            for q in np.load(path).values():
                if q.shape!=d.qpos.shape:continue
                d.qpos[:]=q;mujoco.mj_forward(s.m,d)
                a,b=clearances(s,d);dynamic_min=min(dynamic_min,a);dynamic_pair=min(dynamic_pair,b)
    assert dynamic_min>0 and dynamic_pair>.02
    if not np.isfinite(dynamic_min):dynamic_min=dynamic_pair=None
    # The optical-flow measurement must include the relocated sensor lever arm.
    s.nav.R=Rotation.from_euler('xyz',[.15,-.12,.2]);s.nav.p=np.array([.1,.2,1.2])
    s.nav.v=np.array([.2,-.1,.05]);s.nav.raw_gyro=np.array([.1,.2,-.2])
    R=s.nav.R.as_matrix();lever=np.array([0,0,-.205])
    height=(s.nav.p+R@lever)[2]
    depth,flow=s.aiding.ideal(height,R,R.T@s.nav.v+np.cross(s.nav.raw_gyro,lever),s.nav.raw_gyro)
    np.testing.assert_allclose(s.nav.predicted_measurement(),np.r_[flow,depth],atol=1e-12)
    # Allocation must succeed without any access to physical simulation state.
    class Forbidden:
        def __getattribute__(self,name):raise AssertionError('Plant read in controller: '+name)
    truth=s.d;s.d=Forbidden()
    try:s.allocate()
    finally:s.d=truth
    result=dict(passed=True,straight_span_m=straight_span,rotor_centers_straight_m=centers.tolist(),
                ideal_closure_gap_m=gap,minimum_prop_backbone_clearance_m=minimum,
                geometry_worst_case=worst,minimum_prop_pair_clearance_m=pair,
                snapshot_prop_backbone_clearance_m=dynamic_min,snapshot_prop_pair_clearance_m=dynamic_pair,
                relocated_flow_sensor='passed',controller_plant_isolation='passed',
                mouse=verify_mouse_perturb(CompactSnake,'right_tip'),spin=check_spin(OUT))
    (OUT/'geometry_and_physics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':run()
