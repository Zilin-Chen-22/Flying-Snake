"""Exercise the actual MuJoCo mouse-force path without opening a window."""
import mujoco
import numpy as np
from simulation import Snake


def verify_mouse_perturb(sim_factory=Snake,selection_body="front_tip"):
    s=sim_factory();baseline=sim_factory()
    scene=mujoco.MjvScene(s.m,maxgeom=1000)
    mujoco.mjv_updateScene(s.m,s.d,mujoco.MjvOption(),None,
                          mujoco.MjvCamera(),mujoco.mjtCatBit.mjCAT_ALL,scene)
    pert=mujoco.MjvPerturb();pert.select=s.m.body('frame').id
    mujoco.mjv_initPerturb(s.m,s.d,scene,pert)
    pert.active=mujoco.mjtPertBit.mjPERT_TRANSLATE
    # MuJoCo 3.13 uses the selected point reference for translation forces.
    pert.refselpos[0]+=.005
    mujoco.mjv_applyPerturbForce(s.m,s.d,pert)
    initial_force=s.d.xfrc_applied[pert.select].copy()
    assert initial_force[0]>.01
    s.push()
    captured=[];step=mujoco.mj_step
    def record_step(m,d):
        captured.append(d.xfrc_applied.copy())
        step(m,d)
    mujoco.mj_step=record_step
    try:s.step(perturb=pert)
    finally:mujoco.mj_step=step
    assert len(captured)==5
    np.testing.assert_allclose(captured[0][pert.select],initial_force+s.push_wrench)
    assert all(f[pert.select,0]>.1 for f in captured)
    baseline.push();baseline.step()
    velocity_effect=float(s.d.qvel[0]-baseline.d.qvel[0])
    assert velocity_effect>1e-4
    # Switching selection must clear forces on the previous body.
    s.push_until=0;previous=pert.select
    pert.select=s.m.body(selection_body).id
    mujoco.mjv_initPerturb(s.m,s.d,scene,pert)
    pert.refselpos[1]+=.005
    s.step(perturb=pert)
    assert np.linalg.norm(s.d.xfrc_applied[pert.select])>.001
    assert np.all(s.d.xfrc_applied[previous]==0)
    # Releasing the mouse leaves no stale applied wrench.
    pert.active=0;pert.active2=0;s.step(perturb=pert)
    assert np.all(s.d.xfrc_applied==0)
    s.step();assert np.all(s.d.xfrc_applied==0)
    return dict(mouse_force='passed',substeps=5,button_superposition='passed',
                selection_switch='passed',release='passed',
                initial_mouse_force_N=float(initial_force[0]),velocity_effect_m_s=velocity_effect)

if __name__=='__main__':
    import json
    print(json.dumps(verify_mouse_perturb(),indent=2))
