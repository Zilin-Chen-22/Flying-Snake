"""Compare centroidal momentum balance against full inverse dynamics."""
import json
from pathlib import Path
import mujoco
import numpy as np
from centroidal import composite_inertia
ROOT=Path(__file__).parent

def quantities(m,q,v):
    d=mujoco.MjData(m);d.qpos[:]=q;d.qvel[:]=v
    mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
    c,I=composite_inertia(m,d)
    return c,I,d.subtree_angmom[1].copy(),d.subtree_linvel[1].copy()

def run():
    m=mujoco.MjModel.from_xml_path(str(ROOT/'compact.xml'));m.opt.gravity[:]=0
    rng=np.random.default_rng(81);errors=[]
    for _ in range(5):
        q=m.qpos0.copy();q[:3]=0;q[7:]=rng.uniform(-.12,.12,m.nq-7)
        v=rng.normal(0,.15,m.nv);v[:6]=0
        for name,sgn in [('rotor_a',-1),('rotor_b',1)]:v[m.joint(name+'_spin').dofadr[0]]=sgn*1800
        c,I,h,cv=quantities(m,q,v)
        eps=1e-5;qp=q.copy();qm=q.copy()
        mujoco.mj_integratePos(m,qp,v,eps);mujoco.mj_integratePos(m,qm,v,-eps)
        cp,Ip,hp,vp=quantities(m,qp,v);cm,Im,hm,vm=quantities(m,qm,v)
        Idot=(Ip-Im)/(2*eps);hdot=(hp-hm)/(2*eps);cacc=(vp-vm)/(2*eps)
        w=rng.normal(0,.2,3);alpha=rng.normal(0,.3,3)
        predicted_tau=I@alpha+Idot@w+hdot+np.cross(w,I@w+h)
        predicted_force=m.body_mass.sum()*(np.cross(alpha,c)+np.cross(w,np.cross(w,c))+2*np.cross(w,cv)+cacc)
        d=mujoco.MjData(m);d.qpos[:]=q;d.qvel[:]=v;d.qvel[3:6]=w
        mujoco.mj_forward(m,d);d.qacc[:]=0;d.qacc[3:6]=alpha
        required=np.zeros(m.nv);mujoco.mj_rne(m,d,1,required)
        actual_tau=required[3:6]-np.cross(c,required[:3])
        err=float(max(np.max(abs(predicted_tau-actual_tau)),np.max(abs(predicted_force-required[:3]))))
        errors.append(err);assert err<1e-6,(predicted_tau,actual_tau,predicted_force,required[:3],err)
    # Axial acceleration term used inside thrust allocation has the same sign
    # and magnitude as the base wrench required by full inverse dynamics.
    d=mujoco.MjData(m);d.qpos[:]=q;d.qvel[:]=0;mujoco.mj_forward(m,d);d.qacc[:]=0
    predicted_spin=np.zeros(3)
    for name,acceleration in [('rotor_a',-250.),('rotor_b',180.)]:
        d.qacc[m.joint(name+'_spin').dofadr[0]]=acceleration
        sid=m.site(name+'_thrust').id
        predicted_spin+=json.loads((ROOT/'rotor_dynamics.json').read_text())['spin_inertia_kg_m2']*acceleration*d.site_xmat[sid].reshape(3,3)[:,2]
    required=np.zeros(m.nv);mujoco.mj_rne(m,d,1,required)
    spin_error=float(np.max(abs(required[3:6]-np.cross(d.subtree_com[1],required[:3])-predicted_spin)))
    assert spin_error<1e-10
    # Feedback tilt must actually move COM/inertia in the estimator model.
    q=m.qpos0.copy();v=np.zeros(m.nv);c0,I0,_,_=quantities(m,q,v)
    q[m.joint('rotor_a_pitch').qposadr[0]]=.4
    c1,I1,_,_=quantities(m,q,v)
    assert np.linalg.norm(c1-c0)>1e-5 and np.linalg.norm(I1-I0)>1e-5
    r=dict(passed=True,inverse_dynamics_max_error=max(errors),spin_acceleration_torque_error=spin_error,tilt_com_change_m=float(np.linalg.norm(c1-c0)),tilt_inertia_change=float(np.linalg.norm(I1-I0)))
    out=ROOT/'results_centroidal';out.mkdir(exist_ok=True);(out/'physics_checks.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':run()
