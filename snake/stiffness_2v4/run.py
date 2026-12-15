"""Quasi-static comparison derived from compact.xml; no flight-model edits.
Run using ../../.venv/bin/python from this directory (or absolute path).
"""
from pathlib import Path
import copy, hashlib, json, csv
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.optimize import root

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'compact.xml'
K_CABLE=3000.0

def extract():
    source=ET.parse(SRC).getroot()
    xml=ET.Element('mujoco',model='fixed_single_segment_2v4')
    ET.SubElement(xml,'compiler',angle='radian')
    ET.SubElement(xml,'option',gravity='0 0 0',jacobian='dense')
    world=ET.SubElement(xml,'worldbody')
    base=copy.deepcopy(source.find(".//body[@name='left_base']"))
    base.set('pos','0 0 0');base.attrib.pop('quat',None)
    for parent in base.iter():
        for child in list(parent):
            if child.tag=='body' and child.get('name')=='left_tip':parent.remove(child)
    for geom in base.iter('geom'):
        geom.set('contype','0');geom.set('conaffinity','0')
    last=base.find(".//body[@name='left_diskbody_6']")
    ET.SubElement(last,'site',name='tip',pos='0 0 -0.035555555555555556',size='.002')
    world.append(base)
    tendons=ET.SubElement(xml,'tendon')
    for axis in ['x','y']:
        for sign in ['plus','minus']:
            tendons.append(copy.deepcopy(source.find(f".//spatial[@name='left_cable_1_{axis}_{sign}']")))
    ET.indent(xml);ET.ElementTree(xml).write(HERE/'single_segment.xml',encoding='unicode')
    return mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))

m=extract();d=mujoco.MjData(m);N=m.nv
assert N==12 and m.ntendon==4
stiff=m.jnt_stiffness.copy()
tip=m.site('tip').id
def kin(q):
    d.qpos[:]=q;mujoco.mj_forward(m,d)
    lengths=d.ten_length.copy();J=d.ten_J.reshape(4,N).copy()
    pos=d.site_xpos[tip].copy()
    jp=np.zeros((3,N));jr=np.zeros((3,N));mujoco.mj_jacSite(m,d,jp,jr,tip)
    center=np.array([d.xpos[m.body(f'left_diskbody_{i}').id].copy() for i in range(1,7)]+[pos])
    return lengths,J,pos,jp,center

ref=kin(np.zeros(N))[0]
def tension(q,control,mode):
    return control if mode=='force_hold' else np.clip(K_CABLE*(kin(q)[0]-control),0,80)
def grad(q,control,mode,F=np.zeros(3)):
    _,J,_,jp,_=kin(q)
    return stiff*q+J.T@tension(q,control,mode)-jp.T@F
def hessian(q,control,mode,h=2e-5):
    eye=np.eye(N)*h
    H=np.column_stack([(grad(q+e,control,mode)-grad(q-e,control,mode))/(2*h) for e in eye])
    return H
def solve(fun,x):
    def jac(z):
        eps=1e-5
        return np.column_stack([(fun(z+e)-fun(z-e))/(2*eps) for e in np.eye(len(z))*eps])
    sol=root(fun,x,jac=jac,tol=1e-10)
    err=float(np.max(np.abs(fun(sol.x))))
    if err>1e-8:raise RuntimeError((sol.message,err))
    return sol.x
def sums(q):return q.reshape(6,2).sum(axis=0)
def baseline(target):
    goal=target.copy()
    def f(z):
        q=z[:N];a,b=z[N:]
        rest=ref-32/K_CABLE-np.array([a,-a,b,-b])
        return np.r_[grad(q,rest,'position_hold'),sums(q)-target]
    z=np.zeros(N+2)
    for fraction in np.linspace(0,1,11):
        target=goal*fraction
        z=solve(f,z)
    q=z[:N]
    rest=ref-32/K_CABLE-np.array([z[N],-z[N],z[N+1],-z[N+1]])
    return q,rest
def four(target,c,q0,T0):
    def f(z):
        q=z[:N];a,b=z[N:]
        T=np.array([c[0]+a,c[0]-a,c[1]+b,c[1]-b])
        return np.r_[grad(q,T,'force_hold'),sums(q)-target]
    z=solve(f,np.r_[q0,(T0[0]-T0[1])/2,(T0[2]-T0[3])/2]);a,b=z[N:]
    return z[:N],np.array([c[0]+a,c[0]-a,c[1]+b,c[1]-b])

rows=[];raw=[];checks=[]
for name,degrees in [('straight',[0,0]),('bend_x',[30,0]),('spatial',[30,20]),('bend_large',[90,0]),('spatial_large',[60,60])]:
    target=np.deg2rad(degrees);qb,rb=baseline(target);Tb=tension(qb,rb,'position_hold')
    baseline_center=kin(qb)[4]
    cbase=[float(Tb[:2].mean()),float(Tb[2:].mean())]
    settings=[('2v4',cbase,qb,Tb)]
    for cx in [8.,16.,32.,48.]:
        for cy in [8.,16.,32.,48.]:
            q,T=four(target,[cx,cy],qb,Tb)
            settings.append(('4v4',[cx,cy],q,T))
    # Identical boundary state must yield identical locked-spool stiffness.
    q4,T4=four(target,cbase,qb,Tb)
    checks.append({'shape':name,'same_input_q_error':float(np.max(abs(q4-qb))),
                   'same_input_T_error':float(np.max(abs(T4-Tb)))})
    for drive,c,q,T in settings:
        _,_,p,jp,center=kin(q)
        drift=float(np.max(np.linalg.norm(center-baseline_center,axis=1))*1000)
        angle_drift=float(np.rad2deg(np.max(abs(q-qb))))
        for mode in ['position_hold','force_hold']:
            control=kin(q)[0]-T/K_CABLE if mode=='position_hold' else T.copy()
            H=hessian(q,control,mode);Hs=(H+H.T)/2
            H2=hessian(q,control,mode,h=1e-5)
            eig=np.linalg.eigvalsh(Hs)
            feasible=bool(T.min()>0 and T.max()<min(80,.55/.008) and np.max(abs(q))<.48)
            stable=bool(eig.min()>1e-7)
            rec=dict(shape=name,drive=drive,mode=mode,cx=c[0],cy=c[1],
                     shape_drift_mm=drift,max_joint_drift_deg=angle_drift,
                     Tmin=float(T.min()),Tmax=float(T.max()),feasible=feasible,
                     stable=stable,min_joint_stiffness=float(eig.min()),
                     shape_kept=bool(drift<=.5 and angle_drift<=.5),
                     hessian_step_relative=float(np.linalg.norm(H-H2)/np.linalg.norm(H)),
                     hessian_asym_relative=float(np.linalg.norm(H-H.T)/np.linalg.norm(H)))
            if feasible and stable:
                C=jp[:2]@np.linalg.solve(Hs,jp[:2].T)
                K=np.linalg.inv(C);values,vectors=np.linalg.eigh(K)
                rec.update(Kxx=float(K[0,0]),Kyy=float(K[1,1]),Kxy=float(K[0,1]),
                           kmin=float(values[0]),kmax=float(values[1]),ratio=float(values[1]/values[0]),
                           principal_deg=None if values[1]/values[0]<1.001 else float(np.rad2deg(np.arctan2(vectors[1,1],vectors[0,1]))%180))
                # Independent nonlinear +/- load equilibria, two load scales.
                errors=[]
                for force in [.02,.01]:
                    measured=np.zeros((2,2))
                    for ax in [0,1]:
                        F=np.eye(3)[ax]*force
                        qp=solve(lambda qq:grad(qq,control,mode,F),q)
                        qm=solve(lambda qq:grad(qq,control,mode,-F),q)
                        measured[:,ax]=(kin(qp)[2][:2]-kin(qm)[2][:2])/(2*force)
                    errors.append(float(np.linalg.norm(measured-C)/np.linalg.norm(C)))
                rec['nonlinear_check_rel_002N']=errors[0];rec['nonlinear_check_rel_001N']=errors[1]
            rows.append(rec);raw.append(dict(**rec,q=q.tolist(),T=T.tolist(),control=control.tolist(),centerline=center.tolist(),H=H.tolist()))

metadata=dict(source=str(SRC),source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
              cable_stiffness=K_CABLE,joint_stiffness=stiff.tolist(),gravity='disabled',
              boundary='fixed base, tip moments and axial displacement unconstrained',
              note='Static equilibrium, ideal locked spool / ideal constant tension. Shape total angles matched; full shape drift audited. Not a motor dynamics simulation. 2v4/force_hold is a reference tension boundary, not a realizable independent-force controller for two differential motors.',checks=checks)
(HERE/'results.json').write_text(json.dumps(dict(metadata=metadata,runs=raw),indent=2))
fields=list(dict.fromkeys(k for row in rows for k in row))
with (HERE/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
print(json.dumps({'checks':checks,'cases':len(rows),'feasible':sum(r['feasible'] for r in rows),'stable':sum(r['stable'] for r in rows),
 'max_nonlinear_error':max(r.get('nonlinear_check_rel_002N',0) for r in rows),
 'max_shape_drift_mm':max(r['shape_drift_mm'] for r in rows)},indent=2))
for name in ['straight','bend_x','spatial','bend_large','spatial_large']:
    for mode in ['position_hold','force_hold']:
        rr=[r for r in rows if r['shape']==name and r['mode']==mode and r['feasible'] and r['stable'] and r['shape_kept']]
        print(name,mode,'shape-kept',len(rr),'Kxx',min(r['Kxx'] for r in rr),max(r['Kxx'] for r in rr),'Kyy',min(r['Kyy'] for r in rr),max(r['Kyy'] for r in rr),'ratio',min(r['ratio'] for r in rr),max(r['ratio'] for r in rr))
