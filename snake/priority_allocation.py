"""Two-stage constrained allocation; never execute an unchecked solver iterate."""
import numpy as np
from scipy.optimize import minimize

def allocate_priority(residual_jac,previous,nominal,limit,tan,solver=minimize):
 primary=np.array([2,3,4,5])
 def project(x):
  f=np.nan_to_num(np.asarray(x).reshape(2,3),nan=0.,posinf=0.,neginf=0.).copy()
  f[:,2]=np.clip(f[:,2],.05,limit)
  f[:,:2]*=np.minimum(1,tan*f[:,2]/np.maximum(np.linalg.norm(f[:,:2],axis=1),1e-12))[:,None]
  f*=np.minimum(1,limit/np.maximum(np.linalg.norm(f,axis=1),1e-12))[:,None]
  # Radial clipping can reduce z below the lower bound only at minimum thrust.
  f[:,2]=np.maximum(.05,f[:,2]);return f.ravel()
 def limits(x):
  f=x.reshape(2,3)
  return np.r_[limit**2-np.sum(f*f,axis=1),tan**2*f[:,2]**2-np.sum(f[:,:2]**2,axis=1)]
 def feasible(x):
  return x is not None and np.all(np.isfinite(x)) and np.min(np.asarray(x).reshape(2,3)[:,2])>=.05-1e-8 and np.min(limits(x))>=-1e-7
 def first(x):
  r,j=residual_jac(x);r=r[primary];j=j[primary];return .5*r@r,j.T@r
 def second(x):
  r,j=residual_jac(x);return .5*r@r,j.T@r
 candidates=[project(nominal)]
 if previous is not None:candidates.append(project(previous))
 seed=min(candidates,key=lambda x:first(x)[0]);fallback=0
 bounds=[(-limit,limit),(-limit,limit),(.05,limit)]*2
 constraints=[{'type':'ineq','fun':limits}]
 try:sol=solver(first,seed,jac=True,method='SLSQP',bounds=bounds,constraints=constraints,options={'ftol':1e-9,'maxiter':80})
 except (ValueError,FloatingPointError):sol=None
 if sol is not None and sol.success and feasible(sol.x) and first(sol.x)[0]<=first(seed)[0]+1e-8:
  safe=sol.x.copy()
 else:
  fallback+=1;safe=seed.copy()
  # Independent bounded descent fallback, using this cycle's dynamics and goal.
  # A stale command is only a seed, never accepted solely because it is old.
  for _ in range(12):
   value,grad=first(safe);step=1/max(1.,np.linalg.norm(grad))
   for _ in range(16):
    trial=project(safe-step*grad)
    if first(trial)[0]<value: safe=trial;break
    step*=.5
   else:break
 target=residual_jac(safe)[0][primary].copy()
 def preserve(x):return residual_jac(x)[0][primary]-target
 def preserve_jac(x):return residual_jac(x)[1][primary]
 try:sol=solver(second,safe,jac=True,method='SLSQP',bounds=bounds,constraints=constraints+[{'type':'eq','fun':preserve,'jac':preserve_jac}],options={'ftol':1e-8,'maxiter':80})
 except (ValueError,FloatingPointError):sol=None
 if sol is not None and sol.success and feasible(sol.x) and np.max(np.abs(preserve(sol.x)))<=1e-5 and second(sol.x)[0]<=second(safe)[0]+1e-7:
  result=sol.x.copy()
 else:result=safe;fallback+=1
 return result,dict(fallbacks=fallback,primary_cost=float(first(result)[0]),primary_target=target.tolist(),feasible=bool(feasible(result)))
