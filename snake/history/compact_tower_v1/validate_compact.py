"""Physical hover and morph regression for the two biaxial rotors."""
import json
from pathlib import Path
import numpy as np
from compact_simulation import CompactSnake,PRESETS
OUT=Path(__file__).parent/'results_compact'
def trial(mode='fused',seed=0,seconds=150):
 s=CompactSnake(mode,seed);rows=[];snapshots={};phases=['straight']+list(PRESETS)[1:]+['straight'];contacts=0;min_gap=100.;max_torque=0
 for i in range(round(seconds/s.dt)):
  if i%1000==0:
   s.shape(phases[min(i//1000,len(phases)-1)]);print(mode,seed,round(s.d.time,1),s.preset,flush=True)
  if i%2000==1500:s.push()
  s.step();p=s.d.qpos[:3];centers=s.d.site_xpos[s.sites]+.025*s.d.site_xmat[s.sites].reshape(2,3,3)[:,:,2]
  min_gap=min(min_gap,float(np.linalg.norm(centers[0]-centers[1])-.12446));max_torque=max(max_torque,float(abs(s.drive.motor_torque).max()))
  rows.append(np.r_[s.d.time,p,s.nav.p,s.rpm,s.tilt_command,s.drive.tension])
  if i%1000==999:snapshots[str(i//1000)]=s.d.qpos.copy()
  if s.d.ncon or not np.isfinite(p).all():contacts+=1;break
 a=np.array(rows);errors=np.linalg.norm(a[:,1:4]-[0,0,1],axis=1)
 report=dict(mode=mode,seed=seed,duration=float(s.d.time),mass_kg=s.mass,max_position_error_m=float(errors.max()),final_position_error_m=float(errors[-1]),max_height_error_m=float(abs(a[:,3]-1).max()),minimum_propeller_clearance_m=min_gap,max_spool_torque_Nm=max_torque,allocation_failures=s.allocation_failures,contacts=contacts)
 report['passed']=bool(report['duration']>=seconds-.01 and errors.max()<.4 and report['max_height_error_m']<.15 and min_gap>.02 and contacts==0 and s.allocation_failures==0)
 OUT.mkdir(exist_ok=True);np.savetxt(OUT/f'{mode}_{seed}.csv',a,delimiter=',');np.savez(OUT/f'{mode}_{seed}_snapshots.npz',**snapshots);(OUT/f'{mode}_{seed}.json').write_text(json.dumps(report,indent=2));print(report,flush=True);return report

def validate():
 runs=[trial('fused',i) for i in range(2)];(OUT/'validation.json').write_text(json.dumps(runs,indent=2));assert all(r['passed'] for r in runs)
if __name__=='__main__':validate()
