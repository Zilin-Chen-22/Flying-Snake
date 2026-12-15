import json
from pathlib import Path
import numpy as np
import mujoco
from compact_simulation import CompactSnake
from run import Commands
OUT=Path(__file__).parent/'results_compact_ring'
def run(seed=0,outdir=None):
 out=OUT if outdir is None else Path(outdir)
 s=CompactSnake(seed=seed);c=Commands(s);maxp=maxz=0.;minclear=100.;events=[];last=False;rows=[];snap={}
 for i in range(17500):
  if i in [500,11500]:c.handle('ring_close')
  if i==6500:c.handle('ring_open')
  if i in [5500,9000,16500]:c.handle('push')
  s.step();latched=bool(s.d.eq_active[s.latch_id])
  if latched!=last:events.append([s.d.time,latched]);print('latch',events[-1],flush=True)
  last=latched;gap=float(np.linalg.norm(np.diff(s.d.site_xpos[s.dock_sites],axis=0)))
  maxp=max(maxp,float(np.linalg.norm(s.d.qpos[:3]-[0,0,1])));maxz=max(maxz,float(abs(s.d.qpos[2]-1)))
  centers=s.d.site_xpos[s.sites]+.025*s.d.site_xmat[s.sites].reshape(2,3,3)[:,:,2]
  minclear=min(minclear,float(np.linalg.norm(centers[0]-centers[1])-.12446))
  rows.append(np.r_[s.d.time,s.d.qpos[:3],gap,int(latched),s.rpm])
  if i in [6000,11000,17000]:snap[str(i)]=s.d.qpos.copy()
  if i%1000==0:print(round(s.d.time,1),gap,maxp,flush=True)
  if s.d.ncon:break
 r=dict(duration=s.d.time,mass=s.mass,max_position_error=maxp,max_height_error=maxz,min_propeller_clearance=minclear,latch_events=events,final_gap=gap,allocation_failures=s.allocation_failures,contacts=s.d.ncon)
 r['passed']=bool(s.d.time>174.99 and sum(e[1] for e in events)==2 and last and gap<.003 and maxp<.5 and maxz<.2 and minclear>.02 and not s.d.ncon and s.allocation_failures==0)
 out.mkdir(parents=True,exist_ok=True);np.savez(out/'snapshots.npz',**snap);np.savetxt(out/'trace.csv',rows,delimiter=',');(out/'validation.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
 assert r['passed']
if __name__=='__main__':run()
