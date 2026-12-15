"""Exercise shared GUI commands on the current physical body-mounted design."""
import json
from pathlib import Path
import numpy as np
from ring_simulation import RingSnake
from run import Commands, PRESETS, RING_DEMO


def verify():
    s=RingSnake('fused',seed=2);commands=Commands(s)
    phases=[('ring_close',30)]+[(name,10) for name in PRESETS if name!='straight']+[('ring_open',10),('ring_close',30)]
    maximum_position=maximum_height=contacts=0
    clearance=100.;events=[];latched_count=0
    for name,duration in phases:
        commands.handle(name)
        if name!='ring_close':
            assert not s.d.eq_active[s.latch_id],name
            assert not s.want_latch,name
        for i in range(round(duration/s.dt)):
            if i==400:commands.handle('push')
            s.step()
            assert np.isfinite(s.d.qpos).all(),name
            maximum_position=max(maximum_position,float(np.linalg.norm(s.d.qpos[:3]-[0,0,1])))
            maximum_height=max(maximum_height,float(abs(s.d.qpos[2]-1)))
            contacts+=s.d.ncon
            centers=s.d.site_xpos[s.sites]+.025*s.d.site_xmat[s.sites].reshape(6,3,3)[:,:,2]
            distances=np.linalg.norm(centers[:,None]-centers[None,:],axis=2)+np.eye(6)*100
            clearance=min(clearance,float(distances.min()-.12446))
        latched=bool(s.d.eq_active[s.latch_id])
        if name=='ring_close':assert latched;latched_count+=1
        events.append(dict(shape=name,time_s=float(s.d.time),latched=latched))
        print(json.dumps(events[-1]),flush=True)
    # Automatic demo routes through the same commands; hold cancels it.
    commands.handle('auto');commands.advance()
    assert commands.auto and s.preset==RING_DEMO[0][0]
    commands.handle('hold');assert not commands.auto and s.preset=='hold'
    report=dict(duration_s=float(s.d.time),max_position_error_m=maximum_position,max_height_error_m=maximum_height,minimum_propeller_clearance_m=clearance,contacts=int(contacts),allocation_failures=s.allocation_failures,latches=latched_count,events=events)
    report['passed']=maximum_position<.35 and maximum_height<.15 and clearance>.025 and contacts==0 and s.allocation_failures==0
    output=Path(__file__).parent/'results_ring'/'unified_controls.json'
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    assert report['passed'],report
    commands.handle('reset');assert s.d.time==0 and not s.d.eq_active[s.latch_id]
    return report

if __name__=='__main__':verify()
