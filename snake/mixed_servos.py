"""Compare horizontal tracking during a 6+4 close, hold, open and hover cycle."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, json
import numpy as np
from build_compact import build
from compact_simulation import CompactSnake

def trial(mm=12,voltage=6,seed=0,rate=.12,mirror=True,baseline=False,release=18,push=False):
    with TemporaryDirectory() as tmp:
        s=CompactSnake(seed=seed,baseline=baseline,model_builder=lambda:build(output=Path(tmp),spool_radius=mm/1000,
                         voltage=voltage,mirror=mirror))
    s.morph_rate=rate
    assert (len(s.drive.q),len(s.drive.tendon),len(s.servos))==(6,12,4)
    latch=opened=None
    held=False
    peak=np.zeros(6)
    xy=[];height=[]
    span=3*s.info['segment_length_m']+4*s.info['station_half_length_m']
    for i in range((release+12)*100):
        if i==200:s.shape('ring_close')
        if i==release*100:
            held=bool(s.d.eq_active[s.latch_id])
            s.shape('ring_open')
        if push and i==(release+2)*100:s.push()
        s.step()
        gap=np.linalg.norm(np.diff(s.d.site_xpos[s.dock_sites],axis=0))
        if s.d.eq_active[s.latch_id] and latch is None:latch=round(s.d.time-2,2)
        if i>=release*100 and gap>=.99*span and opened is None:opened=round(s.d.time-release,2)
        peak=np.maximum(peak,[max(abs(s.d.qvel[s.tilt_v])),max(abs(s.d.actuator_force[s.servos])),
            max(abs(s.d.qvel[s.drive.v])),max(abs(s.drive.motor_torque)),
            max(s.drive.tension),max(abs(s.d.qpos[s.drive.q]))/(2*np.pi)])
        xy.append(np.linalg.norm(s.d.qpos[:2]))
        height.append(abs(s.d.qpos[2]-1))
        if s.d.ncon or xy[-1]>.6 or not np.isfinite(s.d.qpos).all():break
    names=['vector_speed_rad_s','vector_torque_Nm','spool_speed_rad_s',
           'spool_torque_Nm','tension_N','abs_turns']
    post=np.array(xy[release*100:])
    report=dict(seed=seed,baseline=baseline,release=release,push=push,mass_kg=s.mass,seconds=round(s.d.time,2),
                close_s=latch,held_to_release=held,open_99_s=opened,final_span_m=gap,
                peak_xy_m=max(xy),peak_height_m=max(height),end_xy_m=xy[-1],
                open_peak_xy_m=max(post,default=None),open_rms_xy_m=float(np.sqrt(np.mean(post**2))) if len(post) else None,
                last_2s_peak_xy_m=max(xy[-200:]),peaks=dict(zip(names,peak.tolist())),
                allocation_failures=int(s.allocation_failures),contacts=int(s.d.ncon))
    print(json.dumps(report),flush=True)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mm',type=float,default=12)
    parser.add_argument('--voltage',type=float,choices=[6,7.4],default=6)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--rate',type=float,default=.12)
    parser.add_argument('--release',type=int,default=18)
    parser.add_argument('--mirror',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--push',action='store_true')
    parser.add_argument('--baseline',action='store_true')
    trial(**vars(parser.parse_args()))
