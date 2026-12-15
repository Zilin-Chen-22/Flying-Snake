"""Equal-load direct-drive spool comparison. Radii in mm, times in simulation seconds."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from build_compact import build
from compact_simulation import CompactSnake

def trial(mm,seed=0):
    with TemporaryDirectory() as tmp:
        def variant():
            return build(output=Path(tmp),spool_radius=mm*.001)
        s=CompactSnake(seed=seed,model_builder=variant)
    return cycle(s,seed)

def cycle(s,seed):
    drive=s.drive
    mm=drive.radius*1000
    assert drive.gear==drive.gain==1.
    span=3*s.info['segment_length_m']+4*s.info['station_half_length_m']
    peak=np.zeros(6)
    latch=opened=None
    sat=0
    open_peak=0.
    for i in range(3100):
        if i==200:s.shape('ring_close')
        if i==1800:
            if not s.d.eq_active[s.latch_id]:break
            s.shape('ring_open')
        s.step()
        gap=np.linalg.norm(np.diff(s.d.site_xpos[s.dock_sites],axis=0))
        if latch is None and s.d.eq_active[s.latch_id]:
            latch=round(s.d.time-2,2)
            print(mm,seed,'latched',latch,flush=True)
        if i>=1800 and gap>=.99*span and opened is None:
            opened=round(s.d.time-18,2)
        if i>=1800:open_peak=max(open_peak,float(np.linalg.norm(s.d.qpos[:2])))
        sat+=int(max(abs(drive.motor_torque))>=drive.torque_limit-1e-7)
        peak=np.maximum(peak,[np.linalg.norm(s.d.qpos[:3]-[0,0,1]),abs(s.d.qpos[2]-1),
                      max(abs(drive.motor_torque)),max(abs(s.d.qvel[drive.v])),max(drive.tension),
                      max(abs(s.d.qpos[drive.q]))/(2*np.pi)])
        if s.d.ncon or not np.isfinite(peak).all() or peak[0]>.5:break
    metrics=['peak_position_m','peak_height_m','peak_torque_Nm','peak_speed_rad_s','peak_tension_N','turns']
    result=dict(open_peak_xy_m=open_peak,radius_mm=mm,seed=seed,elapsed_s=round(s.d.time,2),close_s=latch,
                open_99_s=opened,end_span_m=round(gap,5),rated_limit_samples=sat,
                allocation_failures=s.allocation_failures,contacts=s.d.ncon,
                **dict(zip(metrics,peak.round(5).tolist())))
    print(result,flush=True)
    return result
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('radii',nargs='*',type=float,default=[6,8,10,12])
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(trial,args.radii,[args.seed]*len(args.radii)))
