"""Regression for the default compact spool servo, in simulation seconds."""
import numpy as np
from compact_simulation import CompactSnake
from compare_spools import cycle

def trial(seed=0):
    s=CompactSnake(seed=seed)
    assert len(s.drive.q)==6 and len(s.drive.tendon)==12 and len(s.servos)==4
    assert s.info['spool_servo']['model']=='STS3046' and s.info['vector_servo']['model']=='STS3032'
    assert np.isclose(s.mass,1.40062)
    assert s.drive.gear==s.drive.gain==1.
    assert np.isclose(s.drive.radius,.012)
    for name in s.info['spools']:
        assert np.isclose(s.m.geom(name+'_drum').size[0],s.drive.radius)
    span=3*s.info['segment_length_m']+4*s.info['station_half_length_m']
    result=cycle(s,seed)
    assert result['elapsed_s']==31 and not result['contacts'] and not result['allocation_failures']
    assert 0<result['close_s']<6 and 0<result['open_99_s']<6
    assert not s.d.eq_active[s.latch_id] and result['end_span_m']>.99*span
    assert result['open_peak_xy_m']<.05
    assert result['peak_position_m']<.1 and result['peak_height_m']<.15
    assert result['peak_torque_Nm']<=s.info['spool_servo']['rated_Nm']+5e-6
    assert result['peak_speed_rad_s']<s.drive.free_speed

if __name__=='__main__':trial()
