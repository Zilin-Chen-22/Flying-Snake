"""Test current-endpoint differentiation, phase, and noisy encoder behavior."""
import json
from pathlib import Path
import numpy as np
from compact_simulation import CompactSnake
ROOT=Path(__file__).parent;s=CompactSnake();o=s.centroidal;dt=s.dt
weights=o.tilt_derivative_weights[o.tilt_window];times=np.arange(1-o.tilt_window,1)*dt
assert abs(weights@(.3+.4*times+.5*2*times**2)-.4)<1e-10
freq=.37;t=np.arange(6000)*dt;angle=.2*np.sin(2*np.pi*freq*t);truth=.2*2*np.pi*freq*np.cos(2*np.pi*freq*t)
filtered=0.;old=[];new=[];rng=np.random.default_rng(55);noisy=angle+rng.normal(0,.0005,len(angle))
for i in range(len(t)):
 if i:filtered+=(1-np.exp(-dt/.08))*((angle[i]-angle[i-1])/dt-filtered)
 old.append(filtered)
 new.append(weights@angle[i+1-o.tilt_window:i+1] if i>=o.tilt_window-1 else 0)
sel=t>10;basis=np.column_stack([np.cos(2*np.pi*freq*t[sel]),np.sin(2*np.pi*freq*t[sel])])
def phase(values):
 c=np.linalg.lstsq(basis,np.array(values)[sel],rcond=None)[0];return float(np.rad2deg(np.arctan2(-c[1],c[0])))
noise_std=float(np.std([weights@(noisy[i+1-o.tilt_window:i+1]-angle[i+1-o.tilt_window:i+1]) for i in range(o.tilt_window-1,len(t))]))
r=dict(passed=True,frequency_Hz=freq,old_derivative_phase_deg=phase(old),aligned_derivative_phase_deg=phase(new),window_s=.08,encoder_noise_std_rad=.0005,velocity_noise_std_rad_s=noise_std)
assert abs(r['aligned_derivative_phase_deg'])<1 and abs(r['old_derivative_phase_deg'])>8
(ROOT/'results_oscillation/tilt_timing_checks.json').write_text(json.dumps(r,indent=2));print(r)
