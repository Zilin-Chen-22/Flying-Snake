import json,hashlib,argparse
from pathlib import Path
import numpy as np
from scipy.signal import periodogram,detrend,butter,sosfiltfilt,hilbert
ROOT=Path(__file__).parent;OUT=ROOT/'results_oscillation'
parser=argparse.ArgumentParser();parser.add_argument('--variant',default='implicit');parser.add_argument('--open-dir',default='open_implicit');args=parser.parse_args()
def band_rms(a,lo=70,hi=85,upper=.8):
 w=a[(a[:,0]>lo)&(a[:,0]<=hi)]
 f,P=periodogram(detrend(w[:,1:3],axis=0),100,axis=0)
 return float(np.sqrt(P[(f>=.2)&(f<=upper)].sum()*(f[1]-f[0])))
def metrics(a,r):
 r=dict(r);e=a[:,1:4]-[0,0,1];tail=a[:,0]>=170
 r['last_5s_rms_m']=float(np.sqrt(np.mean(np.sum(e[tail]**2,axis=1))))
 r['oscillation_band_rms_70_85_m']=band_rms(a)
 r['wide_band_rms_70_85_m']=band_rms(a,upper=2.)
 y=sosfiltfilt(butter(3,[.2,.8],fs=100,btype='bandpass',output='sos'),a[:,2]);env=abs(hilbert(y));sel=(a[:,0]>=70)&(a[:,0]<=85)
 slope=float(np.polyfit(a[sel,0],np.log(np.maximum(env[sel],1e-6)),1)[0]);r['envelope_decay_time_s']=-1/slope
 return r
pairs=[]
for seed in [0,1]:
 paths=[ROOT/'results_centroidal'/f'current_{seed}',OUT/f'{args.variant}_{seed}']
 m=[]
 for p in paths:
  r=json.loads((p/'validation.json').read_text());assert r['passed']
  m.append(metrics(np.loadtxt(p/'trace.csv',delimiter=','),r))
 pairs.append(dict(seed=seed,before=m[0],fixed=m[1]))
ablations=[]
for name in ['unchanged','no_alpha_lever','no_com_accel','no_momentum_bias','no_shape_rate']:
 r=json.loads((OUT/(name+'.json')).read_text());r['band_rms_m']=band_rms(np.loadtxt(OUT/(name+'.csv'),delimiter=','));ablations.append(r)
# Deep-copy branches must reproduce the original seeded prefix exactly.
a=np.loadtxt(OUT/'unchanged.csv',delimiter=',');b=np.loadtxt(ROOT/'results_centroidal/current_0/trace.csv',delimiter=',')[5500:8500]
np.testing.assert_allclose(a[:,:4],b[:,:4],atol=1e-12,rtol=0)
open_report=json.loads((OUT/args.open_dir/'fused_0.json').read_text());assert open_report['passed']
r=dict(comparison=pairs,ablations=ablations,matched_state_reproduction=True,open_regression=open_report,
 physics=json.loads((OUT/'coordinate_checks.json').read_text()),
 source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['compact_simulation.py','centroidal.py','gimbal_prediction.py','build_compact.py','compact_drive.py','compact_estimator.py','../parameters.json']})
r['actuator_checks']={name:json.loads((OUT/name).read_text()) for name in ['motor_prediction_checks.json','tilt_timing_checks.json','gimbal_prediction_checks.json']}
(OUT/'comparison.json').write_text(json.dumps(r,indent=2))
for p in pairs:
 print('seed',p['seed'])
 for key in ['max_position_error_m','rms_position_error_m','last_5s_rms_m','oscillation_band_rms_70_85_m','wide_band_rms_70_85_m','envelope_decay_time_s']:
  print(key,p['before'][key],p['fixed'][key])
print('ablations',[(r['variant'],r['band_rms_m']) for r in ablations])
