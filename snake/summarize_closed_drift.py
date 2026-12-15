import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent;OUT=ROOT/'results_closed_drift'
def metrics(a):
 e=a[:,1:4]-[0,0,1];mask=a[:,0]>170;tail=e[mask];n=a[mask,4:7]-a[mask,1:4]
 return dict(peak_m=float(np.linalg.norm(e,axis=1).max()),rms_m=float(np.sqrt(np.mean(np.sum(e*e,axis=1)))),last5_rms_m=float(np.sqrt(np.mean(np.sum(tail*tail,axis=1)))),last5_mean_m=tail.mean(0).tolist(),last5_std_m=tail.std(0).tolist(),last5_nav_bias_m=n.mean(0).tolist(),last5_nav_rms_m=float(np.sqrt(np.mean(np.sum(n*n,axis=1)))))
r={'comparison':[],'diagnostics':{}}
for seed in [0,1]:
 pair={'seed':seed}
 for label,path in [('before',ROOT/'results_oscillation'/f'implicit_{seed}'),('landmark_only',OUT/f'landmark_{seed}'),('after',OUT/f'vector_{seed}')]:
  a=np.loadtxt(path/'trace.csv',delimiter=',');pair[label]=metrics(a)|json.loads((path/'validation.json').read_text())
 r['comparison'].append(pair)
for name in ['unchanged','truth_nav','truth_shape','fixed_shape_reference','direct_force']:
 path=OUT/(name+'.csv')
 if path.exists():r['diagnostics'][name]=metrics(np.loadtxt(path,delimiter=','))
a=np.loadtxt(OUT/'unchanged.csv',delimiter=',');b=np.loadtxt(ROOT/'results_oscillation/implicit_0/trace.csv',delimiter=',')[16500:17500]
r['checkpoint_reproduction_max_error']=float(np.max(np.abs(a[:,:4]-b[:,:4])))
assert r['checkpoint_reproduction_max_error']<1e-10
r['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['compact_simulation.py','landmark_navigation.py','centroidal.py','gimbal_prediction.py']}
(OUT/'comparison.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
