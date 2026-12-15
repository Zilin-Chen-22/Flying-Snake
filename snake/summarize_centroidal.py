"""Build a report from completed trials; never infer success from a log prefix."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent;OUT=ROOT/'results_centroidal'
def run(current='current',open_dir='current_open'):
    comparison=[]
    for seed in [0,1]:
        old=json.loads((OUT/f'baseline_{seed}'/'validation.json').read_text())
        new=json.loads((OUT/f'{current}_{seed}'/'validation.json').read_text())
        assert old['passed'] and new['passed']
        a=np.loadtxt(OUT/f'{current}_{seed}'/'trace.csv',delimiter=',')
        b=np.loadtxt(OUT/f'baseline_{seed}'/'trace.csv',delimiter=',')
        result=dict(seed=seed,baseline=old,current=new,
            peak_reduction_percent=100*(1-new['max_position_error_m']/old['max_position_error_m']),
            rms_reduction_percent=100*(1-new['rms_position_error_m']/old['rms_position_error_m']))
        # Separate the post-disturbance tail from the whole-run RMS.
        for name,data in [('baseline',b),('current',a)]:
            tail=data[data[:,0]>=170,1:4]-[0,0,1]
            result[name]['last_5s_rms_m']=float(np.sqrt(np.mean(np.sum(tail*tail,axis=1))))
        comparison.append(result)
    open_result=json.loads((OUT/open_dir/'fused_0.json').read_text());assert open_result['passed']
    checks={key:json.loads((OUT/file).read_text()) for key,file in [('physics','physics_checks.json'),('allocation','allocation_checks.json'),('interfaces','interfaces.json')]}
    assert checks['physics']['passed'] and checks['allocation']['passed']
    files=['compact_simulation.py','centroidal.py','compact_estimator.py','compact_drive.py','build_compact.py','rotor_dynamics.json','../parameters.json']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    result=dict(date='2026-11-12',comparison=comparison,open_regression=open_result,checks=checks,source_sha256=hashes)
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(comparison,indent=2))
if __name__=='__main__':run()
