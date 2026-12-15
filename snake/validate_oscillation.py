import argparse,importlib.util
from pathlib import Path
import validate_centroidal as validation
ROOT=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--before',action='store_true');p.add_argument('--seed',type=int,default=0);p.add_argument('--label',default='priority');a=p.parse_args()
if a.before:
 spec=importlib.util.spec_from_file_location('before_oscillation',ROOT/'history/before_oscillation_fix/compact_simulation.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 observer_spec=importlib.util.spec_from_file_location('before_observer',ROOT/'history/before_oscillation_fix/centroidal.py')
 observer=importlib.util.module_from_spec(observer_spec);observer_spec.loader.exec_module(observer)
 module.CentroidalObserver=observer.CentroidalObserver;validation.CompactSnake=module.CompactSnake
r=validation.run('before' if a.before else a.label,a.seed,175,ROOT/'results_priority')
assert r['passed']
