"""Matched 175 s trials with frozen controller or landmark aiding."""
import argparse,types
from pathlib import Path
import validate_centroidal as validation
ROOT=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--variant',default='landmark',choices=['landmark','baseline','vector']);a=p.parse_args()
source=(ROOT/'history/before_closed_drift/compact_simulation.py').read_text()
if a.variant!='baseline':
 source=source.replace('from fused_navigation import FusedNavigation','from landmark_navigation import LandmarkNavigation as FusedNavigation, LandmarkSensor')
 source=source.replace('self.aiding=AidingSensors(self.config,seed+900)','self.aiding=AidingSensors(self.config,seed+900)\n        self.landmarks=LandmarkSensor(self.config["flow_sensor_offset_m"],seed)')
 source=source.replace('if measurement is not None:self.nav.correct(*measurement)','if measurement is not None:self.nav.correct(*measurement)\n                self.nav.correct_landmarks(self.landmarks.sample(self.m,self.d))')
if a.variant=='vector':source=source.replace('Fb=normal*max(1.,Fworld@(R@normal))','Fb=R.T@Fworld')
module=types.ModuleType('closed_trial');module.__file__=str(ROOT/'compact_simulation.py');exec(compile(source,module.__file__,'exec'),module.__dict__)
validation.CompactSnake=module.CompactSnake
r=validation.run(a.variant,a.seed,175,ROOT/'results_closed_drift');assert r['passed']
