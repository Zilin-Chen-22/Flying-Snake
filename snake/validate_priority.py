import argparse
from pathlib import Path
from validate_centroidal import run
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);a=p.parse_args()
r=run('priority',a.seed,175,Path(__file__).parent/'results_priority');assert r['passed']
