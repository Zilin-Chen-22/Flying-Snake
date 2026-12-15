import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from landmark_navigation import project,skew,MARKERS
p=np.array([.12,-.04,1.1]);R=Rotation.from_rotvec([.12,-.15,.23]).as_matrix();offset=np.array([0,0,-.085]);worst=0.
for point in MARKERS:
 b=R.T@(point-p);c=b-offset
 J=np.array([[-1/c[2],0,c[0]/c[2]**2],[0,1/c[2],-c[1]/c[2]**2]])
 H=np.column_stack([-J@R.T,J@skew(b)])
 numeric=np.zeros((2,6))
 for i in range(6):
  d=np.eye(6)[i]*1e-6
  plus=project(p+d[:3],R@Rotation.from_rotvec(d[3:]).as_matrix(),offset,point)[0]
  minus=project(p-d[:3],R@Rotation.from_rotvec(-d[3:]).as_matrix(),offset,point)[0]
  numeric[:,i]=(plus-minus)/2e-6
 worst=max(worst,float(np.max(np.abs(H-numeric))))
 # Using the camera world position must equal lever-arm projection from the body.
 assert np.allclose(project(p,R,offset,point)[0],project(p+R@offset,R,np.zeros(3),point)[0])
assert worst<1e-8
r={'passed':True,'projection_jacobian_max_error':worst};Path(__file__).with_name('results_closed_drift').joinpath('sensor_checks.json').write_text(json.dumps(r,indent=2));print(r)
