"""Geometric ring sizing from the existing three-section trunk lengths."""
import numpy as np
from scipy.optimize import least_squares
COUNTS=np.array([4,6,6])

def design_ring(lengths):
    L=np.array(lengths);group=np.array([L[:4].mean(),L[4:10].mean(),L[10:].mean()])
    def points(v):
        radius,yaw=v;q=2*np.arcsin(group/(2*radius));angles=yaw+np.cumsum(np.repeat(q,COUNTS))
        pts=np.vstack([[.07,0],np.array([.07,0])+np.cumsum(L[:,None]*np.c_[np.cos(angles),np.sin(angles)],axis=0)])
        return pts,angles,q
    def residual(v):
        r,yaw=v;pts,ang,q=points(v);cy=np.sqrt(r*r-.07**2)
        return np.r_[(np.linalg.norm(pts-[0,cy],axis=1)-r),10*pts[-1,0]]
    sol=least_squares(residual,[.227,.23],bounds=([.21,.05],[.26,.5]),xtol=1e-13,ftol=1e-13,gtol=1e-13)
    r,yaw=sol.x;pts,angles,q=points(sol.x);cy=np.sqrt(r*r-.07**2)
    ideal=np.array([r*np.sin(2*np.pi/3),cy-r*np.cos(2*np.pi/3)])
    candidates=[]
    for i in range(16):
        v=pts[i+1]-pts[i];f=np.clip((ideal-pts[i])@v/(v@v),0,1)
        candidates.append((np.linalg.norm(pts[i]+f*v-ideal),i,f))
    _,i,f=min(candidates)
    point=pts[i]+f*(pts[i+1]-pts[i]);angle=np.arctan2(point[0],cy-point[1])
    return dict(radius_m=float(r),center_y_m=float(cy),base_yaw_rad=float(yaw),
                section_angles_rad=(q*COUNTS).tolist(),station_disk=i+1,
                station_offset_m=float(f*L[i]),station_mount_yaw_rad=float(angle-angles[i]),
                station_angle_deg=float(np.rad2deg(angle)),centerline_radial_error_m=float(abs(np.linalg.norm(pts-[0,cy],axis=1)-r).max()),
                endpoint_gap_m=float(abs(2*pts[-1,0])),rotor_half_spacing_m=.10,rotor_outset_m=0.,
                centerline_points=pts.tolist())
if __name__=='__main__':
    import json
    from build_snake import build
    print(json.dumps(design_ring(build()['lengths']),indent=2))
