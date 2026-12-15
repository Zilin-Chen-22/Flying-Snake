"""15-state error-state EKF; IMU propagation, raw angular flow/range updates.
Estimator has no access to MuJoCo, simulated truth or configured true biases.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from imu_navigation import ImuNavigation

def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])

class FusedNavigation(ImuNavigation):
    def __init__(self,propulsion,hover_rpm,dt,config):
        super().__init__(propulsion,hover_rpm,dt)
        self.ba=np.zeros(3); self.bg=np.zeros(3)
        self.raw_gyro=np.zeros(3)
        self.P=np.diag(np.r_[[.01**2]*2,.1**2,[.1**2]*3,[np.deg2rad(2)**2]*3,[.03**2]*3,[.002**2]*3])
        self.acc_noise=config['imu_accel_noise_std_m_s2'];self.gyro_noise=config['imu_gyro_noise_std_rad_s']
        self.meas_cov=np.diag([config['flow_noise_std_rad_s']**2+config['imu_gyro_noise_std_rad_s']**2]*2+[config['range_noise_std_m']**2])
        self.flow_sensor_offset=np.array(config.get("flow_sensor_offset_m",[0.,0.,-.085]),dtype=float)
        self.rejected=0;self.corrected=0
    def update(self,gyro,specific_force,command):
        self.raw_gyro=gyro.copy()
        w=gyro-self.bg; f=specific_force-self.ba; R=self.R.as_matrix()
        F=np.zeros((15,15)); F[0:3,3:6]=np.eye(3)
        F[3:6,6:9]=-R@skew(f);F[3:6,9:12]=-R
        F[6:9,6:9]=-skew(w);F[6:9,12:15]=-np.eye(3)
        Phi=np.eye(15)+F*self.dt
        # Sensor std is per-sample (500 Hz), not density. Bias random walks are priors.
        Q=np.diag(np.r_[np.zeros(3),[self.acc_noise**2*self.dt**2]*3,[self.gyro_noise**2*self.dt**2]*3,[1e-7*self.dt]*3,[1e-10*self.dt]*3])
        self.P=Phi@self.P@Phi.T+Q
        super().update(w,f,command)
    def predicted_measurement(self,dx=None):
        dx=np.zeros(15) if dx is None else dx
        p=self.p+dx[:3];v=self.v+dx[3:6]
        R=(self.R*Rotation.from_rotvec(dx[6:9])).as_matrix()
        omega=self.raw_gyro-(self.bg+dx[12:15])
        lever=self.flow_sensor_offset
        depth=(p+R@lever)[2]/R[2,2]
        vb=R.T@v+np.cross(omega,lever)
        return np.array([-vb[0]/depth+omega[1],vb[1]/depth+omega[0],depth])
    def correct(self,flow,slant_range):
        if self.p[2]<.1 or self.R.as_matrix()[2,2]<.5:return
        y=np.r_[flow,slant_range];h=self.predicted_measurement()
        eps=1e-5;H=np.zeros((3,15))
        for i in list(range(9))+list(range(12,15)):
            dx=np.eye(15)[i]*eps
            H[:,i]=(self.predicted_measurement(dx)-self.predicted_measurement(-dx))/(2*eps)
        S=H@self.P@H.T+self.meas_cov
        residual=y-h
        if residual@np.linalg.solve(S,residual)>25:
            self.rejected+=1;return
        K=np.linalg.solve(S,H@self.P).T;dx=K@residual
        J=np.eye(15)-K@H
        self.P=J@self.P@J.T+K@self.meas_cov@K.T
        self.p+=dx[:3];self.v+=dx[3:6]
        self.R=self.R*Rotation.from_rotvec(dx[6:9])
        self.ba+=dx[9:12];self.bg+=dx[12:15]
        self.omega=self.raw_gyro-self.bg
        reset=np.eye(15);reset[6:9,6:9]-=.5*skew(dx[6:9])
        self.P=reset@self.P@reset.T;self.P=(self.P+self.P.T)/2
        self.corrected+=1
