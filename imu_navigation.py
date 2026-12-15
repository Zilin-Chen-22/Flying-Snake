"""Only six-axis samples + command history. No MuJoCo object or truth input."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import expm

class ImuNavigation:
    def __init__(self, propulsion, hover_rpm, dt=.002):
        self.prop=propulsion
        self.hover_rpm=hover_rpm
        self.dt=dt
        # Declared launch conditions, not values read from the simulated state.
        self.p=np.array([0.,0.,1.]); self.v=np.zeros(3)
        self.R=Rotation.identity(); self.omega=np.zeros(3)
        self.rpm=np.full(2,hover_rpm)
        self.joints=np.zeros((2,2))  # angle, rate: open-loop actuator prediction
        inertia=2.28e-5+2e-5
        M=np.array([[0,1,0],[-1.5/inertia,-.027/inertia,1.5/inertia],[0,0,0]])
        self.servo_transition=expm(M*dt)
    def update(self,gyro,specific_force,command):
        # Gyro in rad/s, accelerometer specific force in body frame.
        # No in-flight gravity correction: acceleration is not assumed to be gravity.
        midpoint=self.R*Rotation.from_rotvec(gyro*self.dt*.5)
        acceleration=midpoint.apply(specific_force)+np.array([0,0,-9.81])
        self.p+=self.v*self.dt+.5*acceleration*self.dt**2
        self.v+=acceleration*self.dt
        self.R=self.R*Rotation.from_rotvec(gyro*self.dt)
        self.omega=gyro.copy()
        self.rpm=self.prop.advance(self.rpm,command[:2]*10000,self.dt)
        for i in range(2):
            self.joints[i]=(self.servo_transition@np.r_[self.joints[i],command[2+i]])[:2]
    def state(self):
        return np.r_[self.p-[0,0,1],self.R.as_rotvec(),self.joints[:,0],self.v,self.omega,self.joints[:,1],(self.rpm-self.hover_rpm)/10000]
