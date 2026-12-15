"""Monotone nonnegative least-squares fit to supplied static thrust data."""
from pathlib import Path
import csv
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import nnls, brentq
ROOT=Path(__file__).resolve().parent

class Propulsion:
    def __init__(self, config):
        self.config=config
        with (ROOT/'reference/thrust_data.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['model']==config['motor_model']]
        if not rows: raise ValueError('Unknown motor_model')
        self.rpm_data=np.array([float(r['rpm']) for r in rows])
        self.thrust_data=np.array([float(r['thrust_g'])*9.81/1000 for r in rows])
        self.max_rpm=float(max(self.rpm_data))
        # s=rpm/10000; nonnegative coefficients enforce monotonicity and T(0)=0.
        s=self.rpm_data/10000
        self.coeff=nnls(np.column_stack([s**2,s**3,s**4]),self.thrust_data)[0]
        self.curve=None
        if config.get('thrust_curve')=='pchip':
            # Interpolate in squared speed and enforce zero static thrust at rest.
            self.curve=PchipInterpolator(np.r_[0,self.rpm_data**2],np.r_[0,self.thrust_data])
            self.derivative=self.curve.derivative()
        self.tau=float(config['motor_time_constant_s'])
        self.kq=float(config['reaction_kq_Nm_per_rad_s_squared'])
        if self.tau<=0 or self.kq<0: raise ValueError('Invalid propulsion parameters')
    def thrust(self,rpm):
        rpm=np.clip(np.asarray(rpm),0,self.max_rpm)
        if self.curve is not None:return self.curve(rpm**2)
        s=rpm/10000
        return sum(c*s**p for c,p in zip(self.coeff,[2,3,4]))
    def thrust_slope(self,rpm):
        if self.curve is not None:return float(2*rpm*self.derivative(rpm**2))
        return sum(p*c*(rpm/10000)**(p-1) for c,p in zip(self.coeff,[2,3,4]))/10000
    def torque(self,rpm):
        return self.kq*(np.asarray(rpm)*2*np.pi/60)**2
    def rpm_for_thrust(self,T):
        return brentq(lambda rpm:float(self.thrust(rpm))-T,0,self.max_rpm)
    def advance(self,rpm,target,dt):
        return target+(rpm-target)*np.exp(-dt/self.tau)
    def report(self):
        residual=self.thrust(self.rpm_data)-self.thrust_data
        report=dict(model=self.config['motor_model'],formula='T[N] = c2*s^2+c3*s^3+c4*s^4; s=rpm/10000',coefficients=self.coeff.tolist(),rpm_max=self.max_rpm,rmse_N=float(np.sqrt(np.mean(residual**2))),max_abs_error_N=float(max(abs(residual))),fitted_max_thrust_N=float(self.thrust(self.max_rpm)),kq=self.kq)
        if self.curve is not None:
            report.update(formula='PCHIP of thrust vs squared RPM, including origin',coefficients=None)
        return report
