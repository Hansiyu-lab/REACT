# -*- coding: utf-8 -*-
"""Positional and incremental PID controllers.

Original author: HJ, https://github.com/zhaohaojie1998
"""


from dataclasses import dataclass
import numpy as np


if __name__ == '__main__':
    import sys, os
    ctrl_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(ctrl_dir)

from ctrl.common import BaseController, SignalLike, NdArray
from ctrl.demo import *

__all__ = ['PIDConfig', 'PID', 'IncrementPID']


@dataclass
class PIDConfig:
    """PID gains, internal time step, output bounds and anti-windup settings.
    
    Kp, Ki and Kd are proportional, integral and derivative gains; Kf is an
    optional feed-forward gain. Parameters may be scalars or vectors of length
    dim. ins_max_err limits the errors accumulated by the integrator. REACT
    selects conditional integration through anti_windup_method=2.
    """
    dt: float = 0.01
    dim: int = 1
    Kp: SignalLike = 5
    Ki: SignalLike = 0.0
    Kd: SignalLike = 0.1
    u_max: SignalLike = float('inf')
    u_min: SignalLike = float('-inf')
    Kaw: SignalLike = 0.2
    ins_max_err: SignalLike = float('inf')
    Kf: SignalLike = 0.0


class PID(BaseController):
    """Positional PID controller with persistent integral and derivative history."""

    def __init__(self, cfg: PIDConfig):
        super().__init__()
        self.name = 'PID'
        self.dt = cfg.dt
        self.dim = cfg.dim
        self.Kp = self._reshape_param(cfg.Kp, self.dim)
        self.Ki = self._reshape_param(cfg.Ki, self.dim)
        self.Kd = self._reshape_param(cfg.Kd, self.dim)
        self.Kaw = self._reshape_param(cfg.Kaw, self.dim) / (self.Kd + 1e-8)
        self.Kf = self._reshape_param(cfg.Kf, self.dim)
        self.u_max = self._reshape_param(cfg.u_max, self.dim)
        self.u_min = self._reshape_param(cfg.u_min, self.dim)
        self.ins_max_err = self._reshape_param(cfg.ins_max_err, self.dim)
        self.u = np.zeros(self.dim)
        self.error = np.zeros(self.dim)
        self.last_error = np.zeros(self.dim)
        self.error_diff = np.zeros(self.dim)
        self.error_sum = np.zeros(self.dim)
        self.anti_error = np.zeros(self.dim)
        self.t = 0

        self.logger.e = []
        self.logger.d = []
        self.logger.i = []

    @staticmethod
    def getConfig():
        return PIDConfig

    def _update_pid_error(self, v, y):
        self.error = (np.array(v) - y).flatten()
        self.error_diff = (self.error - self.last_error) / self.dt
        self.error_sum += self.error * self.dt


    def __call__(self, v, y, y_expected = None, *, anti_windup_method=1) -> NdArray:
        # REACT uses conditional integration (mode 2); other modes retain their behavior.
        if anti_windup_method == 2:
            return self._call_conditional(v, y, y_expected)
        self._update_pid_error(v, y)
        integration = self._Anti_Windup(anti_windup_method)
        self.u = self.Kp * self.error + integration + self.Kd * self.error_diff
        if y_expected is not None:
            self.u += self.Kf * (np.array(y_expected) - y)
        self.u = np.clip(self.u, self.u_min, self.u_max)
        self.t += self.dt
        self.last_error[:] = self.error

        self.logger.t.append(self.t)
        self.logger.u.append(self.u)
        self.logger.y.append(y)
        self.logger.v.append(v)
        self.logger.e.append(self.error)
        self.logger.d.append(self.error_diff)
        self.logger.i.append(self.error_sum)
        return self.u

    def _call_conditional(self, v, y, y_expected=None):
        """Vector-safe conditional integration using the *unclipped* proposal."""
        v = np.asarray(v, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
        if v.size != self.dim or y.size != self.dim:
            raise ValueError("PID input dimension mismatch")
        if not np.all(np.isfinite(v)) or not np.all(np.isfinite(y)):
            raise ValueError("PID inputs must be finite")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("PID dt must be positive and finite")
        error = v - y
        derivative = (error - self.last_error) / self.dt
        increment = np.where(np.abs(error) <= self.ins_max_err, error * self.dt, 0.0)
        integral = self.anti_error + increment
        proportional_derivative = self.Kp * error + self.Kd * derivative
        if y_expected is not None:
            expected = np.asarray(y_expected, dtype=float).reshape(-1)
            if expected.size != self.dim or not np.all(np.isfinite(expected)):
                raise ValueError("PID feed-forward dimension/value mismatch")
            proportional_derivative += self.Kf * (expected - y)
        raw_output = proportional_derivative + self.Ki * integral
        blocked = ((raw_output > self.u_max) & (self.Ki * increment > 0)) | (
            (raw_output < self.u_min) & (self.Ki * increment < 0))
        integral = np.where(blocked, self.anti_error, integral)
        self.error = error
        self.error_diff = derivative
        self.anti_error = integral.copy()
        self.error_sum = integral.copy()
        self.u = np.clip(proportional_derivative + self.Ki * integral,
                         self.u_min, self.u_max)
        self.last_error = error.copy()
        self.t += self.dt
        for name, value in [('t', self.t), ('u', self.u), ('y', y), ('v', v),
                            ('e', error), ('d', derivative), ('i', integral)]:
            getattr(self.logger, name).append(value.copy() if hasattr(value, 'copy') else value)
        return self.u.copy()


    def _Anti_Windup(self, method = 1):
        """Compute the integral contribution for the legacy anti-windup modes."""
        method = method % 2
        remove = np.ones(self.dim)
        mask = np.abs(self.error) > self.ins_max_err
        remove[mask] = 0
        if method == 0:
            gamma = np.ones(self.dim)
            mask1 = self.u > self.u_max and self.error >= 0
            mask2 = self.u < self.u_min and self.error <= 0
            gamma[mask1] = 0
            gamma[mask2] = 0
            self.anti_error += remove * gamma * self.error * self.dt
        else:
            antiWindupError = np.clip(self.u, self.u_min, self.u_max) - self.u
            self.anti_error += self.error * self.dt + self.Kaw * antiWindupError
        integration = remove * self.Ki * self.anti_error
        return integration


    def show(self, *, save=False, show_img=True):
        super().show(save=save)
        self._figure(fig_name='Error Curve', t=self.logger.t,
                     y1=self.logger.e, y1_label='error',
                     xlabel='time', ylabel='error signal', save=save)
        self._figure(fig_name='Differential of Error Curve', t=self.logger.t,
                     y1=self.logger.d, y1_label='differential of error',
                     xlabel='time', ylabel='error differential signal', save=save)
        self._figure(fig_name='Integration of Error Curve', t=self.logger.t,
                     y1=self.logger.i, y1_label='integration of error',
                     xlabel='time', ylabel='error integration signal', save=save)
        if show_img:
            self._show_img()


class IncrementPID(PID):
    """Incremental PID controller."""

    def __init__(self, cfg: PIDConfig):
        super().__init__(cfg)
        self.name = 'IncrementPID'
        self.last_last_error = np.zeros(self.dim)

    def __call__(self, v, y, *, anti_windup_method=0):
        self._update_pid_error(v, y)
        self.anti_error = np.zeros(self.dim)
        integration = self._Anti_Windup(anti_windup_method)
        u0 = self.Kp * (self.error - self.last_error) + integration + self.Kd * (self.error - 2*self.last_error + self.last_last_error) / self.dt
        self.u += u0
        self.t += self.dt
        self.last_last_error[:] = self.last_error
        self.last_error[:] = self.error

        self.logger.t.append(self.t)
        self.logger.u.append(self.u)
        self.logger.y.append(y)
        self.logger.v.append(v)
        self.logger.e.append(self.error)
        self.logger.d.append(self.error_diff)
        self.logger.i.append(self.error_sum)
        return self.u


if __name__ == '__main__':
    with_noise = True
    cfg = PIDConfig()
    StepDemo(PID, cfg, with_noise)
    CosDemo(IncrementPID, cfg, with_noise)
