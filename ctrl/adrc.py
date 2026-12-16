# -*- coding: utf-8 -*-
"""Active disturbance rejection controller.

Original author: HJ, https://github.com/zhaohaojie1998
"""


from typing import Union
from dataclasses import dataclass
import numpy as np

if __name__ == '__main__':
    import sys, os
    ctrl_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(ctrl_dir)

from ctrl.common import BaseController, SignalLike, ListLike, NdArray
from ctrl.demo import *

__all__ = ['ADRCConfig', 'ADRC']


@dataclass
class ADRCConfig:
    """ADRC parameters for the tracking differentiator, observer and feedback law.
    
    dt is the controller step; h defaults to dt. r controls tracking speed;
    b0, delta and beta01/beta02/beta03 configure the extended-state observer.
    beta1/beta2 and alpha1/alpha2 configure nonlinear feedback. Parameters
    may be scalars or vectors of length dim.
    """

    dt: float = 0.001
    dim: int = 1
    h: float = None
    r: SignalLike = 100.
    b0: SignalLike = 133.
    delta: SignalLike = 0.015
    eso_beta01: SignalLike = 150.
    eso_beta02: SignalLike = 250.
    eso_beta03: SignalLike = 550.
    nlsef_beta1: SignalLike = 10.
    nlsef_beta2: SignalLike = 0.0009
    nlsef_alpha1: SignalLike = 200/201
    nlsef_alpha2: SignalLike = 201/200
    u_max: SignalLike = float('inf')
    u_min: SignalLike = float('-inf')

    def __post_init__(self):
        if self.h is None:
            self.h = self.dt


class ADRC(BaseController):
    """Active disturbance rejection controller."""

    def __init__(self, cfg: ADRCConfig):
        super().__init__()
        self.name = 'ADRC'
        self.dt = cfg.dt
        self.dim = cfg.dim
        self.r = self._reshape_param(cfg.r, self.dim)
        self.h = self._reshape_param(cfg.h, self.dim)
        self.b0 = self._reshape_param(cfg.b0, self.dim)
        self.delta = self._reshape_param(cfg.delta, self.dim)
        self.beta01 = self._reshape_param(cfg.eso_beta01, self.dim)
        self.beta02 = self._reshape_param(cfg.eso_beta02, self.dim)
        self.beta03 = self._reshape_param(cfg.eso_beta03, self.dim)
        self.beta1 = self._reshape_param(cfg.nlsef_beta1, self.dim)
        self.beta2 = self._reshape_param(cfg.nlsef_beta2, self.dim)
        self.alpha1 = self._reshape_param(cfg.nlsef_alpha1, self.dim)
        self.alpha2 = self._reshape_param(cfg.nlsef_alpha2, self.dim)
        self.u_max = self._reshape_param(cfg.u_max, self.dim)
        self.u_min = self._reshape_param(cfg.u_min, self.dim)
        self.v1 = np.zeros(self.dim)
        self.v2 = np.zeros(self.dim)
        self.z1 = np.zeros(self.dim)
        self.z2 = np.zeros(self.dim)
        self.z3 = np.zeros(self.dim)
        self.u = np.zeros(self.dim)
        self.t = 0

        self.logger.v1 = []
        self.logger.e1 = []
        self.logger.e2 = []
        self.logger.z3 = []

    @staticmethod
    def getConfig():
        return ADRCConfig

    def __call__(self, v, y, *, ctrl_method=1) -> NdArray:
        v = np.array(v)
        y = np.array(y)
        self._TD(v)
        self._ESO(y)
        self.z1 = np.nan_to_num(self.z1)
        self.z2 = np.nan_to_num(self.z2)
        self.z3 = np.nan_to_num(self.z3)
        e1 = self.v1 - self.z1
        e2 = self.v2 - self.z2
        u0 = self._NLSEF(e1, e2, ctrl_method)
        self.u = u0 - self.z3 / self.b0
        self.u = np.clip(self.u, self.u_min, self.u_max)
        self.t += self.dt

        self.logger.t.append(self.t)
        self.logger.u.append(self.u)
        self.logger.y.append(y)
        self.logger.v.append(v)
        self.logger.v1.append(self.v1)
        self.logger.e1.append(self.v1 - self.z1)
        self.logger.e2.append(self.v2 - self.z2)
        self.logger.z3.append(self.z3)
        return self.u


    def _TD(self, v: NdArray):
        fh = self._fhan(self.v1 - v, self.v2, self.r, self.h)
        self.v1 = self.v1 + self.h * self.v2
        self.v2 = self.v2 + self.h * fh


    def _ESO(self, y: NdArray):
        e = self.z1 - y
        fe = self._fal(e, 1/2, self.delta)
        fe1 = self._fal(e, 1/4, self.delta)
        self.z1 = self.z1 + self.h * (self.z2 - self.beta01 * e)
        self.z2 = self.z2 + self.h * (self.z3 - self.beta02 * fe + self.b0 * self.u)
        self.z3 = self.z3 + self.h * (- self.beta03 * fe1)


    def _NLSEF(self, e1: NdArray, e2: NdArray, ctrl_method=1) -> NdArray:
        ctrl_method %= 4
        if ctrl_method == 0:
            u0 = self.beta1 * e1 + self.beta2 * e2
        elif ctrl_method == 1:
            u0 = self.beta1 * self._fal(e1, self.alpha1, self.delta) + self.beta2 * self._fal(e2, self.alpha2, self.delta)
        elif ctrl_method == 2:
            u0 = -self.fhan(e1, e2, self.r, self.h)
        else:
            c = 1.5
            u0 = -self.fhan(e1, c*e2, self.r, self.h)
        return u0


    @staticmethod
    def _fhan(x1: NdArray, x2: NdArray, r: NdArray, h: NdArray) -> NdArray:
        def fsg(x, d):
            return (np.sign(x + d) - np.sign(x - d)) / 2
        d = r * h**2
        a0 = h * x2
        y = x1 + a0
        a1 = np.sqrt(d * (d + 8*abs(y)) + 1e-8)
        a2 = a0 + np.sign(y) * (a1 - d) / 2
        a = (a0 + y) * fsg(y, d) + a2 * (1 - fsg(y, d))
        fh = -r * (a/d) * fsg(y, d) - r * np.sign(a) * (1 - fsg(a, d))
        return fh

    @staticmethod
    def _fal(err: NdArray, alpha: Union[NdArray, float], delta: NdArray) -> NdArray:
        if not isinstance(alpha, NdArray):
            alpha = np.ones_like(err) * alpha
        fa = np.zeros_like(err)
        mask = np.abs(err) <= delta
        fa[mask] = err[mask] / delta[mask]**(alpha[mask] - 1)
        fa[~mask] = np.abs(err[~mask])**alpha[~mask] * np.sign(err[~mask])
        return fa


    def show(self, interference: ListLike = None, *, save=False, show_img=True):
        """Plot the response and compare estimated disturbance with supplied data."""
        super().show(save=save)
        self._figure(fig_name='Tracking Differentiator (TD)', t=self.logger.t,
                     y1=self.logger.v1, y1_label='td',
                     y2=self.logger.v, y2_label='input',
                     xlabel='time', ylabel='response signal', save=save)
        self._figure(fig_name='Error Curve', t=self.logger.t,
                     y1=self.logger.e1, y1_label='error',
                     xlabel='time', ylabel='error signal', save=save)
        self._figure(fig_name='Differential of Error Curve', t=self.logger.t,
                     y1=self.logger.e2, y1_label='differential estimation of error',
                     xlabel='time', ylabel='error differential signal', save=save)
        if interference is not None:
            interference = interference if len(interference) == len(self.logger.t) else None
        self._figure(fig_name='Interference Estimation', t=self.logger.t,
                     y1=self.logger.z3, y1_label='interference estimation',
                     y2=interference, y2_label='real interference',
                     xlabel='time', ylabel='interference signal', save=save)
        if show_img:
            self._show_img()


if __name__ == '__main__':
    with_noise = True
    cfg = ADRCConfig()
    StepDemo(ADRC, cfg, with_noise)
    CosDemo(ADRC, cfg, with_noise)
