# -*- coding: utf-8 -*-
"""Linear quadratic regulator implementation.

Original author: HJ, https://github.com/zhaohaojie1998
"""


from typing import Union
import pylab as pl
from copy import deepcopy
from dataclasses import dataclass

if __name__ == '__main__':
    import sys, os
    ctrl_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(ctrl_dir)

from ctrl.common import BaseController, SignalLike
from ctrl.demo import *

__all__ = ['LQRConfig', 'LQR']


EyeLike = Union[int, float]


MatLike = Union[list, pl.ndarray]


@dataclass
class LQRConfig:
    """LQR parameters for dx/dt = A x + B u and y = C x.
    
    Q and Qf weight tracking error; R weights control effort. Scalars represent
    scaled identity matrices. C=None uses y=x; x=None initializes a zero state.
    max_iter and err_stop bound the Riccati iteration; tf is the terminal time.
    """

    A: MatLike
    B: MatLike
    C: MatLike = None
    x: SignalLike = None

    dt = 0.001
    tf = pl.inf
    Q: Union[MatLike, EyeLike] = 1e-4
    Qf: Union[MatLike, EyeLike] = 1e-4
    R: Union[MatLike, EyeLike] = 1e4

    Cf = ...
    vf = ...

    max_iter: int = 1000
    err_stop: float = 0.001

    def __post_init__(self):
        self.A = pl.array(self.A)
        self.B = pl.array(self.B)
        if self.C is None:
            self.C = pl.eye(self.A.shape[0])
        self.C = pl.array(self.C)
        if self.x is None:
            self.x = pl.zeros(self.A.shape[0])
        self.x = pl.array(self.x).flatten()
        self.Q = pl.array(self.Q)
        self.Qf = pl.array(self.Qf)
        self.R = pl.array(self.R)
        self.dim = self.C.shape[0]
        self.dim_u = self.B.shape[-1]
        if self.Q.ndim == 0:
            self.Q = self.Q * pl.eye(self.dim)
        if self.Qf.ndim == 0:
            self.Qf = self.Qf * pl.eye(self.dim)
        if self.R.ndim == 0:
            self.R = self.R * pl.eye(self.dim_u)


class LQR(BaseController):
    """Linear quadratic regulator for reference tracking."""

    def __init__(self, cfg: LQRConfig):
        super().__init__()
        self.name = 'LQR'
        self.dt = cfg.dt
        self.tf = cfg.tf
        self.dim = cfg.dim
        self.dim_u = cfg.dim_u

        self.A = cfg.A
        self.B = cfg.B
        self.C = cfg.C
        self.x = cfg.x

        self.Q = cfg.Q
        self.Qf = cfg.Qf
        self.R = cfg.R

        self.max_iter = cfg.max_iter
        self.err_stop = cfg.err_stop

        self.u = pl.zeros(self.dim_u)
        self.t = 0

        if 0:
            raise NotImplementedError("无法求解")

        self.logger.J = []
        self.logger.e = []
        self.logger.pe = []

    @staticmethod
    def getConfig():
        return LQRConfig

    def __call__(
            self,
            v: SignalLike,
            y: SignalLike,
            At: MatLike = None,
            Bt: MatLike = None,
            Ct: MatLike = None,
            Qt: Union[MatLike, EyeLike] = None,
            Rt: Union[MatLike, EyeLike] = None,
        ) -> pl.ndarray:
        """Return a control vector that drives y toward v.
        
        At, Bt, Ct, Qt and Rt optionally supply time-varying model/cost matrices.
        """

        if At is not None:
            self.A = pl.array(At)
        if Bt is not None:
            self.B = pl.array(Bt)
        if Ct is not None:
            self.C = pl.array(Ct)
        if Qt is not None:
            self.Q = pl.array(Qt)
            if self.Q.ndim == 0:
                self.Q = self.Q * pl.eye(self.dim)
        if Rt is not None:
            self.R = pl.array(Rt)
            if self.R.ndim == 0:
                self.R = self.R * pl.eye(self.dim_u)

        x = pl.array(v-y).flatten()


        P = self._solve_riccati(self.A, self.B)

        K = pl.inv(self.R) @ self.B.t @ P

        self.u = -K @ x

        self.logger.t.append(self.t)
        self.logger.u.append(self.u)
        self.logger.y.append(y)
        self.logger.v.append(v)


        self.t += self.dt
        return self.u

    def _solve_riccati(self, A, B):
        P = None
        return P


    def show(self, *, save = False):
        super().show(save=save)

        self._figure(fig_name='Performance Index', t=self.logger.t,
                     y1=self.logger.J, y1_label='J',
                     xlabel='time', ylabel='J(x, u)', save=save)

        pl.show()


