# -*- coding: utf-8 -*-
"""Fuzzy PID gain adaptation.

Original author: HJ, https://github.com/zhaohaojie1998
"""


import numpy as np
from skfuzzy import control as f_ctrl
from dataclasses import dataclass

if __name__ == '__main__':
    import sys, os
    ctrl_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(ctrl_dir)

from ctrl.pid import PID, SignalLike
from ctrl.demo import *

__all__ = ['FuzzyPIDConfig', 'FuzzyPID']


@dataclass
class FuzzyPIDConfig:
    """PID settings and fuzzy gain-adjustment limits.
    
    max_Kp_add, max_Ki_add and max_Kd_add bound gain changes. max_err,
    max_err_sum and max_err_diff define the fuzzy input ranges.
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
    max_Kp_add: SignalLike = 1.0
    max_Ki_add: SignalLike = 0.5
    max_Kd_add: SignalLike = 0.5
    max_err: SignalLike = 0.5
    max_err_sum: SignalLike = 0.1
    max_err_diff: SignalLike = 5.0
    Kf: SignalLike = 0.0


class FuzzyPID(PID):
    """PID controller with fuzzy gain adaptation."""

    def __init__(self, cfg: FuzzyPIDConfig):
        super().__init__(cfg)
        self.name = 'FuzzyPID'
        self.max_err = self._reshape_param(cfg.max_err, self.dim)
        self.max_err_sum = self._reshape_param(cfg.max_err_sum, self.dim)
        self.max_err_diff = self._reshape_param(cfg.max_err_diff, self.dim)
        max_Kp_add = self._reshape_param(cfg.max_Kp_add, self.dim)
        max_Ki_add = self._reshape_param(cfg.max_Ki_add, self.dim)
        max_Kd_add = self._reshape_param(cfg.max_Kd_add, self.dim)
        self.Kp_max, self.Kp_min = self.Kp + max_Kp_add, self.Kp - max_Kp_add
        self.Ki_max, self.Ki_min = self.Ki + max_Ki_add, self.Ki - max_Ki_add
        self.Kd_max, self.Kd_min = self.Kd + max_Kd_add, self.Kd - max_Kd_add
        self.fuzzy_sim = [self._make_fuzzy_sim(*params) for params in zip(max_Kp_add, max_Ki_add, max_Kd_add, self.max_err, self.max_err_sum, self.max_err_diff)]

        self.logger.kp = []
        self.logger.ki = []
        self.logger.kd = []

    @staticmethod
    def getConfig():
        return FuzzyPIDConfig


    @staticmethod
    def _make_fuzzy_sim(max_Kp_add=1.0, max_Ki_add=0.5, max_Kd_add=0.5, max_err=0.5, max_err_sum=0.1, max_err_diff=5.0, num=10):
        """Build the fuzzy inference system for one signal dimension."""
        f_error = f_ctrl.Antecedent(np.linspace(-max_err, max_err, num), 'error')
        f_error_sum = f_ctrl.Antecedent(np.linspace(-max_err_sum, max_err_sum, num), 'error_sum')
        f_error_diff = f_ctrl.Antecedent(np.linspace(-max_err_diff, max_err_diff, num), 'error_diff')
        f_Kp_add = f_ctrl.Consequent(np.linspace(-max_Kp_add, max_Kp_add, num), 'Kp_add')
        f_Ki_add = f_ctrl.Consequent(np.linspace(-max_Ki_add, max_Ki_add, num), 'Ki_add')
        f_Kd_add = f_ctrl.Consequent(np.linspace(-max_Kd_add, max_Kd_add, num), 'Kd_add')
        f_error.automf(3, names=['<0', '=0', '>0'])
        f_error_sum.automf(3, names=['<0', '=0', '>0'])
        f_error_diff.automf(3, names=['<0', '=0', '>0'])
        f_Kp_add.automf(3, names=['sub', 'keep', 'add'])
        f_Ki_add.automf(3, names=['sub', 'keep', 'add'])
        f_Kd_add.automf(3, names=['sub', 'keep', 'add'])
        rules = [
            f_ctrl.Rule(f_error['<0'] | f_error['>0'], f_Kp_add['add']),
            f_ctrl.Rule(f_error_diff['=0'], f_Kp_add['sub']),
            f_ctrl.Rule(f_error['=0'], f_Kp_add['keep']),
            f_ctrl.Rule(f_error['>0'] | f_error['<0'], f_Ki_add['add']),
            f_ctrl.Rule(f_error['=0'] | f_error_sum['<0'] | f_error_sum['>0'], f_Ki_add['sub']),
            f_ctrl.Rule(f_error_sum['=0'], f_Ki_add['keep']),
            f_ctrl.Rule((f_error['<0'] & f_error_diff['>0']) | (f_error['>0'] & f_error_diff['<0']), f_Kd_add['add']),
            f_ctrl.Rule((f_error['<0'] & f_error_diff['<0']) | (f_error['>0'] & f_error_diff['>0']), f_Kd_add['sub']),
            f_ctrl.Rule(f_error['=0'] | f_error_diff['=0'], f_Kd_add['keep']),
        ]
        fuzzy_sys = f_ctrl.ControlSystem(rules)
        fuzzy_sim = f_ctrl.ControlSystemSimulation(fuzzy_sys)
        return fuzzy_sim


    def _update_gain(self):
        for i in range(self.dim):
            if abs(self.error[i]) > self.max_err[i] \
            or abs(self.error_sum[i]) > self.max_err_sum[i] \
            or abs(self.error_diff[i]) > self.max_err_diff[i]:
                continue
            self.fuzzy_sim[i].input['error'] = self.error[i]
            self.fuzzy_sim[i].input['error_sum'] = self.error_sum[i]
            self.fuzzy_sim[i].input['error_diff'] = self.error_diff[i]
            self.fuzzy_sim[i].compute()
            self.Kp[i] += np.nan_to_num(self.fuzzy_sim[i].output['Kp_add'])
            self.Ki[i] += np.nan_to_num(self.fuzzy_sim[i].output['Ki_add'])
            self.Kd[i] += np.nan_to_num(self.fuzzy_sim[i].output['Kd_add'])
        self.Kp = np.clip(self.Kp, self.Kp_min, self.Kp_max)
        self.Ki = np.clip(self.Ki, self.Ki_min, self.Ki_max)
        self.Kd = np.clip(self.Kd, self.Kd_min, self.Kd_max)


    def __call__(self, v, y, y_expected = None, *, anti_windup_method=1):
        self._update_gain()
        self.logger.kp.append(self.Kp)
        self.logger.ki.append(self.Ki)
        self.logger.kd.append(self.Kd)
        return super().__call__(v, y, y_expected, anti_windup_method=anti_windup_method)


    def show(self, *, save=False, show_img=True):
        super().show(save=save, show_img=False)
        self._figure(fig_name='Proportional Gain', t=self.logger.t,
                     y1=self.logger.kp, y1_label='Kp',
                     xlabel='time', ylabel='gain', save=save)
        self._figure(fig_name='Integral Gain', t=self.logger.t,
                     y1=self.logger.ki, y1_label='Ki',
                     xlabel='time', ylabel='gain', save=save)
        self._figure(fig_name='Differential Gain', t=self.logger.t,
                     y1=self.logger.kd, y1_label='Kd',
                     xlabel='time', ylabel='gain', save=save)
        if show_img:
            self._show_img()


if __name__ == '__main__':
    with_noise = True
    cfg = FuzzyPIDConfig()
    StepDemo(FuzzyPID, cfg, with_noise)
