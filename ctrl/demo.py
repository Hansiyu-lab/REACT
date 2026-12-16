# -*- coding: utf-8 -*-
"""Controller demonstration plants and reference trajectories.

Original author: HJ, https://github.com/zhaohaojie1998
"""


import numpy as np
from ctrl.common import BaseDRLController, BaseSearchController
from ctrl.utils import TicToc


__all__ = [
    'StepDemo',
    'CosDemo',
]


class PlantModel:
    def __init__(self, dt: float, with_noise=True):
        self.dt = dt
        self.t = 0
        self.x = np.zeros(3, dtype=np.float32)
        self.u = 0
        self.with_noise = with_noise

    def __call__(self, u):
        """Advance the state and return the current observation."""
        x_new = np.zeros_like(self.x)
        if self.with_noise:
            f = -25 * self.x[1] + 33 * np.sin(np.pi*self.t) + 0.01*np.random.randn(1)
            x_new[0] = self.x[0] + self.x[1] * self.dt + 0.001*np.random.randn(1)
            x_new[1] = self.x[1] + self.x[2] * self.dt + 0.001*np.random.randn(1)
            x_new[2] = f + 133 * u
        else:
            f = -25 * self.x[1] + 33 * np.sin(np.pi*self.t)
            x_new[0] = self.x[0] + self.x[1] * self.dt
            x_new[1] = self.x[1] + self.x[2] * self.dt
            x_new[2] = f + 133 * u

        self.x = x_new
        self.u = u
        self.t += self.dt
        return self.y

    @property
    def y(self):
        """Return the observed state component."""
        return self.x[0]


def StepDemo(algo, cfg, with_noise=True):
    dt = cfg.dt
    ctrl = algo(cfg)
    print(ctrl)
    t_list = np.arange(0.0, 10.0, dt)
    v_list = np.sign(np.sin(t_list))
    plant = PlantModel(dt, with_noise)
    y = plant.y
    if isinstance(ctrl, BaseDRLController):
        ctrl.train(plant, len(t_list), 1000)
    with TicToc(CN=False):
        for i in range(len(t_list)):
            v = v_list[i]
            if not isinstance(ctrl, BaseSearchController):
                u = ctrl(v, y)
            else:
                u = ctrl(v, plant)
            y = plant(u)
    ctrl.show(save = False)


def CosDemo(algo, cfg, with_noise=True):
    dt = cfg.dt
    ctrl = algo(cfg)
    print(ctrl)
    t_list = np.arange(0.0, 10.0, dt)
    v_list = np.cos(t_list)
    plant = PlantModel(dt, with_noise)
    y = plant.y
    if isinstance(ctrl, BaseDRLController):
        ctrl.train(plant, len(t_list), 1000)
    with TicToc(CN=False):
        for i in range(len(t_list)):
            v = v_list[i]
            if not isinstance(ctrl, BaseSearchController):
                u = ctrl(v, y)
            else:
                u = ctrl(v, plant)
            y = plant(u)
    ctrl.show(save = False)
