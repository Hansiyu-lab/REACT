# -*- coding: utf-8 -*-
"""Controller base classes and plotting support.

Original author: HJ, https://github.com/zhaohaojie1998
"""


from typing import Union, Callable
from abc import ABC, abstractmethod
from pathlib import Path
import pylab as pl
from ctrl.utils import get_str_time


ListLike = Union[list, pl.ndarray]


SignalLike = Union[float, list, pl.ndarray]


NdArray = pl.ndarray


class Logger:
    pass


class BaseController(ABC):
    def __init__(self):
        self.name = 'Controller'
        self.dt = 0.001
        self.dim = 1

        self.logger = Logger()
        self.logger.t = []
        self.logger.u = []
        self.logger.y = []
        self.logger.v = []

        self.save_dir = Path('figure', self.name)


    def __str__(self):
        return self.name +' Controller'


    @staticmethod
    def getConfig():
        """Return the controller configuration dataclass."""
        pass


    @staticmethod
    def _reshape_param(param: Union[float, list[float], NdArray], dim: int) -> NdArray:
        """float | array_like -> ndarray (dim, )"""
        param = pl.array(param).flatten()
        if len(param) != dim:
            assert len(param) == 1, "param为float或dim维的ArrayLike"
            return param.repeat(dim)
        return param


    @abstractmethod
    def __call__(self, v: SignalLike, y: SignalLike) -> pl.ndarray:
        """Return a control vector u that drives observed y toward reference v.
        
        Scalar and vector inputs are supported; the result is always a vector.
        """
        raise NotImplementedError


    def show(self, *, save=False, show_img=False):
        """Plot logged responses and control signals; optionally save or display them."""
        pl.mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        pl.mpl.rcParams['axes.unicode_minus'] = False
        pl.mpl.rcParams['figure.figsize'] =  [10, 8]
        pl.mpl.rcParams['font.size'] = 20
        pl.mpl.rcParams['xtick.labelsize'] = 20
        pl.mpl.rcParams['ytick.labelsize'] = 20
        pl.mpl.rcParams['axes.labelsize'] = 20
        pl.mpl.rcParams['axes.titlesize'] = 20
        pl.mpl.rcParams['lines.linewidth'] = 1.5
        pl.mpl.rcParams['lines.markeredgewidth'] = 1
        pl.mpl.rcParams['lines.markersize'] = 6
        pl.close('all')
        self._figure(fig_name='Response Curve', t=self.logger.t,
                     y1=self.logger.y, y1_label='Real Signal',
                     y2=self.logger.v, y2_label='Input Signal',
                     xlabel='time', ylabel='response signal', save=save)
        self._figure(fig_name='Control Law', t=self.logger.t,
                     y1=self.logger.u, y1_label='Control Signal',
                     xlabel='time', ylabel='control signal', save=save)
        self._figure3D(save=save)

        if show_img:
            pl.show()


    @staticmethod
    def _show_img():
        pl.show()


    def _figure(
            self,
            fig_name: str,
            t: ListLike,
            y1: ListLike,
            y1_label: str,
            y2: ListLike = None,
            y2_label: str = None,
            xlabel: str = 'time',
            ylabel: str = 'signal',
            save: bool = False
        ):
        """Plot one or two signal series against time."""
        def get_label(label):
            if self.dim != 1:
                lb = [label+' {}'.format(i+1) for i in range(self.dim)]
            else:
                lb = label
            return lb
        lb1 = get_label(y1_label)
        lb2 = get_label(y2_label) if y2_label is not None else y2_label

        pl.figure(f"{self.name} {fig_name}", (10,8))
        pl.clf()
        pl.plot(t, y1, label=lb1)
        if y2 is not None:
            pl.plot(t, y2, label=lb2, linestyle='-.')
        pl.xlabel(xlabel, fontsize = 20)
        pl.ylabel(ylabel, fontsize = 20)
        pl.xticks(fontsize = 20)
        pl.yticks(fontsize = 20)
        pl.grid()
        pl.legend(loc='best', fontsize = 20).set_draggable(True)
        pl.title(f"{self.name} {fig_name}", fontsize = 20)
        if save:
            path = self.save_dir / f"{self.name}  {fig_name} {get_str_time()}.png"
            pl.savefig(path)


    def _figure3D(self, fig_name='轨迹跟踪控制', save=False):
        """Plot reference and measured trajectories when the signal dimension is three."""
        if self.dim != 3:
            return
        v = pl.array(self.logger.v)
        y = pl.array(self.logger.y)
        x1 = v[:,0]; y1 = v[:,1]; z1 = v[:,2]
        x2 = y[:,0]; y2 = y[:,1]; z2 = y[:,2]

        fig = pl.figure(f"{self.name} {fig_name}", (10,8))
        pl.clf()
        ax = fig.add_subplot(projection='3d')
        ax.grid()
        ax.axis('auto')
        ax.set_aspect('auto')
        ax.plot(x1,y1,z1,'r',label='Ideal Trajectory')
        ax.plot(x2,y2,z2,'b',label='Real Trajectory')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.legend(loc='best').set_draggable(True)
        pl.title(f"{self.name} {fig_name}")
        if save:
            path = path = self.save_dir / f"{self.name}  {fig_name} {get_str_time()}.png"
            pl.savefig(path)


class BaseSearchController(BaseController):
    """Base interface for controllers that search over plant responses."""

    def __init__(self):
        super().__init__()
        self.name = 'DRL Controller'

    @abstractmethod
    def __call__(self, v: SignalLike, plant: Callable[[pl.ndarray], SignalLike]) -> pl.ndarray:
        """Search for a control vector using reference v and the callable plant."""
        raise NotImplementedError


class BaseDRLController(BaseController):
    """Base interface for reinforcement-learning controllers."""

    def __init__(self):
        super().__init__()
        self.name = 'DRL Controller'
        self.model_dir = Path('networks', self.name)

    @abstractmethod
    def train(self, plant: Callable[[SignalLike], SignalLike], max_time_step: int, max_epoch: int):
        """Train the controller against a plant before evaluation."""

        raise NotImplementedError

    def _env_reset(self):
        raise NotImplementedError

    def _env_step(self):
        raise NotImplementedError
