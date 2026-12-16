# -*- coding: utf-8 -*-
"""Timing, reproducibility and controller utility functions.

Original author: HJ, https://github.com/zhaohaojie1998
"""

import time
import random
import os, sys
import platform
import numpy as np
from functools import wraps
from datetime import datetime


def get_str_time(mode=0):
    """Format the current time: compact for mode 0, readable for mode 1,
    or a timestamp with the host name for other modes.
    """
    if mode == 0:
        return datetime.now().strftime("%Y%m%d-%H%M%S")
    elif mode == 1:
        return datetime.now().strftime("%Y-%m-%d %H-%M-%S")
    return datetime.now().strftime("%b%d_%H-%M-%S_") + platform.node()


def tic():
    """Start a shared wall-clock timer."""
    if 'global_tic_time' not in globals():
        global global_tic_time
        global_tic_time = []
    global_tic_time.append(time.time())

def toc(name='', *, CN=True, digit=6):
    """Report elapsed time from the shared timer."""
    if 'global_tic_time' not in globals() or not global_tic_time:
        print('未设置tic' if CN else 'tic not set')
        return
    name = name+' ' if (name and not CN) else name
    if CN:
        print('%s历时 %f 秒。' % (name, round(time.time() - global_tic_time.pop(), digit)))
    else:
        print('%sElapsed time is %f seconds.' % (name, round(time.time() - global_tic_time.pop(), digit)))


def run_time_wraps(func=None, /, *, name='', CN=True, digit=6):
    """Decorate a function to report its execution time."""
    name = name+' ' if (name and not CN) else name

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            res = func(*args, **kwargs)
            stop_time = time.time()
            if CN:
                print('%s历时 %f 秒。' %(name, round(stop_time - start_time, digit)))
            else:
                print('%sElapsed time is %f seconds.' %(name, round(stop_time - start_time, digit)))
            return res
        return wrapper

    if func is None:
        return decorator
    else:
        return decorator(func)


class TicToc:
    """Wall-clock timer usable as a context manager, decorator or tic/toc utility."""

    def __init__(self, func=None, /, *, name='', CN=True, digit=6):
        self.func = func
        self.name = name+' ' if (name and not CN) else name
        self.CN = CN
        self.digit = digit
        self.__tic_time = []

    def __enter__(self):
        self.tic
    def __exit__(self, type, value, traceback):
        self.toc

    def __call__(self, *args, **kwargs):
        if self.func is None:
            func = args[0]
            @wraps(func)
            def wrapper(*params, **kw_params):
                self.tic
                res = func(*params, **kw_params)
                self.toc
                return res
            return wrapper
        else:
            self.tic
            res = self.func(*args, **kwargs)
            self.toc
            return res

    @property
    def tic(self):
        self.__tic_time.append(time.time())

    @property
    def toc(self) -> float:
        if not self.__tic_time:
            print('未设置tic' if self.CN else 'tic not set')
            return
        elapsed = time.time() - self.__tic_time.pop()
        if self.CN: print(f'{self.name}历时 {round(elapsed, self.digit)} 秒。')
        else: print(f'{self.name}Elapsed time is {round(elapsed, self.digit)} seconds.')
        return elapsed


def setup_seed(seed=None):
    """Set PyTorch, CUDA, NumPy and Python random seeds.
    
    Calling this optional helper requires PyTorch; main.py seeds its own RNGs.
    """
    if seed is None: return
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False
    finally:
        np.random.seed(seed)
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)


class IOStream:
    def __init__(self, file):
        self.file = file

    def __lshift__(self, other):
        self.file.write(str(other))
        return self

cout = IOStream(sys.stdout)

cerr = IOStream(sys.stderr)

endl = '\n'


__all__ = [
    'get_str_time',
    'tic',
    'toc',
    'TicToc',
    'run_time_wraps',
    'setup_seed',
    'cout',
    'cerr',
    'endl',
]


if __name__ == '__main__':

    with TicToc(name='测试1'):
        cout << '你干嘛~~~ 哈哈~ 唉哟~ ' << endl

    @TicToc(name='测试2')
    def test_func():
        cerr << '哇, 贞德士泥鸭' << endl

    test_func()
