"""Scenario-specific REACT parameters used by the paper experiments.

Each run obtains an independent copy. Internal model_dt, output limits
and per-service congestion targets remain in their implementation modules.
control_period is the wall-clock epoch duration in seconds.
"""
from copy import deepcopy
import math


REACT_CONFIG = {
    "stationary": {
        # GCA parameters
        "alpha": 0.016,
        "beta": 0.00024,
        "bias": 0.3,
        "mu": 0.006,
        "eta1": 1.8,
        "eta2": 2.0,
        # CASC parameters
        "Kp": 0.5,
        "Ki": 0.15,
        "Kd": 0.15,
        "k1": 10,
        "k2": 100,
        "b": 30,
        # Experiment settings shared by methods within this scenario
        "control_period": 180,
        "max_total_pods": 32,
        "weight": [0.6, 0.2, 0.2],
    },
    "non_stationary": {
        # GCA parameters
        "alpha": 0.01,
        "beta": 0.00047,
        "bias": 0.2,
        "mu": 0.005,
        "eta1": 1.3,
        "eta2": 1.5,
        # CASC parameters
        "Kp": 0.05,
        "Ki": 0.05,
        "Kd": 0.01,
        "k1": 150,
        "k2": 50,
        "b": 30,
        # Experiment settings shared by methods within this scenario
        "control_period": 250,
        "max_total_pods": 32,
        "weight": [0.6, 0.2, 0.2],
    },
}


def validate_react_config(config):
    required = set(REACT_CONFIG['stationary'])
    if set(config) != required:
        raise ValueError('REACT config must contain exactly: ' + repr(sorted(required)))
    for key in required - {'weight'}:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('REACT parameter must be finite: ' + key)
    for key in ('control_period', 'max_total_pods'):
        value = config[key]
        if not isinstance(value, int) or value <= 0:
            raise ValueError('REACT parameter must be a positive integer: ' + key)
    if config['max_total_pods'] < 8:
        raise ValueError('REACT capacity must leave one baseline Pod per service')
    if config['k1'] <= 0 or config['k2'] < 0:
        raise ValueError('REACT mapping requires k1 > 0 and k2 >= 0')
    weight = config['weight']
    if (not isinstance(weight, (list, tuple)) or len(weight) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v < 0 for v in weight)
            or not math.isclose(sum(weight), 1.0, rel_tol=0, abs_tol=1e-9)):
        raise ValueError('REACT weight must contain three nonnegative values summing to one')


def get_react_config(scenario):
    """Snapshot parameters so a run or sensitivity edit cannot mutate another run."""
    if scenario not in REACT_CONFIG:
        raise ValueError('Unknown REACT scenario: ' + str(scenario))
    config = deepcopy(REACT_CONFIG[scenario])
    validate_react_config(config)
    return config
