"""Method selection and persistent controller state; no workload or epoch loops."""
import math
from copy import deepcopy

import algorithm
from react_config import get_react_config, validate_react_config
from pema_baseline import PEMAController
from experiment_support import (SERVICES, SERVICE_MAX_ACTUAL, INITIAL_ACTUAL,
                                AVERAGE_WEIGHTS, validate_extra,
                                validate_unbounded_extra, cap_hpa_demand)

STATIC_METHODS = (
    'propsla', 'average', 'capped_cpu_hpa', 'uncapped_cpu_hpa', 'pema',
    'react', 'react_wo_AC', 'AC_with_average', 'AC_with_propsla',
)
DYNAMIC_METHODS = (
    "average",
    "capped_cpu_hpa",
    "propsla",
    "pema",
    "react",
    "react_wo_AC",
    "uncapped_cpu_hpa",
    "gca_average",
    "gca_propsla",
)

class CappedCPUHPA:
    """CPU-ratio baseline, NOT a native Kubernetes HPA controller.

    One service aggregates its cloud+edge Ready Pod CPU/request ratios.
    Complete fresh metrics are mandatory. A 300s downscale recommendation
    window and 10% deadband are applied before global budget projection.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = {s: [] for s in SERVICES}

    def _recommend(self, actual, utilization, now):
        if set(actual) != set(SERVICES) or set(utilization) != set(SERVICES):
            raise ValueError('Incomplete HPA CPU observations')
        raw, stabilized = {}, {}
        for s in SERVICES:
            u = utilization[s]
            if not math.isfinite(u) or u < 0 or actual[s] < 1:
                raise ValueError('Invalid CPU utilization')
            ratio = u / self.cfg.cpu_target
            raw[s] = actual[s] if abs(ratio-1) <= self.cfg.cpu_tolerance else max(1, math.ceil(actual[s]*ratio))
            history = [(t, n) for t, n in self.history[s] if now-t <= self.cfg.downscale_window]
            history.append((now, raw[s]))
            self.history[s] = history
            stabilized[s] = max(n for _, n in history) if raw[s] < actual[s] else raw[s]
        return raw, stabilized

    def decide(self, actual, utilization, now):
        raw, stabilized = self._recommend(actual, utilization, now)
        extra = cap_hpa_demand(stabilized, self.cfg.extra_budget)
        return extra, {'cpu_utilization_cpu_request_fraction': utilization,
                       'raw_actual_demand': raw, 'stabilized_actual_demand': stabilized,
                       'budgeted_extra': extra, 'controller': 'capped_cpu_hpa_edge_first'}

class UnboundedCPUHPA(CappedCPUHPA):
    """The same service-level CPU HPA, with only the global budget removed."""
    def decide(self, actual, utilization, now):
        raw, stabilized = self._recommend(actual, utilization, now)
        limited_actual = {
            service: min(stabilized[service], SERVICE_MAX_ACTUAL[service])
            for service in SERVICES
        }
        extra = validate_unbounded_extra({
            service: limited_actual[service] - 1 for service in SERVICES
        })
        return extra, {
            'cpu_utilization_cpu_request_fraction': utilization,
            'raw_actual_demand': raw,
            'stabilized_actual_demand': stabilized,
            'per_service_limited_actual_demand': limited_actual,
            'unbounded_extra': extra,
            'global_pod_cap': None,
            'controller': 'uncapped_cpu_hpa_edge_first',
        }

class StaticMethod:
    def __init__(self, name, weight, cfg, config=None):
        self.name, self.weight, self.cfg = name, weight, cfg
        self.config = deepcopy(config) if config is not None else get_react_config('stationary')
        validate_react_config(self.config)
        self.pid_state, self.last_blocking = {}, None
        self.previous_total = sum(INITIAL_ACTUAL.values())
        hpa_class = UnboundedCPUHPA if name == 'uncapped_cpu_hpa' else CappedCPUHPA
        self.hpa = hpa_class(cfg)
        self.pema = PEMAController(SERVICES, INITIAL_ACTUAL, dynamic=False)

    def decide(self, q, av, tail, actual, cpu, now, pema_ratio=None):
        budget = self.cfg.extra_budget
        delta = sum(actual.values()) - self.previous_total
        self.previous_total = sum(actual.values())
        diagnostics = {}
        if self.name == 'propsla':
            extra = algorithm.prop_schedule_sla2(q, av, tail, self.weight, budget)
        elif self.name == 'average':
            extra = algorithm.average_static_allocation(AVERAGE_WEIGHTS, budget)
        elif self.name == 'uncapped_cpu_hpa':
            return self.hpa.decide(actual, cpu, now)
        elif self.name == 'capped_cpu_hpa':
            extra, diagnostics = self.hpa.decide(actual, cpu, now)
        elif self.name == 'pema':
            if pema_ratio is None:
                raise ValueError('PEMA requires p95/SLO feedback')
            extra, diagnostics = self.pema.decide(actual, cpu, pema_ratio)
        elif self.name == 'react':
            extra, self.last_blocking = algorithm.react_schedule_v3(
                q, av, tail, self.weight, self.cfg.rate, 0, budget, actual, delta,
                self.last_blocking, pid_state=self.pid_state, config=self.config)
            diagnostics = self.pid_state['diagnostics']
        elif self.name == 'react_wo_AC':
            extra = algorithm.react_schedule_v3_wo_AC(q, av, tail, self.weight, budget, actual,
                                                   pid_state=self.pid_state, config=self.config)
            diagnostics = self.pid_state['diagnostics']
        else:
            function = getattr(algorithm, 'react_schedule_v3_'+self.name)
            extra, self.last_blocking = function(q, av, tail, self.weight, self.cfg.rate,
                                                0, budget, delta, self.last_blocking,
                                                gca_state=self.pid_state, config=self.config)
            diagnostics = self.pid_state["diagnostics"]
        return validate_extra(extra, budget), diagnostics

class DynamicMethod:
    def __init__(self, name, weights, cfg, config=None):
        if name not in DYNAMIC_METHODS:
            raise ValueError("Unified dynamic protocol supports only " + repr(DYNAMIC_METHODS))
        self.name = name
        self.weight = weights["react"]
        self.queueflower_weight = weights["propsla"]
        self.cfg = cfg
        self.config = deepcopy(config) if config is not None else get_react_config('non_stationary')
        validate_react_config(self.config)
        self.pid_state = {}
        self.gca_state = {}
        self.last_blocking = None
        self.last_rate = None
        self.previous_total = sum(INITIAL_ACTUAL.values())
        self.hpa = CappedCPUHPA(cfg)
        self.uncapped_cpu_hpa = UnboundedCPUHPA(cfg)
        self.pema = PEMAController(SERVICES, INITIAL_ACTUAL, dynamic=True)

    def decide(self, queues, average_excess, tail_excess, actual, cpu, now, rate,
               pema_ratio=None):
        budget = self.cfg.extra_budget
        delta_pods = sum(actual.values()) - self.previous_total
        delta_rate = 0 if self.last_rate is None else rate - self.last_rate
        self.previous_total = sum(actual.values())
        self.last_rate = rate
        diagnostics = {"target_qps": rate, "delta_qps": delta_rate}
        if self.name == "uncapped_cpu_hpa":
            extra, hpa_diagnostics = self.uncapped_cpu_hpa.decide(actual, cpu, now)
            diagnostics.update(hpa_diagnostics)
        elif self.name == "propsla":
            extra = algorithm.prop_schedule_sla2(
                queues, average_excess, tail_excess, self.queueflower_weight, budget
            )
        elif self.name == "average":
            extra = algorithm.average_static_allocation(AVERAGE_WEIGHTS, budget)
        elif self.name == "capped_cpu_hpa":
            extra, hpa_diagnostics = self.hpa.decide(actual, cpu, now)
            diagnostics.update(hpa_diagnostics)
        elif self.name == "pema":
            if pema_ratio is None:
                raise ValueError("PEMA requires p95/SLO feedback")
            extra, pema_diagnostics = self.pema.decide(
                actual, cpu, pema_ratio, rate=rate
            )
            diagnostics.update(pema_diagnostics)
        elif self.name == "react_wo_AC":
            extra = algorithm.react_schedule_v3_wo_AC(
                queues, average_excess, tail_excess, self.weight,
                budget, actual, pid_state=self.pid_state, config=self.config)
            diagnostics.update(self.pid_state["diagnostics"])
        elif self.name == "gca_average":
            extra, self.last_blocking = algorithm.react_schedule_v3_AC_with_average(
                queues,
                average_excess,
                tail_excess,
                self.weight,
                rate,
                delta_rate,
                budget,
                delta_pods,
                self.last_blocking,
                actual,
                average_weights=AVERAGE_WEIGHTS,
                gca_state=self.gca_state,
                config=self.config,
            )
            diagnostics.update(self.gca_state["diagnostics"])
            diagnostics.update({
                "outer_controller": "react_schedule_v3_AC_with_average",
                "inner_allocator": "average_wsa",
                "extra_capacity": int(sum(extra.values())),
                "total_blocking": self.last_blocking,
            })
        elif self.name == "gca_propsla":
            extra, self.last_blocking = algorithm.react_schedule_v3_AC_with_propsla(
                queues,
                average_excess,
                tail_excess,
                self.weight,
                rate,
                delta_rate,
                budget,
                delta_pods,
                self.last_blocking,
                actual,
                propsla_weight=self.queueflower_weight,
                gca_state=self.gca_state,
                config=self.config,
            )
            diagnostics.update(self.gca_state["diagnostics"])
            diagnostics.update({
                "outer_controller": "react_schedule_v3_AC_with_propsla",
                "inner_allocator": "propsla_wsa",
                "extra_capacity": int(sum(extra.values())),
                "total_blocking": self.last_blocking,
            })
        else:
            extra, self.last_blocking = algorithm.react_schedule_v3(
                queues,
                average_excess,
                tail_excess,
                self.weight,
                rate,
                delta_rate,
                budget,
                actual,
                delta_pods,
                self.last_blocking,
                pid_state=self.pid_state,
                config=self.config,
            )
            diagnostics.update(self.pid_state["diagnostics"])
        if self.name == "uncapped_cpu_hpa":
            return validate_unbounded_extra(extra), diagnostics
        return validate_extra(extra, budget), diagnostics


def validate_method(name, dynamic=False):
    supported = DYNAMIC_METHODS if dynamic else STATIC_METHODS
    if name not in supported:
        scenario = 'dynamic' if dynamic else 'static'
        raise ValueError('%s experiments support only %r' % (scenario, supported))


def create_method(name, weights, cfg, dynamic=False, config=None):
    """Create once per run, preserving PID/HPA/PEMA state across observations."""
    validate_method(name, dynamic)
    if dynamic:
        return DynamicMethod(name, weights, cfg, config=config)
    weight = weights['propsla'] if name == 'propsla' else weights['react']
    return StaticMethod(name, weight, cfg, config=config)
