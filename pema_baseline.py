"""PEMA decision logic adapted to replica-based HotelReservation experiments.

The HPDC'22 PEMA paper controls continuous per-service CPU allocations. This
project fixes the resources of one Pod and compares horizontal autoscalers, so
one Ready Pod is treated as one discrete resource unit. The feedback loop,
history rollback, utilization-biased candidate selection, SLO headroom, and
random exploration follow Algorithm 1; CPU throttling is deliberately omitted
because metrics-server does not expose that Prometheus/cAdvisor counter.
"""
from dataclasses import asdict, dataclass
import math
import random

import numpy as np


@dataclass(frozen=True)
class PEMAConfig:
    alpha: float = 0.5
    beta: float = 0.3
    slo_buffer: float = 0.95
    initial_utilization_threshold: float = 0.15
    exploration_a: float = 0.05
    exploration_b: float = 0.005
    workload_range_rps: int = 100
    seed: int = 20261025

    def manifest(self):
        return asdict(self)


def p95_slo_feedback(latencies_us, sla_us):
    """Return conservative multi-request-class PEMA feedback."""
    if set(latencies_us) != set(sla_us):
        raise ValueError("PEMA latency and SLA request classes must match")
    ratios, p95_by_task = {}, {}
    for task in sorted(sla_us):
        values = np.asarray(latencies_us[task], dtype=float)
        if values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("PEMA requires finite latency samples for " + task)
        limit = float(sla_us[task])
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("PEMA requires a positive SLA for " + task)
        p95 = float(np.percentile(values, 95))
        p95_by_task[task] = p95
        ratios[task] = p95 / limit
    return max(ratios.values()), {
        "p95_latency_us": p95_by_task,
        "sla_us": {task: float(sla_us[task]) for task in sorted(sla_us)},
        "p95_over_sla": ratios,
        "application_feedback": "max_request_class_p95_over_its_sla",
    }


class PEMAController:
    """Stateful Algorithm-1 controller over discrete replica capacity units."""

    def __init__(self, services, initial_actual, config=None, dynamic=False):
        self.services = tuple(services)
        self.initial_actual = {s: int(initial_actual[s]) for s in self.services}
        self.config = config or PEMAConfig()
        self.dynamic = bool(dynamic)
        self.rng = random.Random(self.config.seed)
        self.states = {}

    def _range_key(self, rate):
        if not self.dynamic:
            return "static"
        width = self.config.workload_range_rps
        lower = int(rate) // width * width
        return "%d-%d_rps" % (lower, lower + width - 1)

    def _state(self, key):
        if key not in self.states:
            self.states[key] = {
                "history": [],
                "utilization_threshold": dict.fromkeys(
                    self.services, self.config.initial_utilization_threshold
                ),
            }
        return self.states[key]

    def _safe_history(self, state):
        return [row for row in state["history"] if row["p95_slo_ratio"] <= 1.0]

    @staticmethod
    def _fewest_resources(rows):
        return min(
            rows,
            key=lambda row: (
                sum(row["actual"].values()),
                tuple(row["actual"].values()),
            ),
        )

    def decide(self, actual, cpu_utilization, p95_slo_ratio, rate=None):
        if set(actual) != set(self.services) or set(cpu_utilization) != set(self.services):
            raise ValueError("PEMA requires complete per-service allocation and CPU data")
        actual = {s: int(actual[s]) for s in self.services}
        cpu = {s: float(cpu_utilization[s]) for s in self.services}
        if any(v < 1 for v in actual.values()):
            raise ValueError("PEMA requires at least one Pod per service")
        if any(not math.isfinite(v) or v < 0 for v in cpu.values()):
            raise ValueError("PEMA requires finite nonnegative CPU utilization")
        ratio = float(p95_slo_ratio)
        if not math.isfinite(ratio) or ratio < 0:
            raise ValueError("PEMA requires finite nonnegative p95/SLO feedback")

        key = self._range_key(rate)
        state = self._state(key)
        state["history"].append({
            "actual": dict(actual),
            "p95_slo_ratio": ratio,
        })
        safe = self._safe_history(state)
        common = {
            "algorithm": "PEMA Algorithm 1 replica-capacity adaptation",
            "workload_range": key,
            "p95_slo_ratio": ratio,
            "history_size": len(state["history"]),
            "safe_history_size": len(safe),
            "parameters": self.config.manifest(),
            "cpu_throttling_filter": "unavailable_in_metrics_server; utilization_filter_only",
        }

        if ratio > 1.0:
            if safe:
                target = dict(self._fewest_resources(safe)["actual"])
                source = "minimum-resource safe configuration in current range"
            else:
                target = dict(self.initial_actual)
                source = "common abundant initial allocation"
            return {s: target[s] - 1 for s in self.services}, dict(
                common, action="slo_violation_rollback", rollback_source=source
            )

        for service in self.services:
            state["utilization_threshold"][service] = max(
                state["utilization_threshold"][service], cpu[service]
            )

        target_ratio = self.config.slo_buffer
        slack = max(0.0, min((target_ratio - ratio) /
                             (self.config.alpha * target_ratio), 1.0))
        exploration_probability = self.config.exploration_a * slack + self.config.exploration_b
        if safe and self.rng.random() < exploration_probability:
            target = dict(self.rng.choice(safe)["actual"])
            return {s: target[s] - 1 for s in self.services}, dict(
                common,
                action="history_exploration",
                exploration_probability=exploration_probability,
                slack=slack,
            )

        eligible = [s for s in self.services if actual[s] > 1]
        if slack <= 0 or not eligible:
            return {s: actual[s] - 1 for s in self.services}, dict(
                common,
                action="hold",
                reason="inside_5_percent_slo_buffer_or_all_services_at_minimum",
                exploration_probability=exploration_probability,
                slack=slack,
            )

        normalized = {
            s: cpu[s] / max(state["utilization_threshold"][s], 1e-12)
            for s in eligible
        }
        minimum = min(normalized.values())
        denominator = 1.0 - minimum
        if denominator <= 1e-12:
            probabilities = dict.fromkeys(eligible, 1.0)
        else:
            probabilities = {
                s: max(0.0, min(1.0, 1.0 - (normalized[s] - minimum) / denominator))
                for s in eligible
            }
        augmented = [s for s in eligible if self.rng.random() <= probabilities[s]]
        count = min(len(eligible), max(1, int(round(len(self.services) * slack))))
        if len(augmented) > count:
            selected = self.rng.sample(augmented, count)
        else:
            selected = augmented
        if not selected:
            selected = [min(eligible, key=lambda s: (normalized[s], self.services.index(s)))]

        reduction_fraction = self.config.beta * slack
        target = dict(actual)
        reductions = {}
        for service in selected:
            units = max(1, int(round(actual[service] * reduction_fraction)))
            new_value = max(1, actual[service] - units)
            reductions[service] = actual[service] - new_value
            target[service] = new_value
        return {s: target[s] - 1 for s in self.services}, dict(
            common,
            action="monotonic_replica_reduction",
            slack=slack,
            target_service_count=count,
            reduction_fraction=reduction_fraction,
            selection_probability=probabilities,
            selected_services=selected,
            replica_reductions=reductions,
            utilization_threshold=dict(state["utilization_threshold"]),
            exploration_probability=exploration_probability,
        )
