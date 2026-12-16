"""Shared observation, placement, and recording for both experiment scenarios.

Experiment loops live in main.py. This module has no import-time cluster actions.
"""
import datetime as dt
import gzip
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from kubernetes import client
from kubernetes.utils.quantity import parse_quantity

from pema_baseline import p95_slo_feedback
from jaegerCollector import JaegerCollector
from k8sManager import K8sManager
from utils import (get_trace_deployment_table, transform_queue_estimation,
                   calculate_ave_latency_vio, calculate_tail_latency_vio,
                   calculate_tail, filter_nan_from_dict)

SERVICES = ('frontend', 'geo', 'profile', 'rate', 'reservation', 'search', 'recommendation', 'user')
EDGE_LIMITS = dict(zip(SERVICES, (6, 2, 2, 2, 2, 4, 2, 2)))
SERVICE_MAX_ACTUAL = {service: EDGE_LIMITS[service] + 30 for service in SERVICES}
INITIAL_ACTUAL = dict(zip(SERVICES, (8, 3, 3, 3, 3, 6, 3, 3)))
AVERAGE_WEIGHTS = dict(zip(SERVICES, (1.2, .1, .4, .3, .4, .3, .1, .2)))
TASKS = ('HTTP GET /hotels', 'HTTP GET /recommendations', 'HTTP POST /reservation', 'HTTP POST /user')
API_TIMEOUT = (3, 10)
RAW_TRACE_BASELINES = frozenset((
    'average', 'budgeted_cpu_hpa', 'propsla', 'pema', 'uncapped_cpu_hpa',
))
WORKLOAD_PROFILES = {
    "default": {
        "script": "mixed_workload_type.lua",
        "output_directory": "0.35_0.2_0.15_0.3",
        "request_mix": {
            "HTTP GET /hotels": 0.35,
            "HTTP GET /recommendations": 0.20,
            "HTTP POST /user": 0.15,
            "HTTP POST /reservation": 0.30,
        },
    },
}

def workload_profile(name):
    try:
        return WORKLOAD_PROFILES[name]
    except KeyError as exc:
        raise ValueError("Unknown workload profile: %r" % name) from exc

def validate_extra(extra, budget=24):
    if set(extra) != set(SERVICES):
        raise ValueError('Allocation must contain exactly all eight services')
    out = {}
    for s in SERVICES:
        v = extra[s]
        if isinstance(v, bool) or not math.isfinite(float(v)) or v < 0 or int(v) != v:
            raise ValueError('Invalid extra replicas for ' + s)
        out[s] = int(v)
    if sum(out.values()) > budget:
        raise ValueError('Algorithm exceeded the 24-extra-Pod budget')
    return out

def validate_unbounded_extra(extra):
    """Validate per-service extra replicas without imposing a global sum cap."""
    if set(extra) != set(SERVICES):
        raise ValueError('Allocation must contain exactly all eight services')
    out = {}
    for service in SERVICES:
        value = extra[service]
        if (isinstance(value, bool) or not math.isfinite(float(value)) or
                value < 0 or int(value) != value):
            raise ValueError('Invalid extra replicas for ' + service)
        if int(value) + 1 > SERVICE_MAX_ACTUAL[service]:
            raise ValueError('Per-service HPA maximum exceeded for ' + service)
        out[service] = int(value)
    return out

def deployment_plan(extra):
    # This is the SINGLE external baseline addition for every method.
    extra = validate_extra(extra)
    actual = {s: extra[s] + 1 for s in SERVICES}
    split = {}
    for s in SERVICES:
        split[s+'-edge'] = min(actual[s], EDGE_LIMITS[s])
        split[s+'-cloud'] = max(0, actual[s] - EDGE_LIMITS[s])
    return actual, split

def deployment_plan_unbounded(extra):
    """The same one-baseline and edge-first placement, without a global cap."""
    extra = validate_unbounded_extra(extra)
    actual = {service: extra[service] + 1 for service in SERVICES}
    split = {}
    for service in SERVICES:
        split[service+'-edge'] = min(actual[service], EDGE_LIMITS[service])
        split[service+'-cloud'] = max(0, actual[service] - EDGE_LIMITS[service])
    return actual, split

def cap_hpa_demand(demand, budget=24):
    """Project CPU-desired EXTRA replicas into a global budget, preserving zeros."""
    if set(demand) != set(SERVICES):
        raise ValueError('Incomplete HPA demand')
    if any(not math.isfinite(float(v)) or int(v) != v or v < 1 for v in demand.values()):
        raise ValueError('Invalid HPA demand')
    wanted = {s: int(demand[s])-1 for s in SERVICES}
    total = sum(wanted.values())
    if total <= budget:
        return wanted
    quotas = {s: budget * wanted[s] / total for s in SERVICES}
    result = {s: math.floor(quotas[s]) for s in SERVICES}
    order = sorted(SERVICES, key=lambda s: (-(quotas[s]-result[s]), SERVICES.index(s)))
    for s in order[:budget-sum(result.values())]:
        result[s] += 1
    return validate_extra(result, budget)

def configured_network_delay_ms():
    """One-way cloud/edge netem delay used by this experiment run."""
    raw = os.environ.get('REACT_NETWORK_DELAY_MS', '20')
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError('REACT_NETWORK_DELAY_MS must be an integer') from exc
    if value < 0 or value > 1000:
        raise ValueError('REACT_NETWORK_DELAY_MS must be between 0 and 1000')
    return value

def evaluation_sla_path(root, network_delay_ms):
    """Use the common request SLA for evaluation under every network setting."""
    return Path(root) / 'input/sla/avg_sla.csv'

def control_sla_paths(root, network_delay_ms):
    sla_dir = Path(root) / 'input/sla'
    return sla_dir / 'avg_sla.csv', sla_dir / 'tail_sla.csv'

def pema_feedback(root, latency_record, network_delay_ms):
    """Build PEMA's p95 feedback from the common raw trace sample."""
    sla = pd.read_csv(evaluation_sla_path(root, network_delay_ms), index_col=0)
    sla.columns = [str(column).strip() for column in sla.columns]
    if sla.empty:
        raise ValueError('PEMA evaluation SLA file is empty')
    limits = {task: float(sla[task].iloc[0]) for task in latency_record}
    return p95_slo_feedback(latency_record, limits)

def write_json(path, value):
    """Atomically replace one small aggregate JSON result file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda v: v.item() if isinstance(v, np.generic) else str(v))
    os.replace(temporary, path)

class AggregateResults:
    """Persist only the six compact data files required by the paper."""
    def __init__(self, folder, stamp):
        self.folder = Path(folder)
        self.paths = {
            'summary': self.folder/('experiment_summary_'+stamp+'.json'),
            'delay': self.folder/('delay_static_'+stamp+'.json'),
            'latencies': self.folder/('trace_latency_static_'+stamp+'.json.gz'),
            'pods': self.folder/('pod_allocation_static_'+stamp+'.json'),
            'blocking': self.folder/('blocking_static_'+stamp+'.json'),
            'resource': self.folder/('resource_overhead_static_'+stamp+'.json'),
        }
        self.summary = {}
        self.delay = {t.replace('/', ''): {m: [] for m in ('average', 'normal', 'tail', 'sla')}
                      for t in TASKS}
        self.pods = {}
        self.blocking = {'epochs': []}
        self.latencies, self.resource = {}, {}
        for key, value in (('summary', self.summary), ('delay', self.delay),
                           ('pods', self.pods), ('blocking', self.blocking),
                           ('resource', self.resource)):
            write_json(self.paths[key], value)
        self._write_latencies()

    def manifest(self):
        return {key: path.name for key, path in self.paths.items()}

    def _write_latencies(self):
        temporary = self.paths['latencies'].with_name(self.paths['latencies'].name+'.tmp')
        with gzip.open(temporary, 'wt', encoding='utf-8') as stream:
            json.dump(self.latencies, stream, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, self.paths['latencies'])

    def set_summary(self, value):
        self.summary = value
        write_json(self.paths['summary'], self.summary)

    def update_summary(self, **values):
        self.summary.update(values)
        write_json(self.paths['summary'], self.summary)

    @staticmethod
    def epoch_key(epoch):
        return 'epoch_%d' % epoch

    def record_pods(self, epoch, observed, actual):
        key = self.epoch_key(epoch)
        self.pods[key] = {
            'by_service': dict(actual),
            'cloud_edge': {name: int(values['desired']) for name, values in observed.items()},
            'total': int(sum(actual.values())),
        }
        write_json(self.paths['pods'], self.pods)

    def record_collection(self, epoch, errors, delays, latencies, query, processing, blocking):
        key = self.epoch_key(epoch)
        for task, values in delays.items():
            for metric in ('average', 'normal', 'tail', 'sla'):
                self.delay[task][metric].append(values.get(metric))
        self.latencies[key] = latencies
        compact_blocking = ({'epoch': epoch,
            'blocking_per_node_middle': blocking['blocking_per_node_middle'],
            'total_blocking_middle': blocking['total_blocking_middle'],
            'average_sla_excess': blocking['average_sla_excess'],
            'tail_sla_excess': blocking['tail_sla_excess']} if blocking else
                                       {'epoch': epoch, 'error': 'No usable complete trace sample'})
        self.blocking['epochs'].append(compact_blocking)
        quality = {}
        for task in TASKS:
            name = task.replace('/', '')
            q = query.get(name, {})
            p = processing.get(name, {})
            quality[name] = {
                'sampled_traces': q.get('selected_sampled_traces'),
                'successful_traces': q.get('selected_successful_traces'),
                'query_attempts': len(q.get('attempts', [])),
                'met_minimum': q.get('met_minimum'),
                'negative_before_clamp': p.get('negative_before_clamp'),
                'negative_cross_region_parent_records': p.get('negative_cross_region_parent_records'),
                'negative_non_cross_region_parent_records': p.get('negative_non_cross_region_parent_records'),
                'min_duration_difference_before_clamp_us': p.get('min_duration_difference_before_clamp_us'),
                'error': errors.get(task),
            }
        self.summary.setdefault('data_quality', {})[key] = quality
        write_json(self.paths['delay'], self.delay)
        self._write_latencies()
        write_json(self.paths['blocking'], self.blocking)
        write_json(self.paths['summary'], self.summary)

    def record_decision(self, epoch, value):
        self.summary.setdefault('decisions', {})[self.epoch_key(epoch)] = value
        write_json(self.paths['summary'], self.summary)

    def record_resource(self, epoch, value):
        self.resource[self.epoch_key(epoch)] = value
        write_json(self.paths['resource'], self.resource)

def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def ready(pod):
    return (not pod.metadata.deletion_timestamp and pod.status.phase == 'Running'
            and any(c.type == 'Ready' and c.status == 'True' for c in (pod.status.conditions or [])))

class StaticCluster:
    def __init__(self):
        self.manager = K8sManager('hotel')
        self.apps = self.manager.api_client_appsv1
        self.core = self.manager.api_client_corev1
        self.custom = client.CustomObjectsApi()
        self.autoscaling = client.AutoscalingV1Api()
        self.names = tuple(s+'-'+tier for s in SERVICES for tier in ('edge', 'cloud'))

    def inventory(self):
        deps = self.apps.list_namespaced_deployment('hotel', _request_timeout=API_TIMEOUT).items
        pods = self.core.list_namespaced_pod('hotel', _request_timeout=API_TIMEOUT).items
        rss = self.apps.list_namespaced_replica_set('hotel', _request_timeout=API_TIMEOUT).items
        dep_ids = {d.metadata.uid: d.metadata.name for d in deps}
        rs_to_dep = {}
        for rs in rss:
            for owner in rs.metadata.owner_references or []:
                if owner.kind == 'Deployment' and owner.uid in dep_ids:
                    rs_to_dep[rs.metadata.uid] = dep_ids[owner.uid]
        grouped = {d.metadata.name: [] for d in deps}
        for pod in pods:
            for owner in pod.metadata.owner_references or []:
                if owner.kind == 'ReplicaSet' and owner.uid in rs_to_dep:
                    grouped[rs_to_dep[owner.uid]].append(pod)
        return {d.metadata.name: d for d in deps}, grouped

    def snapshot(self):
        deps, grouped = self.inventory()
        missing = set(self.names)-set(deps)
        if missing:
            raise RuntimeError('Missing core Deployments: ' + repr(sorted(missing)))
        result = {}
        for name in self.names:
            d = deps[name]
            pods = [p for p in grouped[name] if p.status.phase not in ('Succeeded', 'Failed')]
            result[name] = {
                'desired': d.spec.replicas or 0, 'ready': sum(ready(p) for p in pods),
                'existing_including_terminating': len(pods),
                'updated': d.status.updated_replicas or 0,
                'available': d.status.available_replicas or 0,
                'generation': d.metadata.generation,
                'observed_generation': d.status.observed_generation or 0,
                'pods': [{'name': p.metadata.name, 'uid': p.metadata.uid,
                          'node': p.spec.node_name, 'ready': ready(p),
                          'phase': p.status.phase, 'terminating': bool(p.metadata.deletion_timestamp),
                          'restarts': sum(c.restart_count for c in (p.status.container_statuses or []))}
                         for p in pods]}
        return result

    @staticmethod
    def stable(snapshot, plan=None):
        return all(d['desired'] == (plan[n] if plan else d['desired'])
                   and d['ready'] == d['desired'] == d['existing_including_terminating']
                   == d['updated'] == d['available']
                   and d['observed_generation'] >= d['generation']
                   for n, d in snapshot.items())

    @staticmethod
    def actual(snapshot):
        return {s: sum(snapshot[s+'-'+t]['desired'] for t in ('edge', 'cloud')) for s in SERVICES}

    def ensure_no_hpa(self):
        hpas = self.autoscaling.list_namespaced_horizontal_pod_autoscaler(
            'hotel', _request_timeout=API_TIMEOUT).items
        conflicts = [h.metadata.name for h in hpas if h.spec.scale_target_ref.name in self.names]
        if conflicts:
            raise RuntimeError('Conflicting native HPA must be removed explicitly before static run: '+repr(conflicts))

    def apply_extra(self, extra, deadline):
        actual, plan = deployment_plan(extra)
        self.ensure_no_hpa()
        before = self.snapshot()
        if not self.stable(before):
            raise RuntimeError('Core Deployments not stable before allocation')
        if sum(d['existing_including_terminating'] for d in before.values()) > 32:
            raise RuntimeError('Existing core Pods already exceed 32; normalize before running')
        # Reduce all old allocations FIRST and wait until old Pods have disappeared.
        # This prevents a temporary global overshoot when moving budget between services.
        reduced_plan = {n: min(before[n]['desired'], plan[n]) for n in self.names}
        for n in self.names:
            if reduced_plan[n] < before[n]['desired']:
                self.patch(n, reduced_plan[n], deadline)
        self.wait_stable(reduced_plan, deadline)
        # Fill edge before adding cloud replicas; same rule for all methods.
        for tier in ('edge', 'cloud'):
            for s in SERVICES:
                n = s+'-'+tier
                if plan[n] > reduced_plan[n]:
                    self.patch(n, plan[n], deadline)
            stage = {n: plan[n] if n.endswith('-edge') or tier == 'cloud' else reduced_plan[n]
                     for n in self.names}
            self.wait_stable(stage, deadline)
        after = self.snapshot()
        if not self.stable(after, plan):
            raise RuntimeError('Allocation did not converge')
        return {'extra': dict(extra), 'actual': actual, 'desired_total': sum(actual.values()),
                'cloud_edge_plan': plan, 'before': before, 'after': after}

    def apply_unbounded_extra(self, extra, deadline):
        """Apply the HPA plan with identical edge-first placement and no global cap."""
        actual, plan = deployment_plan_unbounded(extra)
        self.ensure_no_hpa()
        before = self.snapshot()
        if not self.stable(before):
            current = {name: int(value['desired']) for name, value in before.items()}
            self.wait_stable_unbounded(current, deadline)
            before = self.snapshot()
        reduced_plan = {name: min(before[name]['desired'], plan[name]) for name in self.names}
        for name in self.names:
            if reduced_plan[name] < before[name]['desired']:
                self.patch(name, reduced_plan[name], deadline)
        self.wait_stable_unbounded(reduced_plan, deadline)
        for tier in ('edge', 'cloud'):
            for service in SERVICES:
                name = service+'-'+tier
                if plan[name] > reduced_plan[name]:
                    self.patch(name, plan[name], deadline)
            stage = {
                name: plan[name] if name.endswith('-edge') or tier == 'cloud'
                else reduced_plan[name]
                for name in self.names
            }
            self.wait_stable_unbounded(stage, deadline)
        after = self.snapshot()
        if not self.stable(after, plan):
            raise RuntimeError('Unbounded HPA allocation did not converge')
        return {'extra': dict(extra), 'actual': actual,
                'desired_total': sum(actual.values()), 'cloud_edge_plan': plan,
                'before': before, 'after': after}

    def patch(self, name, count, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError('Allocation deadline exceeded before '+name)
        self.apps.patch_namespaced_deployment_scale(
            name, 'hotel', {'spec': {'replicas': count}}, _request_timeout=API_TIMEOUT)

    def wait_stable(self, plan, deadline):
        while time.monotonic() < deadline:
            snap = self.snapshot()
            if sum(d['existing_including_terminating'] for d in snap.values()) > 32:
                raise RuntimeError('Observed more than 32 core Pods; possible external controller')
            if self.stable(snap, plan):
                return
            time.sleep(min(1, max(0, deadline-time.monotonic())))
        raise TimeoutError('Pod readiness/termination exceeded common control deadline')

    def wait_stable_unbounded(self, plan, deadline):
        while time.monotonic() < deadline:
            snap = self.snapshot()
            if self.stable(snap, plan):
                return
            time.sleep(min(1, max(0, deadline-time.monotonic())))
        raise TimeoutError('Unbounded HPA Pod readiness/termination exceeded control deadline')

    def cpu_observation(self):
        deps, grouped = self.inventory()
        data = self.custom.list_namespaced_custom_object(
            'metrics.k8s.io', 'v1beta1', 'hotel', 'pods', _request_timeout=API_TIMEOUT)
        metric_by_name = {p['metadata']['name']: p for p in data.get('items', [])}
        utilization, detail = {}, {}
        for s in SERVICES:
            ratios, rows = [], []
            for tier in ('edge', 'cloud'):
                name = s+'-'+tier
                d = deps[name]
                pods = [p for p in grouped[name] if p.status.phase not in ('Succeeded', 'Failed')]
                if len(pods) != (d.spec.replicas or 0) or not all(ready(p) for p in pods):
                    raise RuntimeError('CPU observations require all desired Pods Ready: '+name)
                for pod in pods:
                    metric = metric_by_name.get(pod.metadata.name)
                    if not metric:
                        raise RuntimeError('Missing CPU metrics for '+pod.metadata.name)
                    stamp = dt.datetime.fromisoformat(metric['timestamp'].replace('Z', '+00:00'))
                    age = (dt.datetime.now(dt.timezone.utc)-stamp).total_seconds()
                    if not -5 <= age <= 60:
                        raise RuntimeError('Stale CPU metrics for '+pod.metadata.name)
                    usages = {c['name']: c['usage']['cpu'] for c in metric['containers']}
                    cpu, request = 0., 0.
                    for c in pod.spec.containers:
                        req = (c.resources.requests or {}).get('cpu') if c.resources else None
                        if not req or c.name not in usages or float(parse_quantity(req)) <= 0:
                            raise RuntimeError('CPU request/metric missing: '+pod.metadata.name)
                        cpu += float(parse_quantity(usages[c.name]))
                        request += float(parse_quantity(req))
                    ratios.append(cpu/request)
                    rows.append({'pod': pod.metadata.name, 'tier': tier, 'cpu_cores': cpu,
                                 'request_cores': request, 'timestamp': metric['timestamp'],
                                 'window': metric.get('window'), 'age_seconds': age})
            if not ratios:
                raise RuntimeError('No Ready Pod for '+s)
            utilization[s] = sum(ratios)/len(ratios)
            detail[s] = rows
        return utilization, detail

    def preflight(self, root, resources, require_cpu=True,
                  expected_jaeger_sample_ratio=None, workload_script=None):
        network_delay_ms = configured_network_delay_ms()
        errors = []
        deps, grouped = self.inventory()
        # Read raw JSON to avoid older-client schema errors for node.status.images.
        response = self.core.list_node(_request_timeout=API_TIMEOUT, _preload_content=False)
        nodes = json.loads(response.data)['items']
        node_zones = {n['metadata']['name']: n['metadata'].get('labels', {}).get('zone') for n in nodes}
        for n in nodes:
            if not any(c['type'] == 'Ready' and c['status'] == 'True' for c in n['status']['conditions']):
                errors.append('Node not Ready: '+n['metadata']['name'])
        expected = {'k8smaster': 'cloud', 'k8snode1': 'cloud', 'k8snode2': 'edge',
                    'k8snode3': 'edge', 'k8snode4': 'other'}
        if any(node_zones.get(n) != z for n, z in expected.items()):
            errors.append('Five-node cloud/edge/other labels differ from experiment topology')
        for name in resources:
            d = deps.get(name)
            if d is None:
                errors.append('Missing configured Deployment: '+name)
                continue
            expected_count = d.spec.replicas or 0
            live = [p for p in grouped[name] if p.status.phase not in ('Succeeded', 'Failed')]
            if (len(live) != expected_count or not all(ready(p) for p in live)
                    or (d.status.updated_replicas or 0) != expected_count):
                errors.append('Unhealthy/incomplete rollout: '+name)
            if name in self.names:
                zone = name.rsplit('-', 1)[1]
                if (d.spec.template.spec.node_selector or {}).get('zone') != zone:
                    errors.append('Wrong zone selector: '+name)
                if any(node_zones.get(p.spec.node_name) != zone for p in live):
                    errors.append('Pod on wrong zone: '+name)
            if name != 'jaeger':
                c = d.spec.template.spec.containers[0]
                for kind in ('requests', 'limits'):
                    current = (getattr(c.resources, kind, None) or {}).get('cpu')
                    if not current or parse_quantity(current) != parse_quantity(resources[name][kind]['cpu']):
                        errors.append('CPU config mismatch (not silently changed): '+name+'/'+kind)
        if expected_jaeger_sample_ratio is not None:
            for name in self.names:
                deployment = deps.get(name)
                if deployment is None:
                    continue
                env = {
                    item.name: item.value
                    for container in deployment.spec.template.spec.containers
                    for item in (container.env or [])
                }
                raw_ratio = env.get('JAEGER_SAMPLE_RATIO')
                try:
                    ratio_matches = (
                        raw_ratio is not None
                        and abs(float(raw_ratio) - expected_jaeger_sample_ratio) < 1e-12
                    )
                except (TypeError, ValueError):
                    ratio_matches = False
                if not ratio_matches:
                    errors.append(
                        'JAEGER_SAMPLE_RATIO mismatch: %s expected=%s actual=%s'
                        % (name, expected_jaeger_sample_ratio, raw_ratio)
                    )
        try:
            self.ensure_no_hpa()
            snap = self.snapshot()
            if sum(x['existing_including_terminating'] for x in snap.values()) > 32:
                errors.append('Core Pod total exceeds 32 before experiment')
            if require_cpu:
                self.cpu_observation()
        except Exception as exc:
            errors.append(str(exc))
        endpoints = self.core.list_namespaced_endpoints('hotel', _request_timeout=API_TIMEOUT).items
        healthy_endpoints = {e.metadata.name for e in endpoints if any(s.addresses for s in (e.subsets or []))}
        for name in (*SERVICES, 'jaeger', 'consul', 'memcached-profile', 'memcached-rate', 'memcached-reserve',
                     *('mongodb-'+s for s in ('geo', 'profile', 'rate', 'recommendation', 'reservation', 'user'))):
            if name not in healthy_endpoints:
                errors.append('No Ready Service endpoint: '+name)
        try:
            r = requests.get('http://localhost:31363/api/services', timeout=10)
            r.raise_for_status()
            if 'frontend' not in r.json().get('data', []):
                errors.append('Jaeger missing frontend service')
            help_result = subprocess.run(['wrk', '--help'], capture_output=True, text=True, timeout=5)
            if '--rate' not in help_result.stdout+help_result.stderr:
                errors.append('wrk2 --rate not available')
        except Exception as exc:
            errors.append(str(exc))
        control_average_sla, control_tail_sla = control_sla_paths(
            root, network_delay_ms)
        required_paths = (
            Path(workload_script) if workload_script else root / 'mixed_workload_type.lua',
            control_average_sla,
            control_tail_sla,
            evaluation_sla_path(root, network_delay_ms),
        )
        for path in dict.fromkeys(required_paths):
            if not path.is_file():
                errors.append('Missing file: '+str(path.relative_to(root)))
        serial = self.manager.api_client_appsv1.api_client.sanitize_for_serialization
        return {'ok': not errors, 'errors': errors, 'checked_at': utcnow(),
                'nodes': nodes, 'deployments': [serial(d) for d in deps.values()],
                'expected_network_delay_one_way_ms': network_delay_ms,
                'network_note': 'Expected %dms one-way; preflight does not remotely modify or prove every tc rule.'
                                % network_delay_ms}

def task_sample(root, task, start, end, cfg, method_name='react', network_delay_ms=20,
                hard_min_successful_traces=None):
    collector = JaegerCollector(str(evaluation_sla_path(root, network_delay_ms)), '31363')
    params = {'start': int(start*1e6), 'end': int(end*1e6), 'limit': cfg.trace_limit,
              'service': 'frontend', 'operation': task}
    target_minimum = cfg.jaeger_min_successful_traces
    hard_minimum = (target_minimum if hard_min_successful_traces is None
                    else int(hard_min_successful_traces))
    if hard_minimum <= 0 or hard_minimum > target_minimum:
        raise ValueError('hard minimum must be positive and no greater than target minimum')
    best_traces, best_successful, attempts = [], [], []
    for attempt in range(1, cfg.jaeger_query_attempts+1):
        try:
            response = requests.get(collector.endpoint, params=params, timeout=(3, cfg.request_timeout))
            response.raise_for_status()
            payload = response.json()
            if payload.get('errors'):
                raise RuntimeError('Jaeger errors: '+repr(payload['errors']))
            traces = payload.get('data', [])
            if not isinstance(traces, list):
                raise RuntimeError('Invalid Jaeger response')
            successful = []
            for trace in traces:
                for span in trace.get('spans', []):
                    tags = {t['key']: t['value'] for t in span.get('tags', [])}
                    if span.get('operationName') == task and str(tags.get('http.status_code')) == '200':
                        successful.append(trace)
                        break
            attempts.append({'attempt': attempt, 'sampled_traces': len(traces),
                             'successful_traces': len(successful)})
            if (len(successful), len(traces)) > (len(best_successful), len(best_traces)):
                best_traces, best_successful = traces, successful
        except Exception as exc:
            attempts.append({'attempt': attempt, 'error': repr(exc)})
        # Retries always pursue the original target.  A lower hard minimum is
        # considered only after all attempts have been exhausted.
        if len(best_successful) >= target_minimum:
            break
        if attempt < cfg.jaeger_query_attempts:
            time.sleep(cfg.jaeger_retry_seconds)
    traces, successful = best_traces, best_successful
    met_target = len(successful) >= target_minimum
    accepted_for_processing = len(successful) >= hard_minimum
    query_stats = {'window_start_unix': start, 'window_end_unix': end,
                   'minimum_successful_traces': target_minimum,
                   'hard_minimum_successful_traces': hard_minimum,
                   'selected_sampled_traces': len(traces),
                   'selected_successful_traces': len(successful),
                   # Preserve the historical field semantics for old/new result comparison.
                   'met_minimum': met_target,
                   'met_target': met_target,
                   'accepted_for_processing': accepted_for_processing,
                   'low_sample': accepted_for_processing and not met_target,
                   'attempts': attempts}
    if not accepted_for_processing:
        return task, traces, {'processing_error':
            ('Insufficient successful traces for %s: %d < hard minimum %d '
             '(target %d) after %d attempts') %
            (task, len(successful), hard_minimum, target_minimum, len(attempts)),
            'trace_query': query_stats}
    collector.traces = successful
    try:
        # Standalone baselines retain raw observations. Full REACT and its
        # GCA/CASC ablations share the configured cross-region RTT correction.
        # GCA+PropSLA passes this same observation to both GCA and its allocator.
        merged = (collector.process_trace_data()
                  if method_name in RAW_TRACE_BASELINES
                  else collector.process_trace_data_delete_RTT(
                      network_latency_us=2 * network_delay_ms * 1000))
        if merged.empty:
            return task, traces, {'processing_error': 'Trace processing produced no rows',
                                  'trace_query': query_stats}
        table = get_trace_deployment_table(merged)
        average, normal, tail, sla = collector.calculate_average_latency(task.replace('/', ''))
        return task, traces, {
            'queue': table.mean(axis=0, numeric_only=True).to_dict(),
            'tail_queue': calculate_tail(table).to_dict(),
            'trace_query': query_stats,
            'trace_processing': dict(merged.attrs.get('delay_correction_stats', {})),
            'latencies_us': collector.get_all_latency(),
            'delay': dict(average=float(average), normal=float(normal), tail=float(tail), sla=float(sla),
                          sampled_traces=len(traces), successful_traces=len(successful),
                          non_success_or_unknown_traces=len(traces)-len(successful))}
    except Exception as exc:
        # Keep the raw response even if the legacy processing pipeline rejects it.
        return task, traces, {'processing_error': repr(exc), 'trace_query': query_stats}

def queueflower_blocking_diagnostics(queues, av, tail, weight):
    """QueueFlower's unnormalised weighted terms, for recording only.

    This intentionally does not call the PID adapter.  PropSLA performs its
    original component normalisation inside algorithm.prop_schedule_sla2().
    """
    def finite_nonnegative(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, value) if np.isfinite(value) else 0.0

    result = {}
    for node in queues:
        queue_term = sum(finite_nonnegative(v) for v in queues[node].values())
        average_term = sum(finite_nonnegative(v) for v in av.get(node, {}).values())
        tail_term = sum(finite_nonnegative(v) for v in tail.get(node, {}).values())
        result[node] = (weight[0] * queue_term + weight[1] * average_term +
                        weight[2] * tail_term)
    return result

def collect_epoch(root, recorder, epoch, start, end, cfg, weight, method_name=None):
    method_name = method_name or getattr(recorder, 'summary', {}).get('method', 'react')
    network_delay_ms = int(getattr(recorder, 'summary', {}).get(
        'network_delay_one_way_ms', 50))
    collect_started = time.monotonic()
    processed, errors, query_stats = {}, {}, {}
    # Keep the measurement window fixed, but allow completed spans to be indexed.
    time.sleep(cfg.jaeger_settle_seconds)
    settle_finished = time.monotonic()
    # One collector per request class, same fixed wall-clock sampling interval.
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {t: pool.submit(task_sample, root, t, start, end, cfg,
                                  method_name, network_delay_ms)
                   for t in TASKS}
        for task, future in futures.items():
            try:
                _, _, processed[task] = future.result()
                query_stats[task] = (processed[task] or {}).get('trace_query', {})
                if processed[task] and 'processing_error' in processed[task]:
                    errors[task] = processed[task]['processing_error']
                    processed[task] = None
            except Exception as exc:
                errors[task] = repr(exc)
                query_stats[task] = {'error': repr(exc)}
    query_record = {t.replace('/', ''): query_stats.get(t, {}) for t in TASKS}
    delays = {t.replace('/', ''): (processed[t]['delay'] if processed.get(t) else
              {'average': None, 'normal': None, 'tail': None, 'sla': None, 'error': errors.get(t, 'No usable successful traces')})
              for t in TASKS}
    processing_record = {
        t.replace('/', ''): (processed[t]['trace_processing'] if processed.get(t) else
        {'error': errors.get(t, 'No usable successful traces')}) for t in TASKS}
    latency_record = {t.replace('/', ''): v['latencies_us'] for t, v in processed.items() if v}
    if errors or any(not processed.get(t) for t in TASKS):
        recorder.record_collection(epoch, errors, delays, latency_record,
                                   query_record, processing_record, None)
        raise RuntimeError('Incomplete trace sample; see experiment summary and delay files')
    qraw = {t.replace('/', ''): v['queue'] for t, v in processed.items()}
    traw = {t.replace('/', ''): v['tail_queue'] for t, v in processed.items()}
    queues = transform_queue_estimation(qraw)
    control_average_sla, control_tail_sla = control_sla_paths(
        root, network_delay_ms)
    av = filter_nan_from_dict(transform_queue_estimation(calculate_ave_latency_vio(
        pd.DataFrame(queues).T.fillna('/'), str(control_average_sla))))
    tail = filter_nan_from_dict(transform_queue_estimation(calculate_tail_latency_vio(
        pd.DataFrame(traw).fillna('/'), str(control_tail_sla))))
    if set(queues) != set(SERVICES):
        raise RuntimeError('Missing/extra measured service; refusing partial allocation: '+repr(list(queues)))
    if method_name == 'propsla':
        blocking = queueflower_blocking_diagnostics(queues, av, tail, weight)
        blocking_note = ('QueueFlower raw weighted terms for diagnostics only; '
                         'prop_schedule_sla2 performs the original per-component normalisation.')
    else:
        from pid_v3_allocation import blocking_inputs
        blocking = blocking_inputs(list(queues), queues, av, tail, weight, INITIAL_ACTUAL)
        blocking_note = 'Diagnostic raw weighted nonnegative terms.'
    blocking_record = {'blocking_per_node_middle': blocking,
        'total_blocking_middle': sum(blocking.values()), 'weights': weight,
        'queues_estimation': queues, 'average_sla_excess': av, 'tail_sla_excess': tail,
        'note': blocking_note}
    recorder.record_collection(epoch, errors, delays, latency_record,
                               query_record, processing_record, blocking_record)
    return queues, av, tail, delays, {
        'jaeger_index_wait_seconds': settle_finished-collect_started,
        'trace_query_and_processing_seconds': time.monotonic()-settle_finished,
        'trace_pipeline_total_seconds': time.monotonic()-collect_started,
    }

class ResourceSampler:
    """Low-frequency, common sampler used unchanged by every comparison method."""
    def __init__(self, cluster, interval):
        self.cluster, self.interval = cluster, interval
        self.samples, self.errors = [], []
        self.lock, self.stop_event = threading.Lock(), threading.Event()
        self.thread = None
        self.core_pattern = re.compile(r'^('+'|'.join(map(re.escape, SERVICES))+r')-(edge|cloud)-')

    @staticmethod
    def _memory():
        values = {}
        try:
            with open('/proc/self/status', encoding='utf-8') as stream:
                for line in stream:
                    if line.startswith(('VmRSS:', 'VmHWM:')):
                        name, value = line.split(':', 1)
                        values[name] = int(value.strip().split()[0])*1024
        except OSError:
            pass
        return values.get('VmRSS'), values.get('VmHWM')

    def sample(self):
        now_mono, now_wall = time.monotonic(), time.time()
        rss, hwm = self._memory()
        row = {'monotonic': now_mono, 'unix': now_wall,
               'controller_cpu_seconds': time.process_time(),
               'controller_rss_bytes': rss, 'controller_peak_rss_bytes': hwm,
               'application_cpu_cores': 0., 'application_memory_bytes': 0.,
               'application_by_tier': {'edge': {'cpu_cores': 0., 'memory_bytes': 0.},
                                       'cloud': {'cpu_cores': 0., 'memory_bytes': 0.}},
               'application_by_service': {s: {'cpu_cores': 0., 'memory_bytes': 0.} for s in SERVICES},
               'tracing_cpu_cores': 0., 'tracing_memory_bytes': 0.}
        try:
            data = self.cluster.custom.list_namespaced_custom_object(
                'metrics.k8s.io', 'v1beta1', 'hotel', 'pods', _request_timeout=API_TIMEOUT)
            for pod in data.get('items', []):
                name = pod['metadata']['name']
                cpu = sum(float(parse_quantity(c.get('usage', {}).get('cpu', '0')))
                          for c in pod.get('containers', []))
                memory = sum(float(parse_quantity(c.get('usage', {}).get('memory', '0')))
                             for c in pod.get('containers', []))
                match = self.core_pattern.match(name)
                if match:
                    service, tier = match.groups()
                    row['application_cpu_cores'] += cpu
                    row['application_memory_bytes'] += memory
                    row['application_by_tier'][tier]['cpu_cores'] += cpu
                    row['application_by_tier'][tier]['memory_bytes'] += memory
                    row['application_by_service'][service]['cpu_cores'] += cpu
                    row['application_by_service'][service]['memory_bytes'] += memory
                elif name == 'jaeger' or name.startswith('jaeger-'):
                    row['tracing_cpu_cores'] += cpu
                    row['tracing_memory_bytes'] += memory
        except Exception as exc:
            row['metrics_error'] = repr(exc)
            with self.lock:
                self.errors.append({'monotonic': now_mono, 'unix': now_wall, 'error': repr(exc)})
        with self.lock:
            self.samples.append(row)
        return row

    def _run(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def start(self):
        self.sample()
        self.thread = threading.Thread(target=self._run, name='resource-sampler', daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=self.interval+5)
        self.sample()

    def summarize(self, start, end, durations):
        with self.lock:
            rows = [r for r in self.samples if start <= r['monotonic'] <= end]
            errors = [{k: v for k, v in e.items() if k != 'monotonic'}
                      for e in self.errors if start <= e['monotonic'] <= end]
        valid = [r for r in rows if 'metrics_error' not in r]
        elapsed = max(0., end-start)

        def mean(field, source=valid):
            values = [r[field] for r in source if r.get(field) is not None]
            return sum(values)/len(values) if values else None

        def peak(field, source=valid):
            values = [r[field] for r in source if r.get(field) is not None]
            return max(values) if values else None

        def grouped(group, name):
            result = {}
            for key in name:
                cpu = [r[group][key]['cpu_cores'] for r in valid]
                memory = [r[group][key]['memory_bytes'] for r in valid]
                result[key] = {
                    'cpu_hours': (sum(cpu)/len(cpu))*elapsed/3600 if cpu else None,
                    'average_cpu_cores': sum(cpu)/len(cpu) if cpu else None,
                    'average_memory_bytes': sum(memory)/len(memory) if memory else None,
                    'peak_memory_bytes': max(memory) if memory else None,
                }
            return result

        controller_rows = [r for r in rows if r.get('controller_cpu_seconds') is not None]
        cpu_seconds = (controller_rows[-1]['controller_cpu_seconds']-
                       controller_rows[0]['controller_cpu_seconds']) if len(controller_rows) >= 2 else None
        application_cpu = mean('application_cpu_cores')
        tracing_cpu = mean('tracing_cpu_cores')
        return {
            'window_seconds': elapsed,
            'sample_interval_seconds': self.interval,
            'sample_count': len(rows),
            'valid_cluster_sample_count': len(valid),
            'sampling_errors_seen_so_far': errors,
            'application': {
                'cpu_hours': application_cpu*elapsed/3600 if application_cpu is not None else None,
                'average_cpu_cores': application_cpu,
                'average_memory_bytes': mean('application_memory_bytes'),
                'peak_memory_bytes': peak('application_memory_bytes'),
                'by_tier': grouped('application_by_tier', ('edge', 'cloud')),
                'by_service': grouped('application_by_service', SERVICES),
            },
            'tracing_backend': {
                'cpu_hours': tracing_cpu*elapsed/3600 if tracing_cpu is not None else None,
                'average_cpu_cores': tracing_cpu,
                'average_memory_bytes': mean('tracing_memory_bytes'),
                'peak_memory_bytes': peak('tracing_memory_bytes'),
            },
            'controller': {
                'cpu_hours': cpu_seconds/3600 if cpu_seconds is not None else None,
                'cpu_seconds': cpu_seconds,
                'average_cpu_cores': cpu_seconds/(controller_rows[-1]['monotonic']-controller_rows[0]['monotonic'])
                    if cpu_seconds is not None and controller_rows[-1]['monotonic'] > controller_rows[0]['monotonic'] else None,
                'average_rss_bytes': mean('controller_rss_bytes', rows),
                'peak_rss_bytes': peak('controller_rss_bytes', rows),
                'process_peak_rss_bytes': peak('controller_peak_rss_bytes', rows),
            },
            'controller_durations_seconds': durations,
        }

class Tee:
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile
    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()
    def flush(self):
        self.stream.flush()
        self.logfile.flush()

def wait_until(deadline, workload):
    while time.monotonic() < deadline:
        if workload.poll() is not None:
            raise RuntimeError('Load generator exited before scheduled measurement end')
        time.sleep(min(.25, deadline-time.monotonic()))

class DynamicResults:
    """Six aggregate paper-data files plus run and workload logs."""

    def __init__(self, folder, stamp):
        self.folder = Path(folder)
        self.paths = {
            "summary": self.folder / ("experiment_summary_" + stamp + ".json"),
            "delay": self.folder / ("delay_dynamic_" + stamp + ".json"),
            "latencies": self.folder / ("trace_latency_dynamic_" + stamp + ".json.gz"),
            "pods": self.folder / ("pod_allocation_dynamic_" + stamp + ".json"),
            "blocking": self.folder / ("blocking_dynamic_" + stamp + ".json"),
            "resource": self.folder / ("resource_overhead_dynamic_" + stamp + ".json"),
        }
        self.summary = {}
        self.delay = {
            task.replace("/", ""): {metric: [] for metric in ("average", "normal", "tail", "sla")}
            for task in TASKS
        }
        self.latencies = {}
        self.pods = {}
        self.blocking = {"epochs": []}
        self.resource = {}
        for key, value in (
            ("summary", self.summary),
            ("delay", self.delay),
            ("pods", self.pods),
            ("blocking", self.blocking),
            ("resource", self.resource),
        ):
            write_json(self.paths[key], value)
        self._write_latencies()

    @staticmethod
    def epoch_key(epoch):
        return "epoch_%d" % epoch

    def manifest(self):
        return {key: path.name for key, path in self.paths.items()}

    def _write_latencies(self):
        temporary = self.paths["latencies"].with_name(self.paths["latencies"].name + ".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump(self.latencies, stream, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, self.paths["latencies"])

    def set_summary(self, value):
        self.summary = value
        write_json(self.paths["summary"], self.summary)

    def update_summary(self, **values):
        self.summary.update(values)
        write_json(self.paths["summary"], self.summary)

    @staticmethod
    def quality(sample):
        quality = {}
        for task in TASKS:
            name = task.replace("/", "")
            query = sample["query"].get(name, {})
            processing = sample["processing"].get(name, {})
            quality[name] = {
                "sampled_traces": query.get("selected_sampled_traces"),
                "successful_traces": query.get("selected_successful_traces"),
                "query_attempts": len(query.get("attempts", [])),
                "met_minimum": query.get("met_minimum"),
                "met_target": query.get("met_target"),
                "accepted_for_processing": query.get("accepted_for_processing"),
                "low_sample": query.get("low_sample"),
                "hard_minimum_successful_traces": query.get(
                    "hard_minimum_successful_traces"
                ),
                "negative_before_clamp": processing.get("negative_before_clamp"),
                "negative_cross_region_parent_records": processing.get(
                    "negative_cross_region_parent_records"
                ),
                "negative_non_cross_region_parent_records": processing.get(
                    "negative_non_cross_region_parent_records"
                ),
                "min_duration_difference_before_clamp_us": processing.get(
                    "min_duration_difference_before_clamp_us"
                ),
                "error": sample["errors"].get(task),
            }
        return quality

    def record_control(self, epoch, sample, blocking=None):
        key = self.epoch_key(epoch)
        self.summary.setdefault("control_data_quality", {})[key] = self.quality(sample)
        record = {
            "epoch": epoch,
            "window_role": "control_input_not_final_performance",
            "complete": sample["complete"],
            "errors": sample["errors"],
        }
        if blocking is not None:
            record.update(blocking)
        self.blocking["epochs"].append(record)
        write_json(self.paths["blocking"], self.blocking)
        write_json(self.paths["summary"], self.summary)

    def record_evaluation(self, epoch, sample):
        key = self.epoch_key(epoch)
        for task, values in sample["delays"].items():
            for metric in ("average", "normal", "tail", "sla"):
                self.delay[task][metric].append(values.get(metric))
        self.latencies[key] = sample["latencies"]
        self.summary.setdefault("evaluation_data_quality", {})[key] = self.quality(sample)
        write_json(self.paths["delay"], self.delay)
        self._write_latencies()
        write_json(self.paths["summary"], self.summary)

    def record_pods(self, epoch, control_snapshot, evaluation_snapshot, decision):
        key = self.epoch_key(epoch)
        control_actual = StaticCluster.actual(control_snapshot)
        evaluation_actual = StaticCluster.actual(evaluation_snapshot)
        self.pods[key] = {
            "control_window_start": {
                "by_service": control_actual,
                "cloud_edge": {
                    name: int(value["desired"]) for name, value in control_snapshot.items()
                },
                "total": int(sum(control_actual.values())),
            },
            "evaluation_window": {
                "by_service": evaluation_actual,
                "cloud_edge": {
                    name: int(value["desired"]) for name, value in evaluation_snapshot.items()
                },
                "total": int(sum(evaluation_actual.values())),
            },
            "decision_extra_by_service": dict(decision["extra"]),
        }
        write_json(self.paths["pods"], self.pods)

    def record_decision(self, epoch, value):
        self.summary.setdefault("decisions", {})[self.epoch_key(epoch)] = value
        write_json(self.paths["summary"], self.summary)

    def record_timing(self, epoch, value):
        self.summary.setdefault("epoch_timing", {})[self.epoch_key(epoch)] = value
        write_json(self.paths["summary"], self.summary)

    def record_resource(self, epoch, value):
        self.resource[self.epoch_key(epoch)] = value
        write_json(self.paths["resource"], self.resource)

def _sample_window(root, start, end, cfg, method_name, network_delay_ms,
                   hard_min_successful_traces=None):
    """Collect one fixed wall-clock window with static protocol safeguards."""
    collect_started = time.monotonic()
    time.sleep(cfg.jaeger_settle_seconds)
    settle_finished = time.monotonic()
    processed = {}
    errors = {}
    query_stats = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            task: pool.submit(
                task_sample,
                root,
                task,
                start,
                end,
                cfg,
                method_name,
                network_delay_ms,
                hard_min_successful_traces,
            )
            for task in TASKS
        }
        for task, future in futures.items():
            try:
                _, _, value = future.result()
                query_stats[task] = (value or {}).get("trace_query", {})
                if value and "processing_error" in value:
                    errors[task] = value["processing_error"]
                    value = None
                processed[task] = value
            except Exception as exc:
                errors[task] = repr(exc)
                query_stats[task] = {"error": repr(exc)}
                processed[task] = None

    query = {task.replace("/", ""): query_stats.get(task, {}) for task in TASKS}
    processing = {
        task.replace("/", ""): (
            processed[task]["trace_processing"]
            if processed.get(task)
            else {"error": errors.get(task, "No usable successful traces")}
        )
        for task in TASKS
    }
    delays = {
        task.replace("/", ""): (
            processed[task]["delay"]
            if processed.get(task)
            else {
                "average": None,
                "normal": None,
                "tail": None,
                "sla": None,
                "error": errors.get(task, "No usable successful traces"),
            }
        )
        for task in TASKS
    }
    sample = {
        "complete": not errors and all(processed.get(task) for task in TASKS),
        "errors": errors,
        "query": query,
        "processing": processing,
        "delays": delays,
        "latencies": {
            task.replace("/", ""): value["latencies_us"]
            for task, value in processed.items()
            if value
        },
        "processed": processed,
        "duration_parts": {
            "jaeger_index_wait_seconds": settle_finished - collect_started,
            "trace_query_and_processing_seconds": time.monotonic() - settle_finished,
            "trace_pipeline_total_seconds": time.monotonic() - collect_started,
        },
    }
    return sample

def _control_inputs(root, sample, method_name, weight, network_delay_ms):
    if not sample["complete"]:
        raise RuntimeError("Incomplete control Trace sample: " + repr(sample["errors"]))
    queue_raw = {
        task.replace("/", ""): sample["processed"][task]["queue"] for task in TASKS
    }
    tail_raw = {
        task.replace("/", ""): sample["processed"][task]["tail_queue"] for task in TASKS
    }
    queues = transform_queue_estimation(queue_raw)
    control_average_sla, control_tail_sla = control_sla_paths(
        root, network_delay_ms
    )
    average_excess = filter_nan_from_dict(
        transform_queue_estimation(
            calculate_ave_latency_vio(
                pd.DataFrame(queues).T.fillna("/"),
                str(control_average_sla),
            )
        )
    )
    tail_excess = filter_nan_from_dict(
        transform_queue_estimation(
            calculate_tail_latency_vio(
                pd.DataFrame(tail_raw).fillna("/"),
                str(control_tail_sla),
            )
        )
    )
    if set(queues) != set(SERVICES):
        raise RuntimeError(
            "Missing/extra measured service; refusing partial allocation: " + repr(list(queues))
        )
    if method_name == "propsla":
        blocking = queueflower_blocking_diagnostics(queues, average_excess, tail_excess, weight)
    else:
        from pid_v3_allocation import blocking_inputs

        blocking = blocking_inputs(
            list(queues), queues, average_excess, tail_excess, weight, INITIAL_ACTUAL
        )
    blocking_record = {
        "blocking_per_node_middle": blocking,
        "total_blocking_middle": sum(blocking.values()),
        "average_sla_excess": average_excess,
        "tail_sla_excess": tail_excess,
    }
    return queues, average_excess, tail_excess, blocking_record

def _wait_while_running(deadline, process, tolerance=1.0):
    while time.monotonic() < deadline:
        returncode = process.poll()
        if returncode is not None:
            early = deadline - time.monotonic()
            if early > tolerance:
                raise RuntimeError(
                    "Load generator exited %.2fs before its fixed stage boundary (returncode=%s)"
                    % (early, returncode)
                )
            return
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
