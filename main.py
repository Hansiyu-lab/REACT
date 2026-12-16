"""Unified entry point for the paper's static and dynamic experiments.

main.py owns the two timelines. WorkloadGenerator owns wrk processes;
Basline_methods owns method dispatch and persistent controller state;
experiment_support owns common observations, placement, and result recording.
"""
import argparse
import contextlib
from dataclasses import asdict, dataclass
import datetime as dt
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np

from react_config import REACT_CONFIG, get_react_config
from Basline_methods import (STATIC_METHODS, DYNAMIC_METHODS, create_method,
                             validate_method)
from workloadGenerator import WorkloadGenerator
from pema_baseline import PEMAConfig
from experiment_state import (ExperimentStateManager, STATE_PROTOCOL,
                              default_snapshot_root)
from experiment_support import (
    SERVICES, EDGE_LIMITS, INITIAL_ACTUAL, AVERAGE_WEIGHTS, RAW_TRACE_BASELINES,
    AggregateResults, DynamicResults, ResourceSampler, StaticCluster, Tee,
    configured_network_delay_ms, control_sla_paths, evaluation_sla_path,
    pema_feedback, workload_profile, deployment_plan, deployment_plan_unbounded,
    collect_epoch, wait_until, utcnow, _sample_window, _control_inputs,
    _wait_while_running,
)

ROOT = Path(__file__).resolve().parent

@dataclass(frozen=True)
class CommonConfig:
    """Shared runtime settings; model parameters live in react_config.py."""
    init_timeout: int = 300
    trace_limit: int = 1200
    jaeger_sample_ratio: float = 0.03
    request_timeout: int = 20
    jaeger_settle_seconds: int = 10
    jaeger_query_attempts: int = 3
    jaeger_retry_seconds: int = 5
    jaeger_min_successful_traces: int = 20
    resource_sample_seconds: int = 15
    cpu_target: float = 0.6
    cpu_tolerance: float = 0.1
    downscale_window: int = 300


@dataclass(frozen=True)
class StaticConfig(CommonConfig):
    max_pods: int = REACT_CONFIG['stationary']['max_total_pods']
    epochs: int = 14
    rate: int = 800
    warmup_seconds: int = 60
    sample_seconds: int = 90
    epoch_seconds: int = REACT_CONFIG['stationary']['control_period']
    seed: int = 20261017

    def __post_init__(self):
        if self.trace_limit <= 0:
            raise ValueError('trace_limit must be positive')
        if not 0 < self.jaeger_sample_ratio <= 1:
            raise ValueError('jaeger_sample_ratio must be in (0, 1]')

    @property
    def extra_budget(self):
        return self.max_pods - len(SERVICES)

    @property
    def workload_seconds(self):
        return self.warmup_seconds + self.epochs * self.epoch_seconds

    def manifest(self):
        return dict(asdict(self), extra_budget=self.extra_budget,
                    measurement_seconds=self.epochs*self.epoch_seconds,
                    workload_seconds=self.workload_seconds)


@dataclass(frozen=True)
class DynamicConfig(CommonConfig):
    max_pods: int = REACT_CONFIG['non_stationary']['max_total_pods']
    epochs: int = 25
    stage_seconds: int = REACT_CONFIG['non_stationary']['control_period']
    control_sample_seconds: int = 90
    evaluation_start_seconds: int = REACT_CONFIG['non_stationary']['control_period'] - 90
    evaluation_seconds: int = 90
    # Control and evaluation use the same strict minimum sample requirement.
    jaeger_evaluation_hard_min_successful_traces: int = 20
    seed: int = 20261019

    def __post_init__(self):
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.control_sample_seconds <= 0:
            raise ValueError("control sample must be positive")
        if self.evaluation_start_seconds < self.control_sample_seconds:
            raise ValueError("evaluation cannot start before control sampling ends")
        if self.evaluation_seconds <= 0:
            raise ValueError("evaluation sample must be positive")
        if self.evaluation_start_seconds + self.evaluation_seconds != self.stage_seconds:
            raise ValueError("evaluation window must end at the fixed stage boundary")
        if self.max_pods < 8:
            raise ValueError("max_pods must leave one baseline Pod per service")
        if self.trace_limit <= 0:
            raise ValueError("trace_limit must be positive")
        if not 0 < self.jaeger_sample_ratio <= 1:
            raise ValueError("jaeger_sample_ratio must be in (0, 1]")
        if not (
            0
            < self.jaeger_evaluation_hard_min_successful_traces
            <= self.jaeger_min_successful_traces
        ):
            raise ValueError(
                "evaluation hard minimum must be positive and no greater than "
                "the Jaeger target minimum"
            )

    @property
    def extra_budget(self):
        return self.max_pods - 8

    @property
    def control_deadline_seconds(self):
        return self.evaluation_start_seconds

    @property
    def workload_seconds(self):
        return self.epochs * self.stage_seconds

    def manifest(self):
        return dict(
            asdict(self),
            extra_budget=self.extra_budget,
            control_deadline_seconds=self.control_deadline_seconds,
            workload_seconds=self.workload_seconds,
            timeline={
                "control_window": [0, self.control_sample_seconds],
                "control_and_scaling_deadline": self.control_deadline_seconds,
                "evaluation_window": [
                    self.evaluation_start_seconds,
                    self.stage_seconds,
                ],
            },
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='REACT static and dynamic experiments.')
    methods = tuple(dict.fromkeys(STATIC_METHODS + DYNAMIC_METHODS))
    parser.add_argument('test_name', choices=methods, help='Autoscaling method to evaluate.')
    parser.add_argument('-d', '--d', action='store_true',
                        help='Run the 25-stage dynamic QPS sequence; otherwise run a static workload.')
    parser.add_argument('-R', '--rate', type=int, default=None,
                        help='Stationary workload requests per second (default: 800).')
    parser.add_argument('--pod', type=int, default=None,
                        help='Legacy compatibility: static accepts 3; omit to use the common initial allocation.')
    parser.add_argument('--workload-profile', choices=('default',), default='default',
                        help='Common request mix: search/recommendation/reservation/login = 35/20/30/15 percent.')
    parser.add_argument('--check-static', action='store_true', help='Read-only static preflight.')
    parser.add_argument('--check-dynamic', action='store_true', help='Read-only dynamic preflight; requires -d.')
    args = parser.parse_args(argv)
    if args.check_static and args.d:
        parser.error('--check-static is only available for static experiments')
    if args.check_dynamic and not args.d:
        parser.error('--check-dynamic requires -d or --d')
    try:
        validate_method(args.test_name, dynamic=args.d)
    except ValueError as exc:
        parser.error(str(exc))
    if args.d and (args.rate is not None or args.pod is not None):
        parser.error('Dynamic experiments read input/pattern_4.csv; omit -R/--rate and --pod')
    if args.rate is not None and args.rate <= 0:
        parser.error('-R/--rate must be a positive integer')
    if not args.d and args.pod not in (None, 3):
        parser.error('The static protocol uses the common 32-Pod initial allocation; omit --pod')
    return args


def build_config(args, config=None):
    if config is None:
        config = get_react_config('non_stationary' if args.d else 'stationary')
    if args.d:
        return DynamicConfig(
            max_pods=config['max_total_pods'], stage_seconds=config['control_period'],
            evaluation_start_seconds=config['control_period'] - DynamicConfig.evaluation_seconds)
    # Static defaults: 800 QPS, 14 epochs, 60s warmup, fixed 180s epochs.
    return StaticConfig(
        max_pods=config['max_total_pods'], epoch_seconds=config['control_period'],
        rate=StaticConfig.rate if args.rate is None else args.rate)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    args = parse_args(argv)
    config = get_react_config('non_stationary' if args.d else 'stationary')
    cfg = build_config(args, config)
    weights = {name: list(config['weight']) for name in ('propsla', 'react')}
    if args.d:
        return run_dynamic(args, ROOT, weights, cfg, config=config)
    return run_static(args, ROOT, weights, cfg, config=config)


def validate_gca_deployment(target, diagnostics):
    """Check the reserve-then-+1 interface before any deployment is applied."""
    if 'global_capacity' not in diagnostics:
        return
    if (set(target) != set(SERVICES) or any(value < 1 for value in target.values())
            or sum(target.values()) != diagnostics['global_capacity']
            or sum(target.values()) != diagnostics['deployment_target_total_pods']):
        raise RuntimeError('Deployment target differs from the GCA total capacity')


def restore_uncapped_hpa_allocation(cluster, cfg, recorder):
    try:
        restored = cluster.apply_unbounded_extra(
            {service: INITIAL_ACTUAL[service] - 1 for service in SERVICES},
            time.monotonic() + cfg.init_timeout,
        )
        recorder.update_summary(
            uncapped_cpu_hpa_post_run_restore="completed",
            post_run_initial_allocation=restored,
        )
    except Exception as cleanup_exc:
        logging.exception("Unbounded HPA initial allocation restore failed")
        recorder.update_summary(
            uncapped_cpu_hpa_post_run_restore="failed",
            uncapped_cpu_hpa_post_run_restore_error=repr(cleanup_exc),
        )


def run_static(args, root, weights, cfg, *, config=None):
    config = get_react_config('stationary') if config is None else config
    root = Path(root).resolve()
    profile_name = getattr(args, 'workload_profile', 'default')
    profile = workload_profile(profile_name)
    workload_script = root / profile['script']
    network_delay_ms = configured_network_delay_ms()
    if type(cfg.rate) is not int or cfg.rate <= 0 or args.rate not in (None, cfg.rate):
        raise ValueError('Static rate must be a positive integer matching -R/--rate')
    if args.pod not in (None, 3):
        raise ValueError('Unified static protocol uses 24 extra + 8 baseline Pods; omit --pod')
    resources = json.loads((root/'input/resources.json').read_text())
    cluster = StaticCluster()
    report = cluster.preflight(
        root, resources,
        expected_jaeger_sample_ratio=cfg.jaeger_sample_ratio,
        workload_script=workload_script,
    )
    state_manager = ExperimentStateManager(
        namespace='hotel', snapshot_root=default_snapshot_root(root),
        core_api=cluster.core)
    try:
        report['state_snapshot'] = state_manager.validate_snapshots()
    except Exception as exc:
        report['errors'].append('Hotel state snapshot preflight failed: '+str(exc))
    report['ok'] = not report['errors']
    if args.check_static:
        print(json.dumps({'config': cfg.manifest(), 'react_config': config,
                          'method': args.test_name,
                          'global_pod_cap': None if args.test_name == 'uncapped_cpu_hpa' else cfg.max_pods,
                          'workload_profile': profile_name,
                          'workload_script': profile['script'],
                          'request_mix': profile['request_mix'],
                          'output_directory': profile['output_directory'],
                          'ok': report['ok'], 'errors': report['errors']},
                         ensure_ascii=False, indent=2))
        return 0 if report['ok'] else 2
    if not report['ok']:
        raise RuntimeError('Preflight failed; no workload or scaling started: '+ '; '.join(report['errors']))
    # Advisory process lock prevents two unified runs on node1 from racing.
    with (root/'.static_experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cluster.ensure_no_hpa()
        return execute_static(args, root, weights, cfg, cluster, report, state_manager,
                       network_delay_ms=network_delay_ms, profile=profile, config=config)


def execute_static(args, root, weights, cfg, cluster, report, state_manager,
            network_delay_ms=20, profile=None, *, config=None):
    config = get_react_config('stationary') if config is None else config
    profile_name = getattr(args, 'workload_profile', 'default')
    profile = profile or workload_profile('default')
    workload_script = root / profile['script']
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_prefix = os.environ.get('REACT_RUN_PREFIX', '')
    if (len(run_prefix) > 64 or any(char in run_prefix for char in ('/', '\\', '\x00'))):
        raise ValueError('REACT_RUN_PREFIX must be a plain directory-name prefix')
    folder = (root/'output_performance_data'/('%dms' % network_delay_ms)/
              profile['output_directory']/'静态负载'/args.test_name/
              (f'{run_prefix}{cfg.rate}QPS_{stamp}'))
    folder.mkdir(parents=True, exist_ok=False)
    recorder = AggregateResults(folder, stamp)
    uncapped_cpu_hpa = args.test_name == 'uncapped_cpu_hpa'
    plan_allocation = deployment_plan_unbounded if uncapped_cpu_hpa else deployment_plan
    apply_allocation = cluster.apply_unbounded_extra if uncapped_cpu_hpa else cluster.apply_extra
    source_files = list(root.glob('*.py')) + list((root/'ctrl').glob('*.py')) + [workload_script]
    input_files = [p for p in (root/'input').rglob('*') if p.is_file()]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files+input_files}
    evaluation_sla = evaluation_sla_path(root, network_delay_ms)
    evaluation_sla_relative = str(evaluation_sla.relative_to(root))
    control_average_sla, control_tail_sla = control_sla_paths(
        root, network_delay_ms)
    control_average_sla_relative = str(control_average_sla.relative_to(root))
    control_tail_sla_relative = str(control_tail_sla.relative_to(root))
    summary = {'status': 'initializing', 'output': str(folder),
        'method': args.test_name, 'config': cfg.manifest(),
        'react_config': config if args.test_name in ('react', 'react_wo_AC', 'AC_with_average', 'AC_with_propsla') else None,
        'gca_implementation': ('paper-total-capacity-v1' if args.test_name in
                               ('react', 'AC_with_average', 'AC_with_propsla') else None),
        'run_prefix': run_prefix,
        'workload_profile': profile_name,
        'workload_script': profile['script'],
        'request_mix': profile['request_mix'],
        'network_delay_one_way_ms': network_delay_ms,
        'weights': weights, 'source_and_input_sha256': hashes, 'initial_actual': INITIAL_ACTUAL,
        'edge_limits': EDGE_LIMITS, 'average_weights': AVERAGE_WEIGHTS,
        'global_pod_cap': None if uncapped_cpu_hpa else cfg.max_pods,
        'hpa_definition': (
            'The same CPU-ratio controller as capped_cpu_hpa, with only the global '
            'Pod cap removed. Per-service limits and edge-first placement still apply.'
            if uncapped_cpu_hpa else
            'CPU ratio baseline with global budget and edge-first placement; not native HPA'
        ),
        'pema_definition': {
            'parameters': PEMAConfig().manifest(),
            'resource_adaptation': ('Original continuous per-service CPU reduction is mapped to '
                'discrete replica reduction with fixed per-Pod resources, one-Pod minimum, '
                'global 32-Pod cap and common edge-first placement.'),
            'latency_feedback': ('Maximum across the four request classes of raw end-to-end '
                'p95 latency divided by that class SLA; ratio > 1 triggers RHDb rollback.'),
            'bottleneck_adaptation': ('Per-service CPU utilization is read from metrics-server. '
                'CPU throttling is unavailable there and is not fabricated.'),
        },
        'metrics_definition': 'Delay: successful sampled traces, max span duration, microseconds; SLA violation uses %s on unmodified end-to-end trace latency.' % evaluation_sla_relative,
        'control_sla_files': {
            'average': control_average_sla_relative,
            'tail': control_tail_sla_relative,
        },
        'evaluation_sla_file': evaluation_sla_relative,
        'blocking_processing': ('Raw end-to-end trace processing; communication delay retained for standalone baselines.'
            if args.test_name in RAW_TRACE_BASELINES else
            'Cross-region RTT subtraction %dus (= 2 x %dms one-way); negative residuals summarized per epoch and clamped to 0; no positive floor.'
            % (2 * network_delay_ms * 1000, network_delay_ms)),
        'timing': '90s observation, 10s Jaeger indexing grace, bounded retries and control within a 180s fixed start-to-start epoch; last epoch has no subsequent scaling.',
        'output_layout': 'Exactly six timestamped data files plus run.log and workload.log; no per-epoch directories.',
        'result_files': recorder.manifest(),
        'initialization': ('Normalize the common 32-Pod core allocation, restore '
            'the six MongoDB databases from the validated V5.0 seed snapshot, '
            'and flush the three Memcached services before wrk starts. No reset '
            'occurs between epochs.'),
        'state_protocol': STATE_PROTOCOL,
        'state_snapshot_preflight': report.get('state_snapshot'),
        'post_run': (
            'Restore the common initial allocation after uncapped HPA.'
            if uncapped_cpu_hpa else
            'Leave final core allocation for inspection; next run resets common initial allocation.'
        ),
        'preflight': {key: report.get(key) for key in ('ok', 'errors', 'checked_at',
            'expected_network_delay_one_way_ms', 'network_note')},
        'created_at': utcnow(), 'completed_epochs': 0}
    recorder.set_summary(summary)
    print('Static experiment output:', folder, flush=True)
    process = None
    workload = WorkloadGenerator(script=workload_script)
    sampler = ResourceSampler(cluster, cfg.resource_sample_seconds)
    old_handlers = {}
    completed = 0
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Received signal '+str(signum))
    with (folder/'run.log').open('w', encoding='utf-8') as log, (folder/'workload.log').open('w', encoding='utf-8') as workload_log:
        handler = logging.StreamHandler(log)
        logging.getLogger().addHandler(handler)
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                old_handlers[sig] = signal.signal(sig, interrupted)
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                random.seed(cfg.seed)
                np.random.seed(cfg.seed)
                initial = cluster.apply_extra({s: INITIAL_ACTUAL[s]-1 for s in SERVICES}, time.monotonic()+cfg.init_timeout)
                recorder.update_summary(initial_allocation=initial)
                initial_state = state_manager.restore_and_verify()
                recorder.update_summary(initial_database_and_cache_state=initial_state)
                weight = weights['propsla'] if args.test_name == 'propsla' else weights['react']
                method = create_method(args.test_name, weights, cfg, config=config)
                # Slight duration guard prevents natural wrk exit racing the final timer.
                # The parent stops the process at the fixed protocol endpoint.
                run = workload.generate_stationary(
                    duration_seconds=cfg.workload_seconds + 5,
                    rate=cfg.rate, log_file=workload_log)
                process, command = run.process, run.command
                start_mono, start_wall = run.start_mono, run.start_wall
                recorder.update_summary(status='running', workload_pid=process.pid,
                    workload_command=command, load_start_unix=start_wall,
                    scheduled_load_end_unix=start_wall+cfg.workload_seconds)
                sampler.start()
                wait_until(start_mono+cfg.warmup_seconds, process)
                measured_start = start_mono+cfg.warmup_seconds
                for epoch in range(1, cfg.epochs+1):
                    epoch_start = measured_start+(epoch-1)*cfg.epoch_seconds
                    epoch_end = epoch_start+cfg.epoch_seconds
                    wait_until(epoch_start, process)
                    sampler.sample()
                    observed = cluster.snapshot()
                    if not cluster.stable(observed):
                        raise RuntimeError('Unstable allocation at measurement start')
                    current_actual = cluster.actual(observed)
                    if (any(v < 1 for v in current_actual.values()) or
                            (not uncapped_cpu_hpa and sum(current_actual.values()) > cfg.max_pods)):
                        raise RuntimeError('Observed allocation violates Pod budget/minimum')
                    recorder.record_pods(epoch, observed, current_actual)
                    window_start = start_wall+(epoch_start-start_mono)
                    wait_until(epoch_start+cfg.sample_seconds, process)
                    q, av, tail, delays, duration_parts = collect_epoch(
                        root, recorder, epoch, window_start,
                        window_start+cfg.sample_seconds, cfg, weight)
                    pema_ratio = None
                    pema_latency_diagnostics = None
                    if args.test_name == 'pema':
                        latency_record = recorder.latencies[recorder.epoch_key(epoch)]
                        pema_ratio, pema_latency_diagnostics = pema_feedback(
                            root, latency_record, network_delay_ms)
                    cpu_started = time.monotonic()
                    cpu, cpu_rows = cluster.cpu_observation()
                    duration_parts['hpa_cpu_observation_seconds'] = time.monotonic()-cpu_started
                    # All methods save a last observation without an unmeasured final adjustment.
                    decision = {'status': 'last_epoch_no_adjustment'}
                    duration_parts['algorithm_decision_seconds'] = 0.
                    duration_parts['scaling_and_readiness_seconds'] = 0.
                    if epoch < cfg.epochs:
                        decision_started = time.monotonic()
                        extra, diagnostics = method.decide(
                            q, av, tail, current_actual, cpu, time.monotonic(),
                            pema_ratio=pema_ratio)
                        if pema_latency_diagnostics is not None:
                            diagnostics['latency_feedback'] = pema_latency_diagnostics
                        target, split = plan_allocation(extra)
                        validate_gca_deployment(target, diagnostics)
                        duration_parts['algorithm_decision_seconds'] = time.monotonic()-decision_started
                        decision = {'status': 'planned', 'extra': extra, 'actual': target,
                                    'cloud_edge_plan': split, 'diagnostics': diagnostics,
                                    'applies_to': 'next_epoch_not_current_delay'}
                        recorder.record_decision(epoch, decision)
                        scaling_started = time.monotonic()
                        applied = apply_allocation(extra, epoch_end)
                        duration_parts['scaling_and_readiness_seconds'] = time.monotonic()-scaling_started
                        decision.update(status='applied', applied=applied)
                    recorder.record_decision(epoch, decision)
                    duration_parts['control_after_observation_seconds'] = (
                        time.monotonic()-(epoch_start+cfg.sample_seconds))
                    if time.monotonic() > epoch_end:
                        raise TimeoutError('Epoch processing exceeded common 180s schedule')
                    wait_until(epoch_end, process)
                    sampler.sample()
                    duration_parts['epoch_wall_clock_seconds'] = time.monotonic()-epoch_start
                    recorder.record_resource(
                        epoch, sampler.summarize(epoch_start, epoch_end, duration_parts))
                    completed = epoch
                    recorder.update_summary(completed_epochs=completed)
                    print('Completed epoch', epoch, '/', cfg.epochs, flush=True)
                recorder.update_summary(status='completed', completed_epochs=completed)
        except BaseException as exc:
            recorder.update_summary(status='failed', reason=repr(exc), completed_epochs=completed)
            logging.exception('Static experiment stopped; partial output retained')
            raise
        finally:
            workload.stop_workload()
            sampler.stop()
            if uncapped_cpu_hpa:
                restore_uncapped_hpa_allocation(cluster, cfg, recorder)
            final = {'finished_at': utcnow(),
                     'workload_returncode': process.returncode if process else None}
            if process:
                final['actual_load_lifetime_seconds'] = time.monotonic()-start_mono
            recorder.update_summary(**final)
            for sig, old in old_handlers.items():
                signal.signal(sig, old)
            logging.getLogger().removeHandler(handler)
    return 0


def run_dynamic(args, root, weights, cfg, *, config=None):
    config = get_react_config('non_stationary') if config is None else config
    root = Path(root).resolve()
    profile = workload_profile(args.workload_profile)
    if args.test_name not in DYNAMIC_METHODS:
        raise ValueError("Unified dynamic protocol supports only " + repr(DYNAMIC_METHODS))
    if args.rate is not None or args.pod is not None:
        raise ValueError(
            "Unified dynamic protocol reads input/pattern_4.csv and fixes 24 extra + 8 baseline Pods; omit -R/--rate and --pod"
        )
    rates = WorkloadGenerator.load_dynamic_pattern(root / "input/pattern_4.csv", cfg.epochs)
    network_delay_ms = configured_network_delay_ms()
    resources = json.loads(
        (root / "input/resources.json").read_text(encoding="utf-8")
    )
    cluster = StaticCluster()
    report = cluster.preflight(
        root, resources,
        expected_jaeger_sample_ratio=cfg.jaeger_sample_ratio,
    )
    state_manager = ExperimentStateManager(
        namespace="hotel", snapshot_root=default_snapshot_root(root),
        core_api=cluster.core)
    try:
        report["state_snapshot"] = state_manager.validate_snapshots()
    except Exception as exc:
        report["errors"].append("Hotel state snapshot preflight failed: " + str(exc))
    for required in (root / profile["script"], root / "input/pattern_4.csv"):
        if not required.is_file():
            report["errors"].append("Missing file: " + str(required.relative_to(root)))
    report["ok"] = not report["errors"]
    if getattr(args, "check_dynamic", False):
        print(
            json.dumps(
                {
                    "config": cfg.manifest(),
                    "react_config": config,
                    "rates": rates,
                    "workload_profile": args.workload_profile,
                    "request_mix": profile["request_mix"],
                    "ok": report["ok"],
                    "errors": report["errors"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if report["ok"] else 2
    if not report["ok"]:
        raise RuntimeError(
            "Preflight failed; no workload or scaling started: " + "; ".join(report["errors"])
        )
    # Holding the static lock also prevents a static and dynamic run from racing.
    with (root / ".static_experiment.lock").open("a") as common_lock, (
        root / ".dynamic_experiment.lock"
    ).open("a") as dynamic_lock:
        fcntl.flock(common_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(dynamic_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cluster.ensure_no_hpa()
        return execute_dynamic(
            args, root, weights, cfg, rates, cluster, report, network_delay_ms,
            profile, state_manager, config=config
        )


def execute_dynamic(
    args, root, weights, cfg, rates, cluster, report, network_delay_ms, profile,
    state_manager, *, config=None
):
    config = get_react_config('non_stationary') if config is None else config
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_root = profile["output_directory"]
    if output_root:
        folder = (
            root / "output_performance_data" / ("%dms" % network_delay_ms)
            / output_root / "动态负载"
            / args.test_name / ("pattern_4_" + stamp)
        )
    else:
        folder = (
            root
            / "output_performance_data"
            / ("%dms" % network_delay_ms)
            / "动态负载"
            / args.test_name
            / ("pattern_4_" + stamp)
        )
    folder.mkdir(parents=True, exist_ok=False)
    recorder = DynamicResults(folder, stamp)
    workload_script = root / profile["script"]
    source_files = list(root.glob("*.py")) + list((root / "ctrl").glob("*.py")) + [
        workload_script
    ]
    input_files = [path for path in (root / "input").rglob("*") if path.is_file()]
    hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files + input_files
    }
    weight = weights["propsla"] if args.test_name == "propsla" else weights["react"]
    evaluation_sla = evaluation_sla_path(root, network_delay_ms)
    evaluation_sla_relative = str(evaluation_sla.relative_to(root))
    control_average_sla, control_tail_sla = control_sla_paths(
        root, network_delay_ms
    )
    control_average_sla_relative = str(control_average_sla.relative_to(root))
    control_tail_sla_relative = str(control_tail_sla.relative_to(root))
    uncapped_cpu_hpa = args.test_name == "uncapped_cpu_hpa"
    summary = {
        "status": "initializing",
        "output": str(folder),
        "method": args.test_name,
        "react_config": config if args.test_name in ('react', 'react_wo_AC', 'gca_average', 'gca_propsla') else None,
        "config": cfg.manifest(),
        "gca_implementation": ("paper-total-capacity-v1" if args.test_name in
                               ("react", "gca_average", "gca_propsla") else None),
        "target_qps_by_epoch": rates,
        "workload_profile": args.workload_profile,
        "workload_script": str(workload_script.relative_to(root)),
        "request_mix": profile["request_mix"],
        "network_delay_one_way_ms": network_delay_ms,
        "weights": weights,
        "source_and_input_sha256": hashes,
        "initial_actual": INITIAL_ACTUAL,
        "global_pod_cap": None if uncapped_cpu_hpa else cfg.max_pods,
        "edge_limits": EDGE_LIMITS,
        "average_weights": AVERAGE_WEIGHTS,
        "hpa_definition": (
            "The same epoch-level, eight-service CPU-ratio HPA as capped_cpu_hpa: 60% target, 10% tolerance, 300s downscale recommendation window, one baseline Pod per service and edge-first placement. Only the global 32-Pod projection is removed; each service retains the existing edge limit plus at most 30 cloud Pods."
            if uncapped_cpu_hpa else
            "CPU ratio baseline with 60% target, global 32-Pod budget and edge-first placement; not independent native HPAs"
        ),
        "pema_definition": {
            "parameters": PEMAConfig().manifest(),
            "resource_adaptation": (
                "Original continuous per-service CPU reduction is mapped to "
                "discrete replica reduction with fixed per-Pod resources, one-Pod "
                "minimum, global 32-Pod cap and common edge-first placement."
            ),
            "workload_adaptation": (
                "Paper-described pseudo-parallel PEMA state is maintained in fixed "
                "100-RPS ranges; RHDb rollback and exploration stay within a range."
            ),
            "latency_feedback": (
                "Maximum across four request classes of raw end-to-end p95 latency "
                "divided by that class SLA; ratio > 1 triggers RHDb rollback."
            ),
            "bottleneck_adaptation": (
                "Per-service CPU utilization is read from metrics-server. CPU "
                "throttling is unavailable there and is not fabricated."
            ),
        },
        "ablation_definition": {
            "react_wo_AC": (
                "REACT with GCA disabled; fixed total capacity from max_total_pods "
                "and the same stateful CASC, control observations and deployment path as react"
            ),
            "uncapped_cpu_hpa": "capped_cpu_hpa with only the global Pod-budget projection removed",
            "gca_average": (
                "Shared REACT GCA with the same RTT-corrected control observations "
                "as static AC_with_average, plus Average/WSA allocation"
            ),
            "gca_propsla": (
                "Shared REACT GCA plus PropSLA allocation; both consume the same "
                "RTT-corrected observations as static AC_with_propsla"
            ),
        }.get(args.test_name),
        "metrics_definition": "Only the final 90s evaluation window is reported as performance. It uses successful raw end-to-end traces, max span duration, microseconds; SLA violation uses %s." % evaluation_sla_relative,
        "control_sla_files": {
            "average": control_average_sla_relative,
            "tail": control_tail_sla_relative,
        },
        "evaluation_sla_file": evaluation_sla_relative,
        "control_trace_processing": (
            "Raw QueueFlower processing; communication delay retained."
            if args.test_name in RAW_TRACE_BASELINES
            else "Cross-region RTT subtraction %dus (= 2 x %dms one-way); negative residuals recorded and clamped to 0; no positive floor."
            % (2 * network_delay_ms * 1000, network_delay_ms)
        ),
        "evaluation_trace_processing": "Raw end-to-end traces for every method; no RTT subtraction.",
        "timing": "Per rate: 0-90s control observation; decision and stable edge-first allocation required by 160s; 160-250s final performance evaluation. Evaluation queries use fixed past timestamps and may finish just after the next workload stage starts.",
        "result_files": recorder.manifest(),
        "initialization": (
            "Normalize the common 32-Pod core allocation, restore the six "
            "MongoDB databases from the validated V5.0 seed snapshot, and "
            "flush the three Memcached services before the first workload "
            "stage. No reset occurs between epochs."
        ),
        "state_protocol": STATE_PROTOCOL,
        "state_snapshot_preflight": report.get("state_snapshot"),
        "preflight": {
            key: report.get(key)
            for key in (
                "ok",
                "errors",
                "checked_at",
                "expected_network_delay_one_way_ms",
                "network_note",
            )
        },
        "created_at": utcnow(),
        "completed_epochs": 0,
    }
    recorder.set_summary(summary)
    print("Dynamic experiment output:", folder, flush=True)

    process = None
    workload = WorkloadGenerator(script=workload_script)
    sampler = ResourceSampler(cluster, cfg.resource_sample_seconds)
    method = create_method(args.test_name, weights, cfg, dynamic=True, config=config)
    old_handlers = {}
    completed = 0
    start_mono = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Received signal " + str(signum))

    with (folder / "run.log").open("w", encoding="utf-8") as log, (
        folder / "workload.log"
    ).open("w", encoding="utf-8") as workload_log:
        handler = logging.StreamHandler(log)
        logging.getLogger().addHandler(handler)
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                old_handlers[sig] = signal.signal(sig, interrupted)
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(
                Tee(sys.stderr, log)
            ):
                random.seed(cfg.seed)
                np.random.seed(cfg.seed)
                initial = cluster.apply_extra(
                    {service: INITIAL_ACTUAL[service] - 1 for service in SERVICES},
                    time.monotonic() + cfg.init_timeout,
                )
                recorder.update_summary(initial_allocation=initial)
                initial_state = state_manager.restore_and_verify()
                recorder.update_summary(
                    initial_database_and_cache_state=initial_state
                )
                sampler.start()
                run = workload.generate_nonstationary(
                    rates=rates, stage_seconds=cfg.stage_seconds,
                    expected_epochs=cfg.epochs, log_file=workload_log)
                process, command = run.process, run.command
                start_mono, start_wall = run.start_mono, run.start_wall
                recorder.update_summary(
                    status="running",
                    workload_pid=process.pid,
                    first_load_start_unix=start_wall,
                    workload_command_template=command,
                )

                for epoch in range(1, cfg.epochs + 1):
                    rate = rates[epoch - 1]
                    stage_start_mono = start_mono
                    stage_start_wall = start_wall
                    stage_end_mono = stage_start_mono + cfg.stage_seconds
                    control_end_mono = stage_start_mono + cfg.control_sample_seconds
                    evaluation_start_mono = stage_start_mono + cfg.evaluation_start_seconds
                    duration_parts = {"target_qps": rate}

                    control_snapshot = cluster.snapshot()
                    if not cluster.stable(control_snapshot):
                        raise RuntimeError("Unstable allocation at control-window start")
                    control_actual = cluster.actual(control_snapshot)
                    if any(value < 1 for value in control_actual.values()):
                        raise RuntimeError("A core service has no Pod at control-window start")
                    if not uncapped_cpu_hpa and sum(control_actual.values()) > cfg.max_pods:
                        raise RuntimeError("Control-window allocation violates Pod budget/minimum")

                    _wait_while_running(control_end_mono, process)
                    control_sample = _sample_window(
                        root,
                        stage_start_wall,
                        stage_start_wall + cfg.control_sample_seconds,
                        cfg,
                        args.test_name,
                        network_delay_ms,
                    )
                    if not control_sample["complete"]:
                        recorder.record_control(epoch, control_sample)
                        raise RuntimeError(
                            "Incomplete control Trace sample: "
                            + repr(control_sample["errors"])
                        )
                    queues, average_excess, tail_excess, blocking = _control_inputs(
                        root, control_sample, args.test_name, weight,
                        network_delay_ms,
                    )
                    recorder.record_control(epoch, control_sample, blocking)
                    duration_parts.update(
                        {
                            "control_" + key: value
                            for key, value in control_sample["duration_parts"].items()
                        }
                    )

                    cpu_started = time.monotonic()
                    cpu, cpu_rows = cluster.cpu_observation()
                    duration_parts["hpa_cpu_observation_seconds"] = (
                        time.monotonic() - cpu_started
                    )
                    decision_started = time.monotonic()
                    pema_ratio = None
                    pema_latency_diagnostics = None
                    if args.test_name == "pema":
                        pema_ratio, pema_latency_diagnostics = pema_feedback(
                            root, control_sample["latencies"], network_delay_ms
                        )
                    extra, diagnostics = method.decide(
                        queues,
                        average_excess,
                        tail_excess,
                        control_actual,
                        cpu,
                        time.monotonic(),
                        rate,
                        pema_ratio=pema_ratio,
                    )
                    if pema_latency_diagnostics is not None:
                        diagnostics["latency_feedback"] = pema_latency_diagnostics
                    target, split = (
                        deployment_plan_unbounded(extra)
                        if uncapped_cpu_hpa else deployment_plan(extra)
                    )
                    validate_gca_deployment(target, diagnostics)
                    duration_parts["algorithm_decision_seconds"] = (
                        time.monotonic() - decision_started
                    )
                    decision = {
                        "status": "planned",
                        "target_qps": rate,
                        "extra": extra,
                        "actual": target,
                        "cloud_edge_plan": split,
                        "diagnostics": diagnostics,
                        "derived_from": "current_epoch_control_window_0_90s",
                        "evaluated_in": "current_epoch_evaluation_window_160_250s",
                    }
                    recorder.record_decision(epoch, decision)
                    scaling_started = time.monotonic()
                    applied = (
                        cluster.apply_unbounded_extra(extra, evaluation_start_mono)
                        if uncapped_cpu_hpa else cluster.apply_extra(extra, evaluation_start_mono)
                    )
                    duration_parts["scaling_and_readiness_seconds"] = (
                        time.monotonic() - scaling_started
                    )
                    decision.update(status="applied", applied=applied)
                    recorder.record_decision(epoch, decision)

                    _wait_while_running(evaluation_start_mono, process)
                    evaluation_snapshot = cluster.snapshot()
                    if not cluster.stable(evaluation_snapshot, split):
                        raise RuntimeError("Allocation not stable at evaluation-window start")
                    evaluation_actual = cluster.actual(evaluation_snapshot)
                    if any(value < 1 for value in evaluation_actual.values()):
                        raise RuntimeError("A core service has no Pod at evaluation-window start")
                    if evaluation_actual != target:
                        raise RuntimeError("Evaluation allocation differs from the HPA decision")
                    if not uncapped_cpu_hpa and sum(evaluation_actual.values()) > cfg.max_pods:
                        raise RuntimeError("Evaluation allocation differs from the bounded decision")
                    recorder.record_pods(
                        epoch, control_snapshot, evaluation_snapshot, decision
                    )

                    _wait_while_running(stage_end_mono, process)
                    workload_returncode = workload.finish_stage()
                    actual_stage_end_mono = time.monotonic()
                    workload_log.write(
                        "[%s] EPOCH %d END returncode=%d\n"
                        % (dt.datetime.now().isoformat(), epoch, workload_returncode)
                    )
                    workload_log.flush()

                    # Start the next QPS immediately.  The fixed Jaeger query below
                    # only reads the completed evaluation window and cannot mix in
                    # traces from this newly-started stage.
                    next_start_gap = None
                    if epoch < cfg.epochs:
                        run = workload.advance_stage()
                        process, command = run.process, run.command
                        start_mono, start_wall = run.start_mono, run.start_wall
                        next_start_gap = start_mono - stage_end_mono
                    else:
                        process = None

                    evaluation_sample = _sample_window(
                        root,
                        stage_start_wall + cfg.evaluation_start_seconds,
                        stage_start_wall + cfg.stage_seconds,
                        cfg,
                        "average",  # Forces raw, non-RTT-subtracted processing.
                        network_delay_ms,
                        # Evaluation robustness only. Control windows above retain
                        # the strict target so algorithm decisions never use a
                        # below-target Trace sample.
                        cfg.jaeger_evaluation_hard_min_successful_traces,
                    )
                    recorder.record_evaluation(epoch, evaluation_sample)
                    if not evaluation_sample["complete"]:
                        raise RuntimeError(
                            "Incomplete evaluation Trace sample: "
                            + repr(evaluation_sample["errors"])
                        )
                    duration_parts.update(
                        {
                            "evaluation_" + key: value
                            for key, value in evaluation_sample["duration_parts"].items()
                        }
                    )
                    duration_parts["workload_stage_seconds"] = (
                        actual_stage_end_mono - stage_start_mono
                    )
                    duration_parts["next_stage_start_gap_seconds"] = next_start_gap
                    duration_parts["post_stage_evaluation_query_seconds"] = (
                        time.monotonic() - actual_stage_end_mono
                    )
                    sampler.sample()
                    recorder.record_resource(
                        epoch,
                        sampler.summarize(
                            stage_start_mono, actual_stage_end_mono, duration_parts
                        ),
                    )
                    recorder.record_timing(
                        epoch,
                        {
                            "target_qps": rate,
                            "load_start_unix": stage_start_wall,
                            "control_window_unix": [
                                stage_start_wall,
                                stage_start_wall + cfg.control_sample_seconds,
                            ],
                            "evaluation_window_unix": [
                                stage_start_wall + cfg.evaluation_start_seconds,
                                stage_start_wall + cfg.stage_seconds,
                            ],
                            "actual_load_lifetime_seconds": actual_stage_end_mono
                            - stage_start_mono,
                            "next_stage_start_gap_seconds": next_start_gap,
                        },
                    )
                    completed = epoch
                    recorder.update_summary(completed_epochs=completed)
                    print("Completed dynamic epoch", epoch, "/", cfg.epochs, flush=True)

                recorder.update_summary(status="completed", completed_epochs=completed)
        except BaseException as exc:
            recorder.update_summary(
                status="failed", reason=repr(exc), completed_epochs=completed
            )
            logging.exception("Dynamic experiment stopped; partial output retained")
            raise
        finally:
            workload.stop_workload()
            sampler.stop()
            if uncapped_cpu_hpa:
                restore_uncapped_hpa_allocation(cluster, cfg, recorder)
            elif args.test_name in ("gca_average", "gca_propsla"):
                try:
                    restored = cluster.apply_extra(
                        {service: INITIAL_ACTUAL[service] - 1 for service in SERVICES},
                        time.monotonic() + cfg.init_timeout
                    )
                    recorder.update_summary(**{
                        args.test_name + "_post_run_restore": "completed",
                        "post_run_initial_allocation": restored,
                    })
                except Exception as cleanup_exc:
                    logging.exception("GCA ablation initial allocation restore failed")
                    recorder.update_summary(**{
                        args.test_name + "_post_run_restore": "failed",
                        args.test_name + "_post_run_restore_error": repr(cleanup_exc),
                    })
            recorder.update_summary(finished_at=utcnow())
            for sig, old in old_handlers.items():
                signal.signal(sig, old)
            logging.getLogger().removeHandler(handler)
    return 0


if __name__ == '__main__':
    # Preserve preflight/CLI exit status. All experiment dispatch is above.
    sys.exit(main())
