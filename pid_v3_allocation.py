"""CASC validation, stateful PID updates and integer Pod allocation.

Array order always follows the caller's service list.
"""
import warnings
import numpy as np
from ctrl.pid import PID


def blocking_inputs(nodes1, queues, average, tail, weight, previous_counts):
    """Allow padded SLA columns; require metrics only for observed service flows."""
    if not nodes1 or set(nodes1) != set(previous_counts):
        raise ValueError("PID requires measurements for every controlled service")
    weights = np.asarray(weight, dtype=float)
    if weights.shape != (3,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("PID metric weights must be three finite nonnegative values")
    blocking = {}
    for node in nodes1:
        flows = queues[node]
        if not flows:
            raise ValueError(f"No observed flows for {node}")
        totals = []
        for source in (queues, average, tail):
            if node not in source or not set(flows).issubset(source[node]):
                raise ValueError(f"Missing observed-flow measurement for {node}")
            values = np.asarray([source[node][flow] for flow in flows], dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Nonfinite measurement for {node}")
            # A request below SLA must not cancel another request's violation.
            totals.append(float(np.maximum(values, 0.0).sum()))
        blocking[node] = float(np.dot(weights, totals))
    if not np.all(np.isfinite(list(blocking.values()))):
        raise ValueError("PID blocking overflow")
    return blocking


def allocate_actual_pods(nodes1, candidates, final_total_capacity, blocking):
    """Eq. (21): reserve one per service, then allocate the remaining budget.

    Counts here include the reservations. The caller returns counts minus one;
    the deployment adapter adds that same reservation back exactly once.
    """
    n = len(nodes1)
    capacity = int(final_total_capacity)
    if capacity != final_total_capacity or capacity < n:
        raise ValueError("Actual Pod budget must be an integer >= service count")
    candidates = np.asarray(candidates, dtype=float)
    blocking = np.asarray(blocking, dtype=float)
    if candidates.shape != (n,) or blocking.shape != (n,):
        raise ValueError("Allocation dimension mismatch")
    if (not np.all(np.isfinite(candidates)) or np.any(candidates <= 0)
            or not np.all(np.isfinite(blocking)) or np.any(blocking < 0)):
        raise ValueError("Invalid allocation values")
    ratios = candidates / candidates.sum()
    allocatable_capacity = capacity - n
    desired = ratios * allocatable_capacity
    # Avoid an exactly integral quota losing one Pod to floating-point noise.
    close = np.abs(desired - np.rint(desired)) < 1e-10
    desired[close] = np.rint(desired[close])
    counts = 1 + np.floor(desired).astype(int)
    remaining = capacity - int(counts.sum())
    if remaining < 0:
        raise ValueError("Allocation exceeded its budget")
    if remaining:
        remainder_weights = blocking / blocking.sum() if blocking.sum() > 0 else ratios
        quotas = remaining * remainder_weights
        extras = np.floor(quotas).astype(int)
        left = remaining - int(extras.sum())
        # Rank indices only; do not reorder any service/value arrays.
        ranked = sorted(range(n), key=lambda i: (-(quotas[i] - extras[i]), nodes1[i]))
        for i in ranked[:left]:
            extras[i] += 1
        counts += extras
    if np.any(counts < 1) or int(counts.sum()) != capacity:
        raise ValueError("Invalid final Pod allocation")
    return counts, ratios


def control_counts(nodes1, tar_blocking, blocking_middle_array, previous_counts,
                   final_total_capacity, plant_model, state, k1=10, k2=100, b=30, dt=1.0, *, config=None):
    """Directly instantiate ctrl.pid.PID; retain its state across valid epochs."""
    from react_config import get_react_config, validate_react_config
    if config is None:
        config = get_react_config('non_stationary')
    validate_react_config(config)
    target = np.asarray(tar_blocking, dtype=float)
    measured = np.asarray(blocking_middle_array, dtype=float)
    counts = np.asarray([previous_counts[node] for node in nodes1], dtype=float)
    n = len(nodes1)
    if target.shape != (n,) or measured.shape != (n,):
        raise ValueError("PID blocking dimension mismatch")
    if (not np.all(np.isfinite(target)) or not np.all(np.isfinite(measured))
            or not np.all(np.isfinite(counts)) or np.any(counts < 1)
            or np.any(counts != np.floor(counts))):
        raise ValueError("Invalid PID inputs or previous actual Pod counts")
    if int(final_total_capacity) != final_total_capacity or final_total_capacity < n:
        raise ValueError("Invalid actual capacity")
    if state is None:
        warnings.warn("Pass pid_state={} once per experiment to preserve PID history", RuntimeWarning)
        state = {}
    if 'pid' not in state:
        cfg = PID.getConfig()(dt=dt, dim=n, Kp=config['Kp'], Ki=config['Ki'], Kd=config['Kd'],
                              u_min=-200.0, u_max=200.0)
        state['pid'] = PID(cfg)
        state['nodes'] = list(nodes1)
        # No artificial derivative kick on the first observation.
        state['pid'].last_error = (target - measured).copy()
    pid = state['pid']
    if set(state['nodes']) != set(nodes1):
        raise ValueError("Controlled service set changed during PID experiment")
    if state['nodes'] != nodes1:
        indices = [state['nodes'].index(node) for node in nodes1]
        # Rebind historical state by service name to THIS epoch's nodes1.
        # Never sort nodes1, targets, measurements or plant arrays.
        for name in ('u', 'error', 'last_error', 'error_diff', 'error_sum', 'anti_error',
                     'Kp', 'Ki', 'Kd', 'Kaw', 'Kf', 'u_min', 'u_max', 'ins_max_err'):
            setattr(pid, name, getattr(pid, name)[indices].copy())
        state['nodes'] = list(nodes1)
    # Keep fixed controller output limits across epochs.
    pid.u_min = np.full(n, -200.0)
    pid.u_max = np.full(n, 200.0)
    old_integral = pid.anti_error.copy()
    # Raw microsecond inputs: no blocking normalization.
    pid_output = pid(target, measured, anti_windup_method=2)
    # Eq. (19) consumes the PID output directly, using previous ACTUAL counts.
    # There is no sign inversion or equilibrium feed-forward in this path.
    candidate_unclipped = plant_model(counts, pid_output, k1, k2, b, dt)
    candidates = np.maximum(1.0, candidate_unclipped)
    actual, ratios = allocate_actual_pods(nodes1, candidates, final_total_capacity, measured)
    # Freeze new integral accumulation if final capacity/rounding prevents
    # the demanded direction. This does not undo P/D or the outer budget.
    error = target - measured
    # The direct plant has positive gain with respect to PID output. Freeze
    # integration only when allocation opposes its positive/negative correction.
    blocked = ((error > 0) & (actual <= counts)) | ((error < 0) & (actual >= counts))
    blocked &= (pid.anti_error - old_integral) * error > 0
    pid.anti_error[blocked] = old_integral[blocked]
    pid.error_sum = pid.anti_error.copy()
    pid.logger.i[-1] = pid.anti_error.copy()
    state['diagnostics'] = {
        'nodes1': list(nodes1), 'target_blocking_us': target.tolist(),
        'blocking_us': measured.tolist(), 'previous_actual_pods': counts.tolist(),
        'mapping_implementation': 'direct-pid-plant-equation19-v1',
        'mapping_parameters': {'k1': k1, 'k2': k2, 'b': b, 'model_dt': dt},
        'pid_output': pid_output.tolist(), 'plant_input': pid_output.tolist(),
        'candidate_unclipped_pods': candidate_unclipped.tolist(),
        'candidate_floor_active': (candidate_unclipped < 1.0).tolist(),
        'candidate_actual_pods': candidates.tolist(), 'candidate_ratios': ratios.tolist(),
        'final_total_capacity_actual': int(final_total_capacity),
        'actual_pods': dict(zip(nodes1, actual.tolist())),
        'integral': pid.anti_error.tolist(), 'allocation_integral_frozen': blocked.tolist(),
        'model_dt': dt,
    }
    return dict(zip(nodes1, actual.tolist()))


def read_actual_pod_counts(manager, nodes):
    """Read current cloud+edge Deployment desired replicas (not Ready counts)."""
    counts = {}
    for node in nodes:
        counts[node] = sum(
            manager.api_client_appsv1.read_namespaced_deployment(
                f'{node}-{tier}', manager.namespace).spec.replicas or 0
            for tier in ('edge', 'cloud'))
        if counts[node] < 1:
            raise ValueError(f"No desired replicas for controlled service {node}")
    return counts
