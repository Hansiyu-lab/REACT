"""Main-experiment allocation algorithms and their shared helpers."""
import math
import random
import numpy as np

from utils import filter_nan_from_dict


def normalize_probabilities(probabilities):
    total = sum(probabilities)
    normalized_probabilities = [prob / total for prob in probabilities]
    return normalized_probabilities


def sample_from_prob_list(elements, blocking):
    if len(elements) != len(blocking):
        raise ValueError("Number of elements must be equal to the number of probabilities.")
    probabilities = normalize_probabilities(blocking)
    sampled_element = random.choices(elements, weights=probabilities, k=1)[0]
    return sampled_element


def prop_schedule_sla2(queues_estimation, ave_delay_vio_estimation, tail_delay_vio_estimation, weight, total_capacity):
    """Allocate non-reserved Pods using QueueFlower congestion proportions.
    
    Each input maps services to per-flow measurements. Negative SLA excess
    is clamped per flow; remaining Pods are sampled by congestion weight.
    """

    # Treat missing QueueFlower measurements as zero.
    queues_estimation = filter_nan_from_dict(queues_estimation)
    total_queue_in_system, total_ave_delay_vio, total_tail_delay_vio = 0.0, 0.0, 0.0
    queue_per_node, ave_delay_vio_per_node, tail_delay_vio_per_node = {}, {}, {}
    for node in queues_estimation:
        queue_per_node[node] = sum([queue_per_flow for _, queue_per_flow in queues_estimation[node].items()])
        total_queue_in_system += queue_per_node[node]

        # Clamp each flow's SLA excess before aggregation.
        ave_delay_vio_per_node[node] = sum([max(0, ave_delay_vio_per_flow) for _, ave_delay_vio_per_flow in ave_delay_vio_estimation[node].items()])
        total_ave_delay_vio += ave_delay_vio_per_node[node]

        tail_delay_vio_per_node[node] = sum([max(0, tail_delay_vio_per_flow) for _, tail_delay_vio_per_flow in tail_delay_vio_estimation[node].items()])
        total_tail_delay_vio += tail_delay_vio_per_node[node]

    blocking_per_node, total_blocking = {}, 0.0
    blocking_per_node_middle, total_blocking_middle = {}, 0.0
    for node in queues_estimation:
        blocking_per_node[node] = weight[0] * queue_per_node[node]/total_queue_in_system if total_queue_in_system > 0 else 0.0
        blocking_per_node[node] += weight[1] * ave_delay_vio_per_node[node]/total_ave_delay_vio if total_ave_delay_vio > 0 else 0.0
        blocking_per_node[node] += weight[2] * tail_delay_vio_per_node[node]/total_tail_delay_vio if total_tail_delay_vio > 0 else 0.0
        total_blocking += blocking_per_node[node]
        blocking_per_node_middle[node] = weight[0] * queue_per_node[node] if total_queue_in_system > 0 else 0.0
        blocking_per_node_middle[node] += weight[1] * ave_delay_vio_per_node[node] if total_ave_delay_vio > 0 else 0.0
        blocking_per_node_middle[node] += weight[2] * tail_delay_vio_per_node[node] if total_tail_delay_vio > 0 else 0.0
        total_blocking_middle += blocking_per_node_middle[node]
    print(f"blocking_per_node_middle:\n{blocking_per_node_middle}")
    print(f"total_blocking_middle:\n{total_blocking_middle}")


    pod_on_node = {}
    left_pods = total_capacity
    for node in queues_estimation:
        pod_on_node[node] = total_capacity*blocking_per_node[node]/total_blocking if total_blocking > 0 else 0.0
        pod_on_node[node] = int(pod_on_node[node])
        left_pods -= pod_on_node[node]

    if total_blocking == 0:
        return pod_on_node

    nodes, blocking = zip(*blocking_per_node.items())
    probs = normalize_probabilities(blocking)
    while left_pods > 0:
        node = sample_from_prob_list(nodes, probs)
        pod_on_node[node] += 1
        left_pods -= 1

    return pod_on_node


def PlantModel_2(y, u, k1=10, k2=100, b=30, dt=1.0):
    """Eq. (19): previous state y and PID output u -> candidate Pod vector.

    k1, k2 and b are supplied from the selected REACT configuration. Positive
    candidate protection, ratios and integer allocation are handled by caller.
    """
    y_1 = (u-b) * dt / (k1+k2*dt) + k1 * y / (k1+k2*dt)
    return y_1# y: (dim, ), u: (dim, )


def _select_congestion_eta(delta_blocking, delta_capacity, eta1, eta2):
    """Select the paper-defined congestion compensation coefficient."""
    values = (delta_blocking, delta_capacity, eta1, eta2)
    if any(not np.isfinite(value) for value in values):
        raise ValueError("Nonfinite congestion compensation input")
    if not 0 < eta1 < eta2:
        raise ValueError("Congestion coefficients must satisfy 0 < eta1 < eta2")

    direction_product = delta_blocking * delta_capacity
    if direction_product == 0:
        return 0.0
    if direction_product < 0:
        return float(eta1)
    return float(eta2)


def _compute_global_capacity(workload_rate, deta_rate, total_blocking_middle,
                             deta_total_pod, last_total_blocking,
                             service_count, *, config=None):
    """Paper Eqs. (10)-(16): compute TOTAL Pods before interface conversion.

    R is the target arrival rate in requests/second. Q is the aggregated
    weighted congestion signal in microseconds; delta Q uses the same scale.
    With no previous congestion observation, its compensation starts at zero.
    """
    values = (workload_rate, deta_rate, total_blocking_middle, deta_total_pod)
    if any(not np.isfinite(value) for value in values):
        raise ValueError('Nonfinite GCA input')
    if last_total_blocking is not None and not np.isfinite(last_total_blocking):
        raise ValueError('Nonfinite previous congestion')
    if (isinstance(service_count, bool) or int(service_count) != service_count
            or service_count <= 0):
        raise ValueError('Service count must be a positive integer')

    from react_config import get_react_config, validate_react_config
    if config is None:
        config = get_react_config('non_stationary')
    validate_react_config(config)
    reserved_pods = int(service_count)
    max_total_pods = config['max_total_pods']
    if max_total_pods < reserved_pods:
        raise ValueError('Total capacity must cover all service reservations')

    delta_blocking = (total_blocking_middle - last_total_blocking
                      if last_total_blocking is not None else 0.0)
    selected_eta = _select_congestion_eta(
        delta_blocking, deta_total_pod, config['eta1'], config['eta2'])

    # Eq. (10) rounds the TOTAL base before compensation, not after it.
    base_unrounded = (config['alpha'] * workload_rate
                      + config['beta'] * total_blocking_middle + config['bias'])
    if not np.isfinite(base_unrounded):
        raise ValueError('Nonfinite GCA base capacity')
    base_capacity = math.ceil(base_unrounded)
    term_rate = config['mu'] * deta_rate
    # Eq. (12) uses Q(t)-Q(t-1), with no hidden B_ref divisor.
    term_blocking = selected_eta * delta_blocking
    compensated_unrounded = base_capacity + term_rate + term_blocking
    if not np.isfinite(compensated_unrounded):
        raise ValueError('Nonfinite compensated GCA capacity')
    compensated_capacity = math.ceil(compensated_unrounded)  # Eq. (15)
    global_capacity = min(max_total_pods, max(reserved_pods, compensated_capacity))
    diagnostics = {
        'implementation': 'paper-total-capacity-v1',
        'capacity_definition': 'total_pods',
        'congestion_unit': 'microseconds',
        'parameters': {key: config[key] for key in ('alpha','beta','bias','mu','eta1','eta2')},
        'workload_rate': float(workload_rate),
        'total_blocking': float(total_blocking_middle),
        'delta_rate': float(deta_rate),
        'delta_blocking': float(delta_blocking),
        'delta_capacity': float(deta_total_pod),
        'first_observation': last_total_blocking is None,
        'direction_product': float(delta_blocking * deta_total_pod),
        'selected_eta': float(selected_eta),
        'base_capacity_unrounded': float(base_unrounded),
        'base_capacity': int(base_capacity),
        'term_rate': float(term_rate),
        'term_blocking': float(term_blocking),
        'compensated_capacity_unrounded': float(compensated_unrounded),
        'compensated_capacity': int(compensated_capacity),
        'max_total_pods': int(max_total_pods),
        'reserved_pods': reserved_pods,
        'max_allocatable_pods': int(max_total_pods - reserved_pods),
        'global_capacity': int(global_capacity),
        'lower_bound_active': compensated_capacity < reserved_pods,
        'upper_bound_active': compensated_capacity > max_total_pods,
        # Compatibility fields now explicitly carry total-capacity semantics.
        'adjusted_capacity': float(compensated_unrounded),
        'actual_total_capacity': int(global_capacity),
    }
    return int(global_capacity), diagnostics


def _compute_allocatable_budget(workload_rate, deta_rate, total_blocking_middle,
                                deta_total_pod, last_total_blocking,
                                max_allocatable_pods, service_count, *, config=None):
    """Adapt the paper's TOTAL capacity to the existing reserve-then-+1 API."""
    global_capacity, diagnostics = _compute_global_capacity(
        workload_rate, deta_rate, total_blocking_middle, deta_total_pod,
        last_total_blocking, service_count, config=config)
    if (isinstance(max_allocatable_pods, bool) or not np.isfinite(max_allocatable_pods)
            or int(max_allocatable_pods) != max_allocatable_pods
            or max_allocatable_pods != diagnostics['max_allocatable_pods']):
        raise ValueError('Allocatable limit must equal max_total_pods minus service reservations')
    allocatable_pods = global_capacity - diagnostics['reserved_pods']
    diagnostics['allocatable_pods'] = int(allocatable_pods)
    # Preserve readers of older result files; this is NOT the global capacity.
    diagnostics['extra_capacity'] = int(allocatable_pods)
    return int(allocatable_pods), diagnostics

def _record_gca_allocation(service_allocatable_pods, diagnostics):
    """Verify that the existing external +1 step restores exactly C_global."""
    if len(service_allocatable_pods) != diagnostics['reserved_pods']:
        raise RuntimeError('GCA allocation does not cover all reserved services')
    for value in service_allocatable_pods.values():
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0 or int(value) != value:
            raise RuntimeError('Invalid allocatable service replica count')
    allocated = int(sum(service_allocatable_pods.values()))
    deployment_target_total = allocated + diagnostics['reserved_pods']
    if (allocated != diagnostics['allocatable_pods']
            or deployment_target_total != diagnostics['global_capacity']):
        raise RuntimeError('GCA budget and reserve-then-+1 deployment disagree')
    diagnostics['allocated_allocatable_pods'] = allocated
    diagnostics['deployment_target_total_pods'] = deployment_target_total


REACT_TARGET_BLOCKING_US = {
    'frontend': 6000, 'geo': 300, 'profile': 1700, 'rate': 1100,
    'reservation': 4000, 'search': 3000, 'recommendation': 250, 'user': 550,
}


CASC_MODEL_DT = 1.0


def _casc_allocate_actual_pods(blocking_by_service, previous_actual_pods,
                               global_capacity, *, pid_state=None, config=None):
    """One CASC for full REACT and fixed-capacity REACT without GCA."""
    from pid_v3_allocation import control_counts
    from react_config import get_react_config, validate_react_config
    if config is None:
        config = get_react_config('non_stationary')
    validate_react_config(config)
    nodes = list(blocking_by_service)
    if not nodes or not set(nodes).issubset(REACT_TARGET_BLOCKING_US):
        raise ValueError('CASC target missing for an observed service')
    targets = np.array([REACT_TARGET_BLOCKING_US[node] for node in nodes])
    measured = np.array([blocking_by_service[node] for node in nodes])
    return control_counts(
        nodes, targets, measured, previous_actual_pods, global_capacity,
        PlantModel_2, pid_state, config['k1'], config['k2'], config['b'],
        CASC_MODEL_DT, config=config)


def react_schedule_v3(queues_estimation, ave_delay_vio_estimation, tail_delay_vio_estimation, weight, workload_rate,deta_rate, max_allocatable_pods,last_pod_on_node,deta_total_pod, last_total_blocking, *, pid_state=None, config=None):
    """Run REACT global capacity adaptation and congestion-aware service control.
    
    Inputs contain per-service, per-flow congestion measurements. deta_rate is
    the change in target QPS; deta_total_pod is the previous capacity change.
    max_allocatable_pods excludes one reserved Pod per service. The returned
    counts also exclude these reservations; deployment adds them back once.
    The selected config supplies scenario parameters.
    """
    # Validate CASC inputs without changing service order.
    from pid_v3_allocation import blocking_inputs
    from react_config import get_react_config, validate_react_config
    if config is None:
        config = get_react_config('non_stationary')
    validate_react_config(config)
    # The input limit and returned service counts exclude the one-Pod reservations.
    # Internally final_total_capacity includes one baseline Pod per service.

    nodes1 = list(queues_estimation.keys())
    dim = len(nodes1)
    if dim == 0:
        raise ValueError("No PID service measurements")
    if not set(nodes1).issubset(REACT_TARGET_BLOCKING_US):
        raise ValueError("PID target missing for an observed service")
    if not np.isfinite(max_allocatable_pods) or max_allocatable_pods < 0 or int(max_allocatable_pods) != max_allocatable_pods:
        raise ValueError("Invalid allocatable Pod capacity")
    for value in (workload_rate, deta_rate, deta_total_pod):
        if not np.isfinite(value):
            raise ValueError("Nonfinite outer controller input")
    if last_total_blocking is not None and not np.isfinite(last_total_blocking):
        raise ValueError("Nonfinite previous blocking")

    print(f"================================================================================")
    print(f"进入react_schedule_v3函数，workload_rate: {workload_rate}, deta_rate: {deta_rate}, deta_total_pod: {deta_total_pod}, last_total_blocking: {last_total_blocking}")

    # Only observed flows contribute; padded SLA columns are permitted.
    blocking_per_node_middle = blocking_inputs(
        nodes1, queues_estimation, ave_delay_vio_estimation,
        tail_delay_vio_estimation, weight, last_pod_on_node)
    total_blocking_middle = sum(blocking_per_node_middle.values())

    print(f"total_blocking_middle: {total_blocking_middle}")


    pod_on_node = {}

    # GCA: compute total capacity using Eqs. (10)-(16).
    allocatable_pods, gca_diagnostics = _compute_allocatable_budget(
        workload_rate, deta_rate, total_blocking_middle, deta_total_pod,
        last_total_blocking, max_allocatable_pods, dim, config=config)
    print(f"deta_total_blocking: {gca_diagnostics['delta_blocking']}")
    print(f"base_capacity: {gca_diagnostics['base_capacity']}")
    print(f"term_rate: {gca_diagnostics['term_rate']}")
    print(f"term_blocking: {gca_diagnostics['term_blocking']}")
    final_total_capacity = gca_diagnostics['global_capacity']
    print("外层控制的总容量final_total_capacity：", final_total_capacity)
    print(f"================================================================================\n")
    print(f"================================================================================\n")

    # CASC: PID output -> plant model -> ratios -> reserve-first allocation.
    actual_pods = _casc_allocate_actual_pods(
        blocking_per_node_middle, last_pod_on_node, final_total_capacity,
        pid_state=pid_state, config=config)
    # control_counts has reserved one Pod per service before proportional
    # allocation. Return counts minus one so the external +1 restores that
    # reservation exactly once, preserving the allocation above.
    pod_on_node = {node: actual_pods[node] - 1 for node in nodes1}
    _record_gca_allocation(pod_on_node, gca_diagnostics)
    if pid_state is not None:
        pid_state['diagnostics']['blocking_by_service'] = blocking_per_node_middle
        pid_state['diagnostics']['extra_capacity'] = int(allocatable_pods)
        pid_state['diagnostics']['extra_pods'] = pod_on_node.copy()
        pid_state['diagnostics']['gca'] = gca_diagnostics
        pid_state['diagnostics']['global_capacity'] = final_total_capacity
        pid_state['diagnostics']['allocatable_pods'] = int(allocatable_pods)
        pid_state['diagnostics']['reserved_pods'] = dim
        pid_state['diagnostics']['max_total_pods'] = config['max_total_pods']
        pid_state['diagnostics']['deployment_target_total_pods'] = gca_diagnostics['deployment_target_total_pods']
    print("服务可分配副本 pod_on_node（部署前每服务加 1）:",pod_on_node)

    return pod_on_node, total_blocking_middle


def react_schedule_v3_wo_AC(queues_estimation, ave_delay_vio_estimation,
                           tail_delay_vio_estimation, weight,
                           max_allocatable_pods, last_pod_on_node, *,
                           pid_state=None, config=None):
    """Disable only GCA: fixed total capacity with the full REACT CASC.

    Returned counts exclude each service's one-Pod reservation, just like pid.
    Pass the same pid_state for every epoch to preserve controller history.
    """
    from pid_v3_allocation import blocking_inputs
    from react_config import get_react_config, validate_react_config
    if config is None:
        config = get_react_config('non_stationary')
    validate_react_config(config)
    nodes = list(queues_estimation)
    reserved_pods = len(nodes)
    global_capacity = config['max_total_pods']
    if (not nodes or isinstance(max_allocatable_pods, bool)
            or not np.isfinite(max_allocatable_pods)
            or int(max_allocatable_pods) != max_allocatable_pods
            or max_allocatable_pods != global_capacity - reserved_pods):
        raise ValueError('Fixed CASC budget must equal max_total_pods minus service count')
    blocking = blocking_inputs(
        nodes, queues_estimation, ave_delay_vio_estimation,
        tail_delay_vio_estimation, weight, last_pod_on_node)
    actual = _casc_allocate_actual_pods(
        blocking, last_pod_on_node, global_capacity,
        pid_state=pid_state, config=config)
    allocatable = {node: actual[node] - 1 for node in nodes}
    if (any(value < 0 for value in allocatable.values())
            or sum(allocatable.values()) != max_allocatable_pods):
        raise RuntimeError('Fixed-capacity CASC did not allocate its complete budget')
    if pid_state is not None:
        pid_state['diagnostics'].update({
            'capacity_source': 'fixed_without_gca',
            'blocking_by_service': blocking,
            'global_capacity': global_capacity,
            'reserved_pods': reserved_pods,
            'max_total_pods': global_capacity,
            'allocatable_pods': int(max_allocatable_pods),
            'deployment_target_total_pods': sum(actual.values()),
            'extra_capacity': int(max_allocatable_pods),
            'extra_pods': allocatable.copy(),
        })
    return allocatable


def react_schedule_v3_AC_with_average(
        queues_estimation, ave_delay_vio_estimation,
        tail_delay_vio_estimation, weight, workload_rate, deta_rate,
        max_allocatable_pods, deta_total_pod, last_total_blocking,
        last_pod_on_node=None, *, average_weights=None, gca_state=None, config=None):
    """GCA ablation: REACT outer capacity plus the unmodified Average WSA."""
    from pid_v3_allocation import blocking_inputs

    nodes1 = list(queues_estimation.keys())
    if not nodes1:
        raise ValueError("No GCA service measurements")
    previous_counts = last_pod_on_node or dict.fromkeys(nodes1, 1)
    historical_weights = average_weights or {
        "frontend": 1.2,
        "geo": 0.1,
        "profile": 0.4,
        "rate": 0.3,
        "reservation": 0.4,
        "search": 0.3,
        "recommendation": 0.1,
        "user": 0.2,
    }
    if set(historical_weights) != set(nodes1):
        raise ValueError("Average weights do not match controlled services")

    print("=" * 80)
    print(
        "进入react_schedule_v3_AC_with_average函数，workload_rate: "
        f"{workload_rate}, deta_rate: {deta_rate}, "
        f"deta_total_pod: {deta_total_pod}, "
        f"last_total_blocking: {last_total_blocking}"
    )

    # Exactly the same nonnegative per-flow Blocking input as REACT/PID.
    blocking_per_node_middle = blocking_inputs(
        nodes1, queues_estimation, ave_delay_vio_estimation,
        tail_delay_vio_estimation, weight, previous_counts)
    total_blocking_middle = sum(blocking_per_node_middle.values())
    print(f"total_blocking_middle: {total_blocking_middle}")

    allocatable_pods, diagnostics = _compute_allocatable_budget(
        workload_rate, deta_rate, total_blocking_middle, deta_total_pod,
        last_total_blocking, max_allocatable_pods, len(nodes1), config=config)
    diagnostics.update({
        "blocking_by_service": blocking_per_node_middle.copy(),
        "previous_actual_pods": dict(previous_counts),
        "actual_total_capacity": diagnostics['global_capacity'],
    })
    print(f"deta_total_blocking: {diagnostics['delta_blocking']}")
    print(f"base_capacity: {diagnostics['base_capacity']}")
    print(f"term_rate: {diagnostics['term_rate']}")
    print(f"term_blocking: {diagnostics['term_blocking']}")
    print("外层控制的可分配容量allocatable_pods：", allocatable_pods)
    print("=" * 80 + "\n")

    # average_static_allocation consumes EXTRA capacity; the runner adds the
    # single baseline Pod per service exactly once during deployment planning.
    static_pod_on_node = average_static_allocation(
        historical_weights, allocatable_pods)
    diagnostics["extra_pods"] = static_pod_on_node.copy()
    _record_gca_allocation(static_pod_on_node, diagnostics)
    if gca_state is not None:
        gca_state["diagnostics"] = diagnostics
    return static_pod_on_node, total_blocking_middle


def react_schedule_v3_AC_with_propsla(
        queues_estimation, ave_delay_vio_estimation,
        tail_delay_vio_estimation, gca_weight, workload_rate, deta_rate,
        max_allocatable_pods, deta_total_pod, last_total_blocking,
        last_pod_on_node=None, *, propsla_weight=None, gca_state=None, config=None):
    """GCA ablation: REACT outer capacity plus unmodified PropSLA WSA."""
    from pid_v3_allocation import blocking_inputs

    nodes1 = list(queues_estimation.keys())
    if not nodes1:
        raise ValueError("No GCA service measurements")
    previous_counts = last_pod_on_node or dict.fromkeys(nodes1, 1)
    inner_weight = propsla_weight if propsla_weight is not None else gca_weight

    print("=" * 80)
    print(
        "进入react_schedule_v3_AC_with_propsla函数，workload_rate: "
        f"{workload_rate}, deta_rate: {deta_rate}, "
        f"deta_total_pod: {deta_total_pod}, "
        f"last_total_blocking: {last_total_blocking}"
    )

    # The GCA input is exactly the same nonnegative per-flow Blocking as PID.
    blocking_per_node_middle = blocking_inputs(
        nodes1, queues_estimation, ave_delay_vio_estimation,
        tail_delay_vio_estimation, gca_weight, previous_counts)
    total_blocking_middle = sum(blocking_per_node_middle.values())
    print(f"total_blocking_middle: {total_blocking_middle}")

    allocatable_pods, diagnostics = _compute_allocatable_budget(
        workload_rate, deta_rate, total_blocking_middle, deta_total_pod,
        last_total_blocking, max_allocatable_pods, len(nodes1), config=config)
    diagnostics.update({
        "blocking_by_service": blocking_per_node_middle.copy(),
        "previous_actual_pods": dict(previous_counts),
        "actual_total_capacity": diagnostics['global_capacity'],
        "propsla_weight": list(inner_weight),
    })
    print(f"deta_total_blocking: {diagnostics['delta_blocking']}")
    print(f"base_capacity: {diagnostics['base_capacity']}")
    print(f"term_rate: {diagnostics['term_rate']}")
    print(f"term_blocking: {diagnostics['term_blocking']}")
    print("外层控制的可分配容量allocatable_pods：", allocatable_pods)
    print("=" * 80 + "\n")

    # Reuse the exact PropSLA baseline allocator. It consumes EXTRA capacity;
    # the runner adds one baseline Pod per service exactly once.
    if total_blocking_middle == 0:
        # GCA can request capacity from R even when Q is zero. PropSLA's
        # proportions are undefined then; split this budget evenly, with a
        # stable service-name tie break. The standalone baseline is unchanged.
        quotient, remainder = divmod(allocatable_pods, len(nodes1))
        pod_on_node = {node: quotient + int(index < remainder)
                       for index, node in enumerate(sorted(nodes1))}
        diagnostics['zero_congestion_fallback'] = 'uniform_allocatable_pods'
    else:
        pod_on_node = prop_schedule_sla2(
            queues_estimation, ave_delay_vio_estimation,
            tail_delay_vio_estimation, inner_weight, allocatable_pods)
    if set(pod_on_node) != set(nodes1):
        raise ValueError("PropSLA allocation does not cover all services")
    allocated_extra = sum(pod_on_node.values())
    if allocated_extra != allocatable_pods:
        raise ValueError(
            "PropSLA did not allocate the complete GCA extra capacity")
    diagnostics["gca_extra_capacity"] = int(allocatable_pods)
    diagnostics["allocated_extra_capacity"] = int(allocated_extra)
    diagnostics["extra_pods"] = pod_on_node.copy()
    _record_gca_allocation(pod_on_node, diagnostics)
    if gca_state is not None:
        gca_state["diagnostics"] = diagnostics
    return pod_on_node, total_blocking_middle


def average_static_allocation(weights,total_capacity):
    """Allocate non-reserved Pods proportionally to fixed service weights.
    
    Assign the rounding remainder to the largest-weight service. The deployment
    adapter adds one reserved Pod per service.
    """
    pod_allocation = {}
    total_weight = sum(weights.values())

    remaining_capacity = total_capacity

    for svc, w in weights.items():
        count = int(total_capacity * (w / total_weight))
        pod_allocation[svc] = count
        remaining_capacity -= count

    # Assign the rounding remainder to the largest-weight service.
    if remaining_capacity > 0:
        max_svc = max(weights, key=weights.get)
        pod_allocation[max_svc] += remaining_capacity

    return pod_allocation
