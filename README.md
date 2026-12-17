# Overview
This repository contains a prototyped version of REACT described in our paper "REACT: Resource-Efficient Microservice Autoscaling in Cloud-Edge Continuum".

## Installation

### 1. Setup Required Packages

- Python 3.9
- numpy == 2.0.2
- pandas == 2.3.1
- matplotlib == 3.9.4
- requests == 2.32.5
- scikit-fuzzy == 0.5.0
- scipy == 1.13.1
- networkx == 3.2.1
- kubernetes==18.20.0

```bash
pip3 install -r requirements.txt
```

### 2. Setup Docker

Docker 28.1.1

### 3. Setup Kubernetes Cluster

A running Kubernetes cluster is required before deploying REACT. The following instructions use Kubernetes v1.32.5 as an example. For set-up instructions, refer to [this](setUp-k8s.md).

### 4. Setup Prometheus

Prometheus is an open-source monitoring and alerting toolkit used for collecting and storing metrics from various systems. For detailed installation steps, please refer to [this](https://prometheus.io/docs/introduction/first_steps/).

### 5. Setup Jaeger

Jaeger is an open-source distributed tracing system used to collect and analyze request traces across microservices. Follow [these steps](https://www.jaegertracing.io/docs/1.14/getting-started/) to get started with Jaeger.

### 6. Setup the Microservice Application

Deploy the HotelReservation microservice application from [DeathStarBench](https://github.com/delimitrou/DeathStarBench) on your Kubernetes cluster before running the REACT experiments.

### 7. Configure the Cloud-edge Network Delay

The main experiments use a 20 ms one-way delay between cloud and edge nodes, which adds approximately 40 ms to a symmetric round trip. In the test cluster, use Linux traffic control with NetEm to apply the delay to cloud-to-edge and edge-to-cloud traffic. Keep traffic within each domain out of the delayed class.

For example, with an existing traffic class that matches only cross-domain traffic, attach NetEm to that class on the relevant egress interface in each direction. Set `EGRESS_IF` and `CROSS_DOMAIN_CLASS` for your cluster's container network before running these commands. See [the NetEm manual](https://man7.org/linux/man-pages/man8/tc-netem.8.html) for a traffic-classification example.

```bash
sudo tc qdisc add dev "$EGRESS_IF" parent "$CROSS_DOMAIN_CLASS" netem delay 20ms
sudo tc -s qdisc show dev "$EGRESS_IF"
```

Verify the delay from test Pods. The cross-domain RTT should increase by approximately 40 ms over the unshaped baseline, and the same-domain RTT should remain close to its baseline. Set the same **one-way** value on the experiment runner so REACT uses the correct RTT for its control-side latency adjustment. This setting defaults to 20 ms. Apply the network shaping separately.

```bash
export REACT_NETWORK_DELAY_MS=20
```

## Modules in REACT

- [Algorithms](algorithm.py): Main algorithm of REACT. We also implement the QueueFlower baseline and fixed-weight resource allocation in this script.
- [Jaeger Collector](jaegerCollector.py): We use Jaeger to implement end-to-end distributed tracing. REACT collects tracing data by leveraging Jaeger's exposed RESTful APIs. To change the sampling rate please refer to [DeathstarBench Documentation](https://github.com/delimitrou/DeathStarBench).
- [Resource Management](k8sManager.py): We implement the pod number controller by leveraging the Kubernetes Python client.
- [Workload Generator](workloadGenerator.py): We use the commonly used HTTP benchmarking tool [wrk2](https://github.com/giltene/wrk2) as the workload generator to send four types of requests, i.e., login, search, reservation, and recommendation, to the application. We provide the functions for generating stationary and non-stationary workload. Wrk2 provides APIs for setting different thread numbers, the number of HTTP connections, the number of requests, the duration, and etc. You can change these parameters according to your cluster configuration.
- [Configuration](react_config.py): Stores separate parameter profiles for the two workload scenarios.
- [Experiment](main.py): Simply run this file to replicate our experiment. Certain parameters may need adjustment before execution to align with your environment. For example the endpoints of Jaeger and microservice, cpu and memory limit of pod.
- [Method Selection](Basline_methods.py): We select the requested method and retain its controller state across experiment epochs.
- [Experiment Support](experiment_support.py): We provide common functions for observations, Pod placement, resource sampling, and result recording.
- [Experiment State](experiment_state.py): We manage database snapshot capture and restoration and reset caches before each experiment.
- [PEMA Baseline](pema_baseline.py): We implement a replica-based adaptation of PEMA for comparison with REACT.
- [Utils](utils.py) Helper functions for calculating intermediate results through the pipeline of REACT.
- [CASC Helpers](pid_v3_allocation.py): We provide input validation, stateful PID updates, and integer Pod allocation for CASC.
- [Controllers](ctrl/): Controller implementations and supporting utilities. REACT uses the PID controller in this package.
- [HotelReservation Seed Snapshot](input/snapshots/hotel_v5_seed/): Contains the manifest and six MongoDB archives used to restore the same initial application state before each run.
  
## Experiments

Adjust the service endpoints, cluster settings and input configurations to match your deployment. Model parameters are in `react_config.py`; experiment settings are in `main.py`. 
CASC uses a normalized time step for PID updates and allocation mapping (CASC_MODEL_DT=1.0 in our experiments), with parameters calibrated accordingly. The wall-clock epoch duration can be also configured separately to suit the experimental environment.
The default endpoints use `localhost`, so application and Jaeger access must be available on the runner host.

Run from the project directory:

```bash
python main.py react       # Stationary workload
python main.py react -d    # Non-stationary workload
```

Use `python main.py --help` to select other methods. Results are saved under `output_performance_data/`.

### Prepare and Validate the Test Environment

Run the experiments from a Linux host with Python 3.9, `kubectl` and the wrk2 executable available as `wrk` on `PATH`. Point `KUBECONFIG` to your cluster configuration when it differs from `~/.kube/config`. Ensure that the HotelReservation and Jaeger endpoints are reachable from the runner and that the Kubernetes resource metrics API is available.

From the repository root, select and validate the bundled snapshot, then run the read-only environment checks:

```bash
export REACT_HOTEL_SNAPSHOT_ROOT="$PWD/input/snapshots/hotel_v5_seed"
python experiment_state.py validate
python main.py react --check-static
python main.py react -d --check-dynamic
```

The snapshot validation checks the manifest and archive checksums. The two preflight commands check the deployment and required inputs before any workload starts. Once the checks pass, use the stationary or non-stationary command above. A full run restores the snapshot and clears the application caches, so run it against a dedicated HotelReservation test deployment.

### Select a Method and Workload

Replace `react` in the example command with the method name for the comparison you want to run.

| Method | CLI argument | Supported workload in this runner |
| --- | --- | --- |
| REACT | `react` | Stationary and non-stationary |
| WSA | `average` | Stationary and non-stationary |
| QueueFlower | `propsla` | Stationary and non-stationary |
| PEMA (replica-based adaptation) | `pema` | Stationary and non-stationary |
| HPA with the application-wide 32-Pod cap | `capped_cpu_hpa` | Stationary and non-stationary |
| HPA without the application-wide 32-Pod cap | `uncapped_cpu_hpa` | Stationary and non-stationary |

The stationary entry point defaults to 800 requests per second. Use `-R` (or `--rate`) followed by a positive integer to select a different rate. For example, `python main.py react -R 400` runs at 400 RPS. Add `--check-static` to check that configuration without starting the workload. The non-stationary entry point reads the request-rate sequence from [`input/pattern_4.csv`](input/pattern_4.csv). The default request mix is 35% search, 20% recommendation, 30% reservation, and 15% login. See [`input/resources.json`](input/resources.json) for resource settings and [`input/sla/`](input/sla/) for the SLA thresholds. To compare methods, keep the workload, snapshot, and delay settings consistent across runs and retain each run's outputs and recorded configuration under `output_performance_data/`.
