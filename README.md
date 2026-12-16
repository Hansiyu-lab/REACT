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

## Experiments

Adjust the service endpoints, cluster settings and input configurations to match your deployment. Model parameters are in `react_config.py`; experiment settings are in `main.py`. The default endpoints use `localhost`, so application and Jaeger access must be available on the runner host.

Run from the project directory:

```bash
python main.py react       # Stationary workload
python main.py react -d    # Non-stationary workload
```

Use `python main.py --help` to select other methods. Results are saved under `output_performance_data/`.

