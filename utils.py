import pandas as pd
from k8sManager import K8sManager
import json
from time import sleep
import csv
import os
import logging
import sys
def get_trace_deployment_table(merged_df):
    unique_rows_df = merged_df.drop_duplicates(subset=["traceId", "parentId"])
    sum_duration_difference_parent = unique_rows_df.groupby(["traceId", "parentMS"])["durationDifference"].sum().reset_index()

    result_list = []
    for trace_id, group in sum_duration_difference_parent.groupby("traceId"):
        trace_dict = {"traceID": trace_id}

        for _, row in group.iterrows():
            trace_dict[row["parentMS"]] = row["durationDifference"]

        result_list.append(trace_dict)

    # Keep the official QueueFlower table semantics: one row per trace and one
    # column per parent service.  Trace validity is handled while constructing
    # durationDifference; deleting an entire trace here can turn a service
    # column into all-NaN and biases the sample toward short traces.
    return pd.DataFrame(result_list)
def load_resources_config(path):
    """Load the shared deployment resource configuration from JSON."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Failed to load resources config: {e}")
        sys.exit(1)
def transform_queue_estimation(input_dict: dict):
    output_dict = {}
    for func, nodes in input_dict.items():
        for node, value in nodes.items():
            if node not in output_dict:
                output_dict[node] = {}

            if func not in output_dict[node]:
                output_dict[node][func] = 0

            output_dict[node][func] += value
    return output_dict

def init_env(manager: K8sManager, resources):
    print("k8s采集到的deployment的列表")
    for dep_name in resources:
        print("dep_name", dep_name)
        if dep_name == "jaeger":
            continue

        target_cpu_request = resources[dep_name]["requests"]["cpu"]
        target_cpu_limit = resources[dep_name]["limits"]["cpu"]


        print(f"--- Updating {dep_name} ---")
        manager.update_deployment(
            deployment_name=dep_name,
            cpu_request=target_cpu_request,
            cpu_limit=target_cpu_limit,
            trigger_restart=True
        )

        sleep(2)

def init_pod_scaling(manager: K8sManager,node_nums=1,for_hpa=False):
    edge_service = [
                "geo-edge",
                "profile-edge",
                "rate-edge",
                "recommendation-edge",
                "reservation-edge",
                "search-edge",
                "user-edge",
                "frontend-edge"
            ]
    cloud_service = [
                "geo-cloud",
                "profile-cloud",
                "rate-cloud",
                "recommendation-cloud",
                "reservation-cloud",
                "search-cloud",
                "user-cloud",
                "frontend-cloud"
            ]

    print(f"Initializing Pods... (HPA Mode: {for_hpa})")

    for deployment in manager.deployment_list.items:
        if deployment.metadata.name in edge_service:
            if deployment.metadata.name == "frontend-edge":
                manager.scale_deployment(deployment.metadata.name, 4)
            else:
                manager.scale_deployment(deployment.metadata.name, node_nums)
        elif deployment.metadata.name in cloud_service:
            if for_hpa:
                manager.scale_deployment(deployment.metadata.name, 1)
            else:
                manager.scale_deployment(deployment.metadata.name, 0)

def init_pod_scaling_max(manager: K8sManager,node_nums=2):
    edge_service = [
                "geo-edge",
                "profile-edge",
                "rate-edge",
                "recommendation-edge",
                "reservation-edge",
                "search-edge",
                "user-edge",
                "frontend-edge"
            ]
    cloud_service = [
                "geo-cloud",
                "profile-cloud",
                "rate-cloud",
                "recommendation-cloud",
                "reservation-cloud",
                "search-cloud",
                "user-cloud",
                "frontend-cloud"
            ]


    for deployment in manager.deployment_list.items:
        if deployment.metadata.name in edge_service:
            if deployment.metadata.name == "frontend-edge":
                manager.scale_deployment(deployment.metadata.name, 6)
            elif deployment.metadata.name == "search-edge":
                manager.scale_deployment(deployment.metadata.name, 4)
            else:
                manager.scale_deployment(deployment.metadata.name, node_nums)
        elif deployment.metadata.name in cloud_service:
            if deployment.metadata.name == "frontend-cloud":
                manager.scale_deployment(deployment.metadata.name, 2)
            elif deployment.metadata.name == "search-cloud":
                manager.scale_deployment(deployment.metadata.name, 2)
            else:
                manager.scale_deployment(deployment.metadata.name, 1)

def save_dict_to_json(data: dict, path):
    with open(path, "w") as json_file:
        json.dump(data, json_file, indent=4)

def save_delay_result(delay_results_all, delay_result, delay_result_filename):
    for endpoint, metrics_dict in delay_result.items():
        endpoint_data_all = delay_results_all.setdefault(endpoint, {})
        for metric, current_value_list in metrics_dict.items():
            metric_list_all = endpoint_data_all.setdefault(metric, [])

            if current_value_list:
                metric_list_all.append(current_value_list[0])
    try:
        with open(delay_result_filename, 'w') as f:
            json.dump(delay_results_all, f, indent=4)
    except Exception as e:
        print(f"写入 JSON 文件时发生错误: {e}")


import pandas as pd
import numpy as np

def calculate_ave_latency_vio(ave_latency: pd.DataFrame, ave_sla_path: str):

    sla = pd.read_csv(ave_sla_path, index_col=0)
    ave_latency_numeric = ave_latency.apply(pd.to_numeric, errors="coerce")

    col_sum = ave_latency_numeric.sum()
    for col in ave_latency_numeric.columns:
        for idx in ave_latency_numeric.index:
            ave_latency_numeric.at[idx, col] = col_sum[col] if pd.notna(ave_latency_numeric.at[idx, col]) else ave_latency_numeric.at[idx, col]

    sla_numeric = sla.apply(pd.to_numeric, errors="coerce")
    violation_df = ave_latency_numeric - sla_numeric
    return violation_df

def calculate_tail_latency_vio(tail_latency: pd.DataFrame,tail_sla_path:str):
    sla = pd.read_csv(tail_sla_path, index_col=0)
    tail_latency_numeric = tail_latency.apply(pd.to_numeric, errors="coerce")
    col_sum = tail_latency_numeric.sum()
    for col in tail_latency_numeric.columns:
        for idx in tail_latency_numeric.index:
            tail_latency_numeric.at[idx, col] = col_sum[col] if pd.notna(tail_latency_numeric.at[idx, col]) else tail_latency_numeric.at[idx, col]
    sla_numeric = sla.apply(pd.to_numeric, errors="coerce")
    return tail_latency_numeric-sla_numeric


def calculate_tail(trace_deployment:pd.DataFrame, quant: float = 0.9):
    tail_lower_bound = trace_deployment.iloc[:, 1:].quantile(quant)
    tail_latency = trace_deployment.iloc[:, 1:][trace_deployment.iloc[:, 1:]>tail_lower_bound]
    return tail_latency.mean()

def prepare_dynamic_workload(filename: str):
    with open(filename, "r") as f:
        dynamic_rate = [int(row[1]) for row in csv.reader(f)]
    return dynamic_rate

def scale_checkpoint(manager: K8sManager):
    for deployment in manager.deployment_list.items:
        if deployment.metadata.name == "consul":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "jaeger":
            continue

        elif deployment.metadata.name == "frontend":
            manager.scale_deployment(deployment.metadata.name, 2)

        elif deployment.metadata.name == "geo ":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "mongodb-geo":
            manager.scale_deployment(deployment.metadata.name, 1)

        elif deployment.metadata.name == "profile ":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "memcached-profile-1":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "mongodb-profile":
            manager.scale_deployment(deployment.metadata.name, 1)

        elif deployment.metadata.name == "rate":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "memcached-rate-1":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "mongodb-rate":
            manager.scale_deployment(deployment.metadata.name, 1)

        elif deployment.metadata.name == "reservation":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "memcached-reserve-1":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "mongodb-reservation":
            manager.scale_deployment(deployment.metadata.name, 1)

        elif deployment.metadata.name == "search":
            manager.scale_deployment(deployment.metadata.name, 1)

        elif deployment.metadata.name == "recommendation":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "mongodb-recommendation":
            manager.scale_deployment(deployment.metadata.name, 1)

        elif deployment.metadata.name == "user":
            manager.scale_deployment(deployment.metadata.name, 1)
        elif deployment.metadata.name == "mongodb-user":
            manager.scale_deployment(deployment.metadata.name, 1)

def save_dict_to_json_v2(data, file_path, epoch=None):
    """Save service measurements to JSON, appending the current epoch."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    existing_data = {}
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                content = json.load(f)
                if isinstance(content, dict):
                    existing_data = content
            except (json.JSONDecodeError, ValueError):
                pass

    if epoch is not None:
        existing_data[f"epoch_{epoch}"] = data
    else:
        existing_data = {"current_value": data}

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, ensure_ascii=False, indent=4)

    logging.info(f"Data saved to {file_path}")

def save_blocking_middle_data(blocking_per_node_middle, total_blocking_middle, file_path):
    """Append per-service congestion measurements to a JSON file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    epoch_data = {
        "blocking_per_node_middle": blocking_per_node_middle,
        "total_blocking_middle": total_blocking_middle
    }

    if os.path.exists(file_path):
        try:
            with open(file_path, 'r') as f:
                existing_data = json.load(f)
        except (json.JSONDecodeError, Exception):
            existing_data = {"epochs": []}
    else:
        existing_data = {"epochs": []}

    if "epochs" not in existing_data:
        existing_data = {"epochs": []}

    existing_data["epochs"].append(epoch_data)

    with open(file_path, 'w') as f:
        json.dump(existing_data, f, indent=4)

    print(f"已保存blocking_middle数据到: {file_path}")

def save_delay_data_per_node(delay_per_node,file_path):
    """Append per-service experiment measurements to a JSON file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    if os.path.exists(file_path):
        try:
            with open(file_path, 'r') as f:
                existing_data = json.load(f)
        except (json.JSONDecodeError, Exception):
            existing_data = {"epochs": []}
    else:
        existing_data = {"epochs": []}

    if "epochs" not in existing_data:
        existing_data = {"epochs": []}

    existing_data["epochs"].append(delay_per_node)


    with open(file_path, 'w') as f:
        json.dump(existing_data, f, indent=4)

    print(f"已保存delay数据到: {file_path}")

def filter_nan_from_dict(nested_dict):
    filtered_dict = {}
    for service, operations in nested_dict.items():
        filtered_operations = {
            op: (value if not pd.isna(value) else 0)
            for op, value in operations.items()
        }
        filtered_dict[service] = filtered_operations
    return filtered_dict


