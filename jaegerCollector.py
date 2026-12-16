import requests
import json
import numpy as np
from time import time
import pandas as pd
import re
from utils import get_trace_deployment_table
import datetime
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
pd.options.mode.chained_assignment = None
import logging


class JaegerCollector:
    def __init__(self, sla_file_path, endpoint: str="16686"):
        self.endpoint = f"http://localhost:{endpoint}/api/traces"
        self.traces = None
        try:
            self.sla_df = pd.read_csv(sla_file_path, index_col=0)
            logging.info(f"Successfully loaded SLA configuration from {sla_file_path}")
        except FileNotFoundError:
            logging.warning(f"SLA file not found at {sla_file_path}. SLA violation rate will not be calculated.")
            self.sla_df = pd.DataFrame()

    # Collect traces from Jaeger
    def collect(self, end_time, duration, limit, service, task_type):
        request_data = {
            "start": int((end_time - int(duration)) * 1000000),
            "end": int(end_time * 1000000),
            "operation": task_type,
            "limit": limit,
            "service": service,
            "tags": '{"http.status_code":"200"}'
        }

        response = requests.get(self.endpoint, params=request_data)
        self.traces = json.loads(response.content)["data"]

        return self.traces

    def calculate_duration_difference(self, row, grouped_children):
        """Legacy exclusive-time calculation used by the RTT-corrected path.

        The raw QueueFlower path uses the overlap-safe interval-union method
        below. Keeping this helper preserves the established REACT/PID control
        signal without coupling the three baseline methods to RTT subtraction.
        """
        if row["childProcessId"] == "NoChild":
            return row["parentDuration"]
        same_parent_duration_sum = grouped_children.get(row["parentId"], 0)
        return row["parentDuration"] - same_parent_duration_sum

    @staticmethod
    def _union_duration(intervals):
        """Return the covered duration of possibly-overlapping intervals."""
        intervals = sorted((float(start), float(end)) for start, end in intervals
                           if np.isfinite(start) and np.isfinite(end) and end > start)
        if not intervals:
            return 0.0
        covered = 0.0
        current_start, current_end = intervals[0]
        for start, end in intervals[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                covered += current_end - current_start
                current_start, current_end = start, end
        return covered + current_end - current_start

    def _exclusive_parent_durations(self, merged_df):
        """Compute parent self time without double-counting parallel children.

        QueueFlower's signal is still parent duration minus direct-child time.
        The original implementation summed child durations, which is only valid
        for serial children.  Jaeger client/server spans can overlap; subtracting
        their union preserves the intended self-time and cannot create a negative
        value merely because calls ran in parallel.
        """
        exclusive, overlap_parents, naive_negative_parents = {}, 0, 0
        for key, group in merged_df.groupby(["traceId", "parentId"], sort=False):
            parent_duration = float(group["parentDuration"].iloc[0])
            parent_start = float(group["parentStartTime"].iloc[0])
            parent_end = parent_start + parent_duration
            intervals, naive_sum = [], 0.0
            for _, child in group[group["childProcessId"] != "NoChild"].iterrows():
                child_start = float(child["startTime"])
                child_duration = float(child["childDuration"])
                naive_sum += child_duration
                start = max(parent_start, child_start)
                end = min(parent_end, child_start + child_duration)
                if end > start:
                    intervals.append((start, end))
            union_duration = self._union_duration(intervals)
            overlap_parents += int(union_duration + 1e-9 < naive_sum)
            naive_negative_parents += int(naive_sum > parent_duration)
            exclusive[key] = max(0.0, parent_duration - union_duration)
        return exclusive, overlap_parents, naive_negative_parents

    @staticmethod
    def _unique_cross_region_child_penalties(merged_df, mask, network_latency_us):
        """Return one RTT charge per unique cross-region parent-child edge."""
        unique_children = (
            merged_df.loc[
                mask & (merged_df["childId"] != "NoChild"),
                ["traceId", "parentId", "childId"],
            ]
            .drop_duplicates(["traceId", "parentId", "childId"])
        )
        penalties = (
            unique_children
            .groupby(["traceId", "parentId"], as_index=False)
            .size()
            .rename(columns={"size": "cross_region_child_count"})
        )
        penalties["total_latency_penalty"] = (
            penalties["cross_region_child_count"] * int(network_latency_us)
        )
        return penalties, unique_children

    @staticmethod
    def _span_kind(tags):
        """Return the normalized Jaeger span.kind value, or ``unknown``."""
        if not isinstance(tags, list):
            return "unknown"
        for tag in tags:
            if isinstance(tag, dict) and tag.get("key") == "span.kind":
                return str(tag.get("value", "unknown")).strip().lower()
        return "unknown"

    def process_trace_data(self):
        raw_trace = self.traces
        if raw_trace == []:
            print("Warning: No trace data collected")
            return pd.DataFrame()
        service_id_mapping = (
            pd.json_normalize(raw_trace)
            .filter(regex="serviceName|traceID|tags")
            .rename(
                columns=lambda x: re.sub(
                    r"processes\.(.*)\.serviceName|processes\.(.*)\.tags",
                    lambda match_obj: match_obj.group(1)
                    if match_obj.group(1)
                    else f"{match_obj.group(2)}Pod",
                    x,
                )
            )
            .rename(columns={"traceID": "traceId"})
        )
        service_id_mapping = (
            service_id_mapping.filter(regex=".*Pod")
            .applymap(
                lambda x: [v["value"] for v in x if v["key"] == "hostname"][0]
                if isinstance(x, list)
                else ""
            )
            .combine_first(service_id_mapping)
        )
        spans_data = pd.json_normalize(raw_trace, record_path="spans")[
            [
                "traceID",
                "spanID",
                "operationName",
                "duration",
                "processID",
                "references",
                "startTime",
            ]
        ]
        spans_with_parent = spans_data[~(spans_data["references"].astype(str) == "[]")]
        root_spans = spans_data[(spans_data["references"].astype(str) == "[]")]
        root_spans = root_spans.rename(
            columns={
                "traceID": "traceId",
                "startTime": "traceTime",
                "duration": "traceLatency"
            }
        )[["traceId", "traceTime", "traceLatency"]]
        spans_with_parent.loc[:, "parentId"] = spans_with_parent["references"].map(
            lambda x: x[0]["spanID"]
        )
        temp_parent_spans = spans_data[
            ["traceID", "spanID", "operationName", "duration", "processID", "startTime"]
        ].rename(
            columns={
                "spanID": "parentId",
                "processID": "parentProcessId",
                "operationName": "parentOperation",
                "duration": "parentDuration",
                "startTime": "parentStartTime",
                "traceID": "traceId",
            }
        )
        temp_children_spans = spans_with_parent[
            [
                "operationName",
                "duration",
                "parentId",
                "traceID",
                "spanID",
                "processID",
                "startTime",
            ]
        ].rename(
            columns={
                "spanID": "childId",
                "processID": "childProcessId",
                "operationName": "childOperation",
                "duration": "childDuration",
                "traceID": "traceId",
            }
        )
        merged_df = pd.merge(
            temp_parent_spans, temp_children_spans, on=["parentId", "traceId"], how="left"
        )
        merged_df = merged_df[
            [
                "traceId",
                "childOperation",
                "childDuration",
                "parentOperation",
                "parentDuration",
                "parentStartTime",
                "parentId",
                "childId",
                "parentProcessId",
                "childProcessId",
                "startTime",
            ]
        ]
        merged_df = merged_df.merge(service_id_mapping, on="traceId")
        merged_df = merged_df.merge(root_spans, on="traceId")
        merged_df = merged_df.fillna("NoChild")  # Replace NaN with "NoChild"

        merged_df = merged_df.assign(
            childMS=merged_df.apply(
                lambda x: x[x["childProcessId"]] if x["childProcessId"] != "NoChild" else "NoChild",
                axis=1,
            ),
            childPod=merged_df.apply(
                lambda x: x[f"{str(x['childProcessId'])}Pod"] if x["childProcessId"] != "NoChild" else "NoChildPod",
                axis=1,
            ),
            parentMS=merged_df.apply(
                lambda x: x[x["parentProcessId"]],
                axis=1,
            ),
            parentPod=merged_df.apply(
                lambda x: x[f"{str(x['parentProcessId'])}Pod"],
                axis=1,
            ),
            endTime=merged_df.apply(
                lambda x: x["startTime"] + x["childDuration"] if x["childProcessId"] != "NoChild" else "NoChild",
                axis=1,
            ),
        )
        # QueueFlower uses parent duration minus direct-child time as its queue
        # signal.  Use the union of child intervals so parallel spans are not
        # counted more than once.  Group by traceId as well as parentId because
        # span IDs are only meaningful within a trace.
        exclusive, overlap_parents, naive_negative_parents = self._exclusive_parent_durations(merged_df)
        merged_df["durationDifference"] = [
            exclusive[(trace_id, parent_id)]
            for trace_id, parent_id in zip(merged_df["traceId"], merged_df["parentId"])
        ]


        merged_df = merged_df[
            [
                "traceId",
                "traceTime",
                "startTime",
                "endTime",
                "parentId",
                "childId",
                "childOperation",
                "parentOperation",
                "childMS",
                "childPod",
                "parentMS",
                "parentPod",
                "parentDuration",
                "childDuration",
                "durationDifference",
            ]
        ]

        merged_df.attrs["delay_correction_stats"] = {
            "mode": "queueflower_raw_no_network_subtraction",
            "exclusive_time": "parent_duration_minus_union_of_direct_child_intervals",
            "parallel_or_clipped_parent_spans": int(overlap_parents),
            "parents_that_naive_sum_would_make_negative": int(naive_negative_parents),
            "negative_duration_floor_us": 0,
        }
        return merged_df

    def process_trace_data_delete_RTT(self, network_latency_us=100000):
        raw_trace = self.traces
        if raw_trace == []:
            print("Warning: No trace data collected")
            return pd.DataFrame()
        service_id_mapping = (
            pd.json_normalize(raw_trace)
            .filter(regex="serviceName|traceID|tags")
            .rename(
                columns=lambda x: re.sub(
                    r"processes\.(.*)\.serviceName|processes\.(.*)\.tags",
                    lambda match_obj: match_obj.group(1)
                    if match_obj.group(1)
                    else f"{match_obj.group(2)}Pod",
                    x,
                )
            )
            .rename(columns={"traceID": "traceId"})
        )
        service_id_mapping = (
            service_id_mapping.filter(regex=".*Pod")
            .applymap(
                lambda x: [v["value"] for v in x if v["key"] == "hostname"][0]
                if isinstance(x, list)
                else ""
            )
            .combine_first(service_id_mapping)
        )
        spans_data = pd.json_normalize(raw_trace, record_path="spans")[
            [
                "traceID",
                "spanID",
                "operationName",
                "duration",
                "processID",
                "references",
                "startTime",
                "tags",
            ]
        ]
        spans_data["spanKind"] = spans_data["tags"].map(self._span_kind)
        spans_with_parent = spans_data[~(spans_data["references"].astype(str) == "[]")]
        root_spans = spans_data[(spans_data["references"].astype(str) == "[]")]
        root_spans = root_spans.rename(
            columns={
                "traceID": "traceId",
                "startTime": "traceTime",
                "duration": "traceLatency"
            }
        )[["traceId", "traceTime", "traceLatency"]]
        spans_with_parent.loc[:, "parentId"] = spans_with_parent["references"].map(
            lambda x: x[0]["spanID"]
        )
        temp_parent_spans = spans_data[
            ["traceID", "spanID", "operationName", "duration", "processID", "startTime", "spanKind"]
        ].rename(
            columns={
                "spanID": "parentId",
                "processID": "parentProcessId",
                "operationName": "parentOperation",
                "duration": "parentDuration",
                "startTime": "parentStartTime",
                "traceID": "traceId",
                "spanKind": "parentSpanKind",
            }
        )
        temp_children_spans = spans_with_parent[
            [
                "operationName",
                "duration",
                "parentId",
                "traceID",
                "spanID",
                "processID",
                "startTime",
                "spanKind",
            ]
        ].rename(
            columns={
                "spanID": "childId",
                "processID": "childProcessId",
                "operationName": "childOperation",
                "duration": "childDuration",
                "traceID": "traceId",
                "spanKind": "childSpanKind",
            }
        )
        merged_df = pd.merge(
            temp_parent_spans, temp_children_spans, on=["parentId", "traceId"], how="left"
        )
        merged_df = merged_df[
            [
                "traceId",
                "childOperation",
                "childDuration",
                "parentOperation",
                "parentDuration",
                "parentStartTime",
                "parentId",
                "childId",
                "parentProcessId",
                "childProcessId",
                "startTime",
                "parentSpanKind",
                "childSpanKind",
            ]
        ]
        merged_df = merged_df.merge(service_id_mapping, on="traceId")
        merged_df = merged_df.merge(root_spans, on="traceId")
        merged_df = merged_df.fillna("NoChild")  # Replace NaN with "NoChild"

        merged_df = merged_df.assign(
            childMS=merged_df.apply(
                lambda x: x[x["childProcessId"]] if x["childProcessId"] != "NoChild" else "NoChild",
                axis=1,
            ),
            childPod=merged_df.apply(
                lambda x: x[f"{str(x['childProcessId'])}Pod"] if x["childProcessId"] != "NoChild" else "NoChildPod",
                axis=1,
            ),
            parentMS=merged_df.apply(
                lambda x: x[x["parentProcessId"]],
                axis=1,
            ),
            parentPod=merged_df.apply(
                lambda x: x[f"{str(x['parentProcessId'])}Pod"],
                axis=1,
            ),
            endTime=merged_df.apply(
                lambda x: x["startTime"] + x["childDuration"] if x["childProcessId"] != "NoChild" else "NoChild",
                axis=1,
            ),
        )
        # Calculate parent self/waiting time with the union of direct-child
        # intervals. Parallel children must not have their overlapping wall-clock
        # time subtracted more than once. Span IDs are scoped by traceId.
        exclusive, overlap_parents, naive_negative_parents = (
            self._exclusive_parent_durations(merged_df)
        )
        merged_df["durationDifference"] = [
            exclusive[(trace_id, parent_id)]
            for trace_id, parent_id in zip(merged_df["traceId"], merged_df["parentId"])
        ]

        # Identify cross-region calls and subtract the configured RTT.
        if (isinstance(network_latency_us, bool)
                or not np.isfinite(network_latency_us)
                or network_latency_us < 0
                or int(network_latency_us) != network_latency_us):
            raise ValueError("network_latency_us must be a finite non-negative integer")
        Network_Latency = int(network_latency_us)

        merged_df["parentPod_lower"] = merged_df["parentPod"].astype(str).str.lower()
        merged_df["childPod_lower"] = merged_df["childPod"].astype(str).str.lower()

        parent_is_edge = merged_df["parentPod_lower"].str.contains("edge", regex=False)
        parent_is_cloud = merged_df["parentPod_lower"].str.contains("cloud", regex=False)

        child_is_edge = merged_df["childPod_lower"].str.contains("edge", regex=False)
        child_is_cloud = merged_df["childPod_lower"].str.contains("cloud", regex=False)

        # 4. Only a client -> server parent-child edge represents an RPC on
        # the wire. Pod names determine whether that RPC crosses cloud/edge.
        case_edge_to_cloud = parent_is_edge & child_is_cloud
        case_cloud_to_edge = parent_is_cloud & child_is_edge

        is_client_server_rpc = (
            merged_df["parentSpanKind"].eq("client")
            & merged_df["childSpanKind"].eq("server")
        )
        location_cross_region = case_edge_to_cloud | case_cloud_to_edge
        candidate_cross_region_rpc = is_client_server_rpc & location_cross_region

        # For an injected 40 ms RTT, a valid client span must exceed its server
        # child by at least 40 ms. Preserve shorter pairs unchanged because they
        # indicate an anomalous span match, timing record or region decision.
        merged_df["rpc_observed_gap_us"] = (
            pd.to_numeric(merged_df["parentDuration"], errors="coerce")
            - pd.to_numeric(merged_df["childDuration"], errors="coerce")
        )
        has_expected_rtt = merged_df["rpc_observed_gap_us"] >= Network_Latency
        mask_cross_region = candidate_cross_region_rpc & has_expected_rtt

        # Keep row-level diagnostics; aggregate penalties by unique parent-child pair.
        merged_df["latency_penalty"] = 0
        merged_df.loc[mask_cross_region, "latency_penalty"] = Network_Latency

        # 5. Aggregate one RTT penalty for each unique cross-region child.
        # A parent-child relation can be duplicated by dataframe joins; identify
        # it by (traceId, parentId, childId) before summing at parent level.
        total_penalty_per_parent, unique_cross_region_children = (
            self._unique_cross_region_child_penalties(
                merged_df, mask_cross_region, Network_Latency
            )
        )
        candidate_cross_region_children = (
            merged_df.loc[
                candidate_cross_region_rpc & (merged_df["childId"] != "NoChild"),
                ["traceId", "parentId", "childId"],
            ]
            .drop_duplicates(["traceId", "parentId", "childId"])
        )
        below_expected_rtt_children = (
            merged_df.loc[
                candidate_cross_region_rpc
                & ~has_expected_rtt
                & (merged_df["childId"] != "NoChild"),
                ["traceId", "parentId", "childId"],
            ]
            .drop_duplicates(["traceId", "parentId", "childId"])
        )

        merged_df = merged_df.merge(
            total_penalty_per_parent,
            on=["traceId", "parentId"],
            how="left",
        )

        # 7. Deduct only if this parent's exclusive time can contain the full
        # aggregate RTT. Otherwise preserve the original value rather than
        # creating a negative value and silently clamping it to zero.
        merged_df["uncorrected_duration_difference"] = merged_df["durationDifference"]
        expected_penalty = merged_df["total_latency_penalty"].fillna(0)
        parent_penalty_fallback = (
            (expected_penalty > 0)
            & (merged_df["uncorrected_duration_difference"] < expected_penalty)
        )
        merged_df["applied_latency_penalty"] = expected_penalty.mask(
            parent_penalty_fallback, 0
        )
        merged_df["durationDifference"] = (
            merged_df["uncorrected_duration_difference"]
            - merged_df["applied_latency_penalty"]
        )

        # Count unique anomalous parents and clamp only negative processing times.
        parent_records = merged_df.drop_duplicates(["traceId", "parentId"]).copy()
        negative_mask = parent_records["durationDifference"] < 0
        cross_region_mask = parent_records["applied_latency_penalty"].fillna(0) > 0
        candidate_parent_records = (
            candidate_cross_region_children[["traceId", "parentId"]]
            .drop_duplicates()
        )
        fallback_parent_records = merged_df.loc[
            parent_penalty_fallback, ["traceId", "parentId"]
        ].drop_duplicates()
        correction_stats = {
            "mode": "client_server_rpc_fixed_rtt_subtraction",
            "rpc_edge_policy": "span.kind client->server plus edge/cloud Pod names",
            "shorter_than_expected_rtt_policy": "preserve_uncorrected_parent",
            "network_latency_per_crossing_us": int(Network_Latency),
            "clamp_lower_us": 0,
            "total_unique_parent_records": int(len(parent_records)),
            "candidate_cross_region_parent_records": int(len(candidate_parent_records)),
            "candidate_cross_region_rpc_records": int(len(candidate_cross_region_children)),
            "total_cross_region_parent_records": int(cross_region_mask.sum()),
            "unique_cross_region_child_records": int(len(unique_cross_region_children)),
            "below_expected_rtt_rpc_records": int(len(below_expected_rtt_children)),
            "aggregate_penalty_fallback_parent_records": int(len(fallback_parent_records)),
            "parallel_or_clipped_parent_spans": int(overlap_parents),
            "parents_that_naive_sum_would_make_negative": int(naive_negative_parents),
            "negative_before_clamp": int(negative_mask.sum()),
            "negative_cross_region_parent_records": int((negative_mask & cross_region_mask).sum()),
            "negative_non_cross_region_parent_records": int((negative_mask & ~cross_region_mask).sum()),
            "min_duration_difference_before_clamp_us": (
                float(parent_records["durationDifference"].min()) if len(parent_records) else None
            ),
        }
        if correction_stats["negative_before_clamp"]:
            logging.warning(
                "Negative durationDifference after RTT correction: %s",
                correction_stats,
            )
        merged_df["durationDifference"] = merged_df["durationDifference"].clip(lower=0)

        merged_df.drop(
            columns=[
                "parentPod_lower", "childPod_lower", "latency_penalty",
                "cross_region_child_count", "total_latency_penalty",
                "rpc_observed_gap_us", "uncorrected_duration_difference",
                "applied_latency_penalty",
            ],
            inplace=True,
        )

        merged_df = merged_df[
            [
                "traceId",
                "traceTime",
                "startTime",
                "endTime",
                "parentId",
                "childId",
                "childOperation",
                "parentOperation",
                "childMS",
                "childPod",
                "parentMS",
                "parentPod",
                "parentDuration",
                "childDuration",
                "durationDifference",
            ]
        ]
        merged_df.attrs["delay_correction_stats"] = correction_stats

        return merged_df

    def calculate_average_latency(self,task_name:str):
        trace_durations = []
        for trace in self.traces:
            trace_duration = max([int(span["duration"]) for span in trace["spans"]])
            trace_durations.append(trace_duration)
        if len(trace_durations) > 0:
            trace_durations = np.array(trace_durations)
            trace_durations.sort()
            average_latency = sum(trace_durations) / len(trace_durations) if len(trace_durations) != 0 else 0
            filtered_trace_durations = trace_durations[:int(len(trace_durations)*0.9)]
            average_normal_latency = sum(filtered_trace_durations) / len(filtered_trace_durations) if len(filtered_trace_durations) != 0 else 0


            tail_trace_durations = trace_durations[int(len(trace_durations)*0.9):]
            tail_latency = sum(tail_trace_durations) / len(tail_trace_durations)

            sla_violations_rate = 0.0
            if not self.sla_df.empty and task_name in self.sla_df.columns:
                sla_value = self.sla_df[task_name].iloc[0]
                sla_violation_traces = [d for d in trace_durations if d >= sla_value]
                sla_violations_rate = len(sla_violation_traces) / len(trace_durations) if len(sla_violation_traces) != 0 else 0

            else:
                logging.warning(f"SLA for task '{task_name}' not found in SLA file. Cannot calculate violation rate.")

            return average_latency, average_normal_latency, tail_latency, sla_violations_rate
        else:
            logging.warning("No traces found for latency calculation.")
            return 0, 0, 0, 0

    def get_all_latency(self):
        trace_durations = []
        for trace in self.traces:
            trace_duration = max([int(span["duration"]) for span in trace["spans"]])
            trace_durations.append(trace_duration)
        return trace_durations

    def clear(self):
        self.traces = None


