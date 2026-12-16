"""Restore shared Hotel state before a complete experiment.

The caller must normalize core Deployment replica counts before calling
``restore_and_verify``. Missing or invalid snapshots are hard failures, so an
experiment cannot silently inherit state from the previous run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from kubernetes import client, config


STATE_PROTOCOL = "legacy-v5-controlled-state-v1"
SNAPSHOT_MANIFEST = "snapshot_manifest.json"
CAPTURE_CONFIRMATION = "I_HAVE_VERIFIED_CLEAN_DATABASES"

MONGODB_TARGETS = {
    "geo": ("io.kompose.service=mongodb-geo", "geo-db", "geo.archive.gz"),
    "profile": ("io.kompose.service=mongodb-profile", "profile-db", "profile.archive.gz"),
    "rate": ("io.kompose.service=mongodb-rate", "rate-db", "rate.archive.gz"),
    "recommendation": ("io.kompose.service=mongodb-recommendation",
                       "recommendation-db", "recommendation.archive.gz"),
    "reservation": ("io.kompose.service=mongodb-reservation",
                    "reservation-db", "reservation.archive.gz"),
    "user": ("io.kompose.service=mongodb-user", "user-db", "user.archive.gz"),
}
MEMCACHED_SERVICES = (
    "memcached-profile", "memcached-rate", "memcached-reserve",
)


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def default_snapshot_root(project_root=None):
    configured = os.environ.get("REACT_HOTEL_SNAPSHOT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent
    return root.parent / "experiment_snapshots" / "hotel_v5_seed"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ExperimentStateManager:
    def __init__(self, namespace="hotel", snapshot_root=None, core_api=None,
                 kubectl="kubectl", timeout_seconds=180):
        self.namespace = namespace
        self.snapshot_root = Path(snapshot_root or default_snapshot_root()).resolve()
        self.core = core_api
        self.kubectl = kubectl
        self.timeout_seconds = timeout_seconds

    def _core_api(self):
        if self.core is None:
            config.load_kube_config(
                config_file=str(Path(__file__).resolve().parent / "../.kube/config"))
            self.core = client.CoreV1Api()
        return self.core

    def _snapshot_path(self, filename):
        path = (self.snapshot_root / filename).resolve()
        if path.parent != self.snapshot_root:
            raise RuntimeError("Snapshot archive escapes snapshot root: " + filename)
        return path

    def validate_snapshots(self):
        manifest_path = self.snapshot_root / SNAPSHOT_MANIFEST
        if not manifest_path.is_file():
            raise RuntimeError("Missing Hotel snapshot manifest: " + str(manifest_path))
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError("Invalid Hotel snapshot manifest: " + repr(exc)) from exc
        databases = manifest.get("databases")
        if set(databases or {}) != set(MONGODB_TARGETS):
            raise RuntimeError("Snapshot manifest must contain exactly: " +
                               repr(sorted(MONGODB_TARGETS)))
        checked = {}
        for name, (_, expected_db, expected_archive) in MONGODB_TARGETS.items():
            item = databases[name]
            if item.get("database") != expected_db or item.get("archive") != expected_archive:
                raise RuntimeError("Snapshot target mismatch for " + name)
            archive = self._snapshot_path(expected_archive)
            if not archive.is_file() or archive.stat().st_size == 0:
                raise RuntimeError("Missing or empty snapshot archive: " + str(archive))
            actual_hash = _sha256(archive)
            if item.get("sha256") != actual_hash:
                raise RuntimeError("Snapshot SHA256 mismatch: " + str(archive))
            counts = item.get("collections")
            if not isinstance(counts, dict) or not counts or any(
                    isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for value in counts.values()):
                raise RuntimeError("Invalid collection counts for " + name)
            checked[name] = {"database": expected_db, "archive": expected_archive,
                             "sha256": actual_hash, "bytes": archive.stat().st_size,
                             "collections": counts}
        return {"snapshot_root": str(self.snapshot_root),
                "snapshot_version": manifest.get("snapshot_version"),
                "manifest_sha256": _sha256(manifest_path), "databases": checked}

    @staticmethod
    def _pod_ready(pod):
        return (pod.status.phase == "Running" and not pod.metadata.deletion_timestamp
                and any(condition.type == "Ready" and condition.status == "True"
                        for condition in (pod.status.conditions or [])))

    def _single_ready_pod(self, label_selector):
        pods = self._core_api().list_namespaced_pod(
            self.namespace, label_selector=label_selector, _request_timeout=(3, 15)
        ).items
        ready = [pod for pod in pods if self._pod_ready(pod)]
        if len(ready) != 1:
            raise RuntimeError("Expected one Ready Pod for %s; found %d (%s)" % (
                label_selector, len(ready), [pod.metadata.name for pod in pods]))
        return ready[0].metadata.name

    def _kubectl(self, args, *, stdin=None, stdout=subprocess.PIPE, check=True,
                 timeout=None):
        command = [self.kubectl] + list(args)
        result = subprocess.run(
            command, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
            timeout=timeout or self.timeout_seconds, check=False,
        )
        if check and result.returncode != 0:
            stderr = result.stderr.decode("utf-8", "replace")
            raise RuntimeError("Command failed (%d): %s\n%s" % (
                result.returncode, " ".join(command), stderr[-4000:]))
        return result

    def _mongo_shell(self, pod):
        result = self._kubectl([
            "exec", "-n", self.namespace, pod, "--", "sh", "-lc",
            "command -v mongosh || command -v mongo",
        ])
        lines = result.stdout.decode("utf-8", "replace").strip().splitlines()
        if not lines:
            raise RuntimeError("No Mongo shell found in " + pod)
        return lines[-1]

    def _mongo_eval(self, pod, script):
        result = self._kubectl([
            "exec", "-n", self.namespace, pod, "--",
            self._mongo_shell(pod), "--quiet", "--eval", script,
        ])
        return result.stdout.decode("utf-8", "replace")

    def _collection_counts(self, pod, database):
        script = (
            'const d=db.getSiblingDB(%s); const r={}; '
            'd.getCollectionNames().sort().forEach(function(n){'
            'r[n]=d.getCollection(n).countDocuments({});}); print(JSON.stringify(r));'
        ) % json.dumps(database)
        output = self._mongo_eval(pod, script)
        for line in reversed(output.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                value = json.loads(line)
                return {str(key): int(count) for key, count in value.items()}
        raise RuntimeError("Mongo collection count output was not JSON for " + database)

    def _drop_database(self, pod, database):
        script = 'print(JSON.stringify(db.getSiblingDB(%s).dropDatabase()))' % json.dumps(database)
        output = self._mongo_eval(pod, script)
        if '"ok":1' not in output.replace(" ", ""):
            raise RuntimeError("Mongo dropDatabase did not report ok=1 for " + database)

    def _restore_archive(self, pod, archive):
        with archive.open("rb") as source:
            self._kubectl([
                "exec", "-i", "-n", self.namespace, pod, "--",
                "mongorestore", "--gzip", "--archive",
            ], stdin=source, timeout=self.timeout_seconds)

    @staticmethod
    def _memcached_exchange(host, port, payload):
        response = bytearray()
        with socket.create_connection((host, port), timeout=3) as sock:
            sock.settimeout(3)
            sock.sendall(payload + b"quit\r\n")
            while True:
                try:
                    block = sock.recv(65536)
                except socket.timeout:
                    break
                if not block:
                    break
                response.extend(block)
        return bytes(response)

    def _flush_memcached(self, service_name):
        service = self._core_api().read_namespaced_service(
            service_name, self.namespace, _request_timeout=(3, 10))
        host = service.spec.cluster_ip
        if not host or host == "None":
            raise RuntimeError("Memcached Service has no ClusterIP: " + service_name)
        ports = [port.port for port in service.spec.ports or []]
        port = 11211 if 11211 in ports else (ports[0] if ports else None)
        if port is None:
            raise RuntimeError("Memcached Service has no port: " + service_name)
        probe = ("__react_state_reset_probe_%d" % time.time_ns()).encode("ascii")
        stored = self._memcached_exchange(
            host, port, b"set " + probe + b" 0 0 1\r\nx\r\n")
        if not stored.startswith(b"STORED\r\n"):
            raise RuntimeError("Memcached probe SET failed for " + service_name)
        flushed = self._memcached_exchange(host, port, b"flush_all\r\n")
        if not flushed.startswith(b"OK\r\n"):
            raise RuntimeError("Memcached flush_all failed for " + service_name)
        time.sleep(.2)
        verify = self._memcached_exchange(host, port, b"get " + probe + b"\r\nstats\r\n")
        if not verify.startswith(b"END\r\n"):
            raise RuntimeError("Memcached probe survived flush_all for " + service_name)
        stats = {}
        for line in verify.decode("ascii", "replace").splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] == "STAT":
                stats[parts[1]] = parts[2]
        return {"service": service_name, "cluster_ip": host, "port": port,
                "flush_response": "OK", "probe_missing_after_flush": True,
                "stats": {key: stats.get(key) for key in (
                    "curr_items", "bytes", "cmd_get", "cmd_set", "cmd_flush",
                    "evictions", "reclaimed")}}

    def restore_and_verify(self):
        started = utcnow()
        snapshot = self.validate_snapshots()
        restored = {}
        for name, (selector, database, archive_name) in MONGODB_TARGETS.items():
            pod = self._single_ready_pod(selector)
            self._drop_database(pod, database)
            self._restore_archive(pod, self._snapshot_path(archive_name))
            counts = self._collection_counts(pod, database)
            expected = snapshot["databases"][name]["collections"]
            if counts != expected:
                raise RuntimeError("Restored collection counts differ for %s: %r != %r" % (
                    database, counts, expected))
            restored[name] = {"pod": pod, "database": database,
                              "collections": counts}
        caches = {name: self._flush_memcached(name) for name in MEMCACHED_SERVICES}
        return {"protocol": STATE_PROTOCOL, "started_at": started,
                "finished_at": utcnow(), "snapshot": snapshot,
                "mongodb": restored, "memcached": caches}

    def capture_clean_snapshot(self, confirmation):
        if confirmation != CAPTURE_CONFIRMATION:
            raise RuntimeError("Refusing capture: clean-database confirmation is missing")
        self.snapshot_root.mkdir(parents=True, exist_ok=True)
        databases = {}
        for name, (selector, database, archive_name) in MONGODB_TARGETS.items():
            pod = self._single_ready_pod(selector)
            archive = self._snapshot_path(archive_name)
            temporary = archive.with_name(archive.name + ".tmp")
            with temporary.open("wb") as output:
                self._kubectl([
                    "exec", "-n", self.namespace, pod, "--",
                    "mongodump", "--db", database, "--gzip", "--archive",
                ], stdout=output, timeout=self.timeout_seconds)
            os.replace(temporary, archive)
            databases[name] = {"database": database, "archive": archive_name,
                               "sha256": _sha256(archive),
                               "collections": self._collection_counts(pod, database)}
        manifest = {"snapshot_version": "hotel-v5-seed-1", "created_at": utcnow(),
                    "capture_confirmation": confirmation, "databases": databases}
        temporary = self.snapshot_root / (SNAPSHOT_MANIFEST + ".tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        os.replace(temporary, self.snapshot_root / SNAPSHOT_MANIFEST)
        return self.validate_snapshots()


def main():
    parser = argparse.ArgumentParser(description="Hotel experiment state snapshots")
    parser.add_argument("action", choices=("validate", "capture", "restore"))
    parser.add_argument("--snapshot-root", default=None)
    parser.add_argument("--confirm-clean-state", default=None)
    args = parser.parse_args()
    manager = ExperimentStateManager(snapshot_root=args.snapshot_root)
    if args.action == "validate":
        result = manager.validate_snapshots()
    elif args.action == "capture":
        result = manager.capture_clean_snapshot(args.confirm_clean_state)
    else:
        result = manager.restore_and_verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
