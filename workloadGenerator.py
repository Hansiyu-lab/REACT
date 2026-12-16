"""wrk process management shared by the static and dynamic experiment loops.

Starting a workload returns immediately. main.py owns observation/deployment
deadlines and explicitly requests each dynamic stage transition.
"""
from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import signal
import subprocess
import time


@dataclass(frozen=True)
class WorkloadRun:
    process: subprocess.Popen
    command: list
    start_mono: float
    start_wall: float
    rate: int
    stage_index: int = 0


class WorkloadGenerator:
    def __init__(self, endpoint='http://localhost:30333', script=None,
                 threads=15, connections=400, timeout_seconds=10):
        self.endpoint = endpoint
        self.script = Path(script) if script is not None else Path(__file__).resolve().with_name('mixed_workload_type.lua')
        self.threads = threads
        self.connections = connections
        self.timeout_seconds = timeout_seconds
        self.current_run = None
        self.rates = ()
        self.stage_seconds = None
        self._log_file = None
        self._stage_finished = False

    @staticmethod
    def load_dynamic_pattern(path, expected_epochs=25):
        """Read target QPS from column two; column one is intentionally ignored."""
        import csv

        path = Path(path)
        rates = []
        with path.open('r', encoding='utf-8', newline='') as stream:
            for line_number, row in enumerate(csv.reader(stream), 1):
                if not row or not any(value.strip() for value in row):
                    continue
                if len(row) < 2:
                    raise ValueError('pattern row %d has fewer than two columns' % line_number)
                value = row[1].strip()
                if value == 'job_name':
                    continue
                try:
                    rate = int(value)
                except ValueError as exc:
                    raise ValueError('pattern row %d has invalid QPS %r' % (line_number, value)) from exc
                if rate <= 0:
                    raise ValueError('pattern row %d must have positive QPS' % line_number)
                rates.append(rate)
        if len(rates) != expected_epochs:
            raise ValueError('dynamic pattern has %d rates; expected exactly %d' % (len(rates), expected_epochs))
        return rates

    def _start_process(self, duration_seconds, rate, log_file, stage_index=0):
        if self.current_run is not None and self.current_run.process.poll() is None:
            raise RuntimeError('A workload is already running')
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, int) or duration_seconds <= 0:
            raise ValueError('Workload duration must be a positive integer number of seconds')
        if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
            raise ValueError('Target QPS must be a positive integer')
        command = [
            'wrk', '-t', str(self.threads), '-c', str(self.connections),
            '-T', str(self.timeout_seconds) + 's', '-L', '-s', str(self.script),
            self.endpoint, '-d', str(duration_seconds) + 's', '-R', str(rate),
        ]
        if stage_index and log_file is not None:
            log_file.write('\n[%s] EPOCH %d START target_qps=%d command=%s\n'
                           % (dt.datetime.now().isoformat(), stage_index, rate, json.dumps(command)))
            log_file.flush()
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, text=True)
        run = WorkloadRun(process, command, time.monotonic(), time.time(), rate, stage_index)
        self.current_run = run
        self._stage_finished = False
        # Preserve the dynamic runner's startup check; static startup has no delay.
        if stage_index:
            time.sleep(0.25)
            if process.poll() is not None:
                raise RuntimeError('Load generator failed during startup with return code %s' % process.returncode)
        return run

    def generate_stationary(self, duration_seconds, rate=800, log_file=None):
        """Start one constant-rate process; the caller stops it at the protocol endpoint."""
        self.rates = ()
        return self._start_process(duration_seconds, rate, log_file)

    def generate_nonstationary(self, stage_seconds, expected_epochs=25, log_file=None,
                              pattern_file=None, rates=None):
        """Validate the QPS sequence and start its first stage without blocking.

        main.py supplies its preflight-validated rates. Standalone callers can
        supply pattern_file instead. Only one source may be supplied.
        """
        if rates is not None and pattern_file is not None:
            raise ValueError('Supply rates or pattern_file, not both')
        if rates is None:
            path = pattern_file or Path(__file__).resolve().parent / 'input/pattern_4.csv'
            rates = self.load_dynamic_pattern(path, expected_epochs)
        if len(rates) != expected_epochs or any(isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0 for rate in rates):
            raise ValueError('Dynamic workload requires exactly %d positive integer QPS values' % expected_epochs)
        self.rates = tuple(rates)
        self.stage_seconds = stage_seconds
        self._log_file = log_file
        return self._start_process(stage_seconds, self.rates[0], log_file, stage_index=1)

    def finish_stage(self):
        """Check natural wrk termination after main.py reaches the stage endpoint."""
        if self.current_run is None or not self.current_run.stage_index:
            raise RuntimeError('No dynamic stage is active')
        try:
            returncode = self.current_run.process.wait(timeout=8)
        except subprocess.TimeoutExpired as exc:
            self.stop_workload()
            raise RuntimeError('Load generator did not exit at the %ss boundary' % self.stage_seconds) from exc
        if returncode != 0:
            raise RuntimeError('Load generator failed with return code %d' % returncode)
        self._stage_finished = True
        return returncode

    def advance_stage(self):
        """Start the next QPS before main.py queries the previous evaluation window."""
        if self.current_run is None or not self.current_run.stage_index:
            raise RuntimeError('No dynamic sequence has been started')
        if not self._stage_finished:
            raise RuntimeError('Finish the current stage before advancing')
        next_index = self.current_run.stage_index + 1
        if next_index > len(self.rates):
            return None
        return self._start_process(self.stage_seconds, self.rates[next_index - 1],
                                   self._log_file, stage_index=next_index)

    def check_running(self):
        if self.current_run is None:
            raise RuntimeError('No workload has been started')
        if self.current_run.process.poll() is not None:
            raise RuntimeError('Load generator exited with return code %s' % self.current_run.process.returncode)

    def stop_workload(self):
        """Idempotent cleanup, preserving SIGINT/terminate/kill escalation."""
        process = self.current_run.process if self.current_run is not None else None
        if process is None or process.poll() is not None:
            return
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
