"""
Long-running pipeline steps as background jobs: each runs in its own Python process
(``python -m falknerephys.gui.tasks <task> <json kwargs>``), so a crash or a cancel can't take
the server down, and its console output is kept line by line for the browser to poll.
"""
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

MAX_LINES = 5000  # lines kept per job; older ones are dropped (the count still advances)


@dataclass
class Job:
    id: str
    task: str
    kwargs: dict
    proc: subprocess.Popen = field(repr=False, default=None)
    status: str = "running"  # running | done | failed | cancelled
    returncode: int = None
    started: float = field(default_factory=time.time)
    ended: float = None
    lines: list = field(default_factory=list, repr=False)
    dropped: int = 0  # lines dropped from the front of `lines`
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_line(self, line):
        with self.lock:
            self.lines.append(line)
            extra = len(self.lines) - MAX_LINES
            if extra > 0:
                del self.lines[:extra]
                self.dropped += extra

    def read(self, since=0):
        """Lines from number ``since`` on (counting from the job's first line), and the next number."""
        with self.lock:
            start = max(0, since - self.dropped)
            return self.lines[start:], self.dropped + len(self.lines)

    def summary(self):
        return {"id": self.id, "task": self.task, "kwargs": self.kwargs, "status": self.status,
                "returncode": self.returncode, "started": self.started, "ended": self.ended}


class JobManager:
    """Starts, tracks and cancels jobs. Thread-safe; one instance per server."""

    def __init__(self, python=sys.executable):
        self.python = python
        self.jobs = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def start(self, task, kwargs):
        cmd = [self.python, "-u", "-m", "falknerephys.gui.tasks", task, json.dumps(kwargs)]
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        with self._lock:
            job = Job(id=str(next(self._ids)), task=task, kwargs=kwargs)
            # text mode reads '\r' as a line end too, so progress bars arrive as lines
            job.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
            self.jobs[job.id] = job
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()
        return job

    def _pump(self, job):
        for line in job.proc.stdout:
            line = line.rstrip("\n")
            if line.strip():
                job.add_line(line)
        job.returncode = job.proc.wait()
        job.ended = time.time()
        if job.status == "running":
            job.status = "done" if job.returncode == 0 else "failed"

    def get(self, job_id):
        if job_id not in self.jobs:
            raise KeyError(f"No job {job_id}")
        return self.jobs[job_id]

    def running(self, task=None, **match):
        """Running jobs, optionally only those of ``task`` whose kwargs include ``match``."""
        return [j for j in self.jobs.values() if j.status == "running" and (task is None or j.task == task)
                and all(j.kwargs.get(k) == v for k, v in match.items())]

    def cancel(self, job_id):
        job = self.get(job_id)
        if job.status == "running":
            job.status = "cancelled"
            job.add_line("Cancelled from the GUI.")
            job.proc.terminate()
        return job

    def shutdown(self):
        for job in self.running():
            self.cancel(job.id)
