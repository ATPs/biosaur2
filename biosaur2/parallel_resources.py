"""Linux host and owned-process resource samples for the Project scheduler.

The public scheduler re-exports these types for existing Project callers.
"""

from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Dict


@dataclass(frozen=True)
class ResourceSample:
    """A point-in-time view of the manager's child process tree."""

    process_cpu_cores: float
    host_busy_cores: float
    process_pss_bytes: int
    mem_available_bytes: int
    physical_memory_bytes: int
    cpu_count: int
    root_pss_bytes: Dict[int, int] = field(default_factory=dict)
    root_rss_bytes: Dict[int, int] = field(default_factory=dict)
    root_cpu_seconds: Dict[int, float] = field(default_factory=dict)
    process_thread_count: int = 0
    sample_kind: str = "detailed"


def _read_proc_stat(pid):
    """Return parent, CPU ticks, RSS bytes and threads for one Linux PID."""

    try:
        payload = Path("/proc") / str(pid) / "stat"
        text = payload.read_text(encoding="utf-8")
        fields = text[text.rfind(")") + 2:].split()
        return (
            int(fields[1]),
            int(fields[11]) + int(fields[12]),
            int(fields[21]) * os.sysconf("SC_PAGE_SIZE"),
            int(fields[17]),
        )
    except (FileNotFoundError, IndexError, PermissionError, ProcessLookupError, OSError, ValueError):
        return None


def _read_proc_memory_bytes(pid):
    """Read proportional memory where Linux exposes it, falling back to RSS."""

    rollup = Path("/proc") / str(pid) / "smaps_rollup"
    status = Path("/proc") / str(pid) / "status"
    for path, label in ((rollup, "Pss:"), (status, "VmRSS:")):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith(label):
                    return int(line.split()[1]) * 1024
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError, ValueError):
            continue
    return 0


def _read_proc_children(pid):
    """Return direct children without enumerating unrelated host processes."""

    try:
        text = (Path("/proc") / str(pid) / "task" / str(pid) / "children").read_text(
            encoding="utf-8"
        )
        return [int(value) for value in text.split()]
    except (FileNotFoundError, PermissionError, ProcessLookupError, OSError, ValueError):
        return []


def _read_meminfo():
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0]) * 1024
    except (FileNotFoundError, ValueError):
        return 0, 0
    return values.get("MemTotal", 0), values.get("MemAvailable", 0)


def _cgroup_memory_available_bytes():
    """Return this cgroup's remaining memory when a finite limit is present."""

    try:
        limit_text = (Path("/sys/fs/cgroup/memory.max").read_text()).strip()
        if limit_text == "max":
            return 0
        limit = int(limit_text)
        current = int((Path("/sys/fs/cgroup/memory.current").read_text()).strip())
        return max(0, limit - current)
    except (FileNotFoundError, PermissionError, OSError, ValueError):
        return 0


def physical_memory_bytes():
    """Return usable physical RAM, deliberately excluding swap."""

    total, _available = _read_meminfo()
    try:
        limit = (Path("/sys/fs/cgroup/memory.max").read_text().strip())
        if limit != "max":
            total = min(total, int(limit)) if total else int(limit)
    except (FileNotFoundError, PermissionError, ValueError):
        pass
    return total


class LinuxResourceSampler:
    """Sample CPU and memory for a set of manager-owned process roots."""

    def __init__(self):
        self._previous_time = None
        self._previous_pid_ticks = {}
        self._previous_host = None
        self._ticks_per_second = max(1, os.sysconf("SC_CLK_TCK"))
        self._physical_memory_bytes = physical_memory_bytes()

    @staticmethod
    def _host_counters():
        try:
            fields = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
            values = [int(value) for value in fields]
            total = sum(values)
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            return total, idle
        except (FileNotFoundError, IndexError, ValueError):
            return 0, 0

    @staticmethod
    def _descendants(root_pids):
        stats = {}
        try:
            entries = list(Path("/proc").iterdir())
        except FileNotFoundError:
            return set()
        for entry in entries:
            if not entry.name.isdigit():
                continue
            record = _read_proc_stat(int(entry.name))
            if record is not None:
                stats[int(entry.name)] = record
        wanted = {int(pid) for pid in root_pids if int(pid) in stats}
        changed = True
        while changed:
            changed = False
            for pid, (parent, _ticks, _rss, _threads) in stats.items():
                if parent in wanted and pid not in wanted:
                    wanted.add(pid)
                    changed = True
        return wanted, stats

    @staticmethod
    def _owned_descendants(root_pids):
        """Walk only the manager-owned tree using Linux ``children`` files."""

        stats = {}
        owners = {}
        pending = deque((int(pid), int(pid)) for pid in root_pids)
        seen = set()
        while pending:
            pid, owner = pending.popleft()
            if pid in seen:
                continue
            seen.add(pid)
            record = _read_proc_stat(pid)
            if record is None:
                continue
            stats[pid] = record
            owners[pid] = owner
            pending.extend((child, owner) for child in _read_proc_children(pid))
        return set(stats), stats, owners

    def _sample_host(self, *, include_cpu=False, include_cgroup=False):
        now = time.monotonic()
        total, available = _read_meminfo()
        host_busy = 0.0
        if include_cgroup:
            cgroup_available = _cgroup_memory_available_bytes()
            if cgroup_available:
                available = min(available, cgroup_available) if available else cgroup_available
        if include_cpu:
            host_total, host_idle = self._host_counters()
            if self._previous_host is not None:
                previous_total, previous_idle = self._previous_host
                total_delta = host_total - previous_total
                idle_delta = host_idle - previous_idle
                if total_delta > 0:
                    host_busy = max(1, os.cpu_count() or 1) * max(
                        0.0, 1.0 - idle_delta / total_delta
                    )
            self._previous_host = (host_total, host_idle)
        return now, ResourceSample(
            process_cpu_cores=0.0,
            host_busy_cores=host_busy,
            process_pss_bytes=0,
            mem_available_bytes=available,
            physical_memory_bytes=self._physical_memory_bytes or total,
            cpu_count=max(1, os.cpu_count() or 1),
            sample_kind="host",
        )

    def sample_host(self):
        """Read only host available memory for the five-second fast path."""

        _now, value = self._sample_host()
        return value

    def _finish_process_sample(self, now, value, descendants, stats, owners, memory_reader, kind):
        pid_ticks = {pid: stats[pid][1] for pid in descendants}
        process_cpu = 0.0
        if self._previous_time is not None:
            elapsed = max(now - self._previous_time, 1e-6)
            process_cpu = (
                sum(
                    max(0, ticks - self._previous_pid_ticks.get(pid, ticks))
                    for pid, ticks in pid_ticks.items()
                )
                / self._ticks_per_second
                / elapsed
            )
        self._previous_time = now
        self._previous_pid_ticks = pid_ticks
        root_memory = {}
        root_cpu_seconds = {}
        process_threads = 0
        for pid in descendants:
            owner = owners.get(pid)
            if owner is None:
                continue
            root_memory[owner] = root_memory.get(owner, 0) + memory_reader(pid, stats[pid])
            root_cpu_seconds[owner] = (
                root_cpu_seconds.get(owner, 0.0)
                + stats[pid][1] / float(self._ticks_per_second)
            )
            process_threads += stats[pid][3]
        return ResourceSample(
            process_cpu_cores=process_cpu,
            host_busy_cores=value.host_busy_cores,
            process_pss_bytes=sum(root_memory.values()),
            mem_available_bytes=value.mem_available_bytes,
            physical_memory_bytes=value.physical_memory_bytes,
            cpu_count=value.cpu_count,
            root_pss_bytes=root_memory if kind == "detailed" else {},
            root_rss_bytes=root_memory if kind == "light" else {},
            root_cpu_seconds=root_cpu_seconds,
            process_thread_count=process_threads,
            sample_kind=kind,
        )

    def sample_light(self, root_pids):
        """Read RSS for only manager-owned descendants, not all host PIDs."""

        now, value = self._sample_host(include_cpu=True, include_cgroup=True)
        descendants, stats, owners = self._owned_descendants(root_pids)
        return self._finish_process_sample(
            now, value, descendants, stats, owners,
            lambda _pid, record: record[2], "light",
        )

    def sample(self, root_pids):
        """Return an expensive complete PSS sample for detailed mode."""

        now, value = self._sample_host(include_cpu=True, include_cgroup=True)
        descendants, stats = self._descendants(root_pids)
        root_set = {int(pid) for pid in root_pids}

        def root_owner(pid):
            seen = set()
            while pid in stats and pid not in seen:
                if pid in root_set:
                    return pid
                seen.add(pid)
                pid = stats[pid][0]
            return None

        owners = {pid: root_owner(pid) for pid in descendants}
        return self._finish_process_sample(
            now, value, descendants, stats, owners,
            lambda pid, _record: _read_proc_memory_bytes(pid), "detailed",
        )
