"""Run one process group at a time with sampled Unix memory and disk guardrails."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import monotonic

MIB = 1 << 20


def pressure():
    if sys.platform == "darwin":
        level = subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=5)
        return int(level) != 1
    if sys.platform == "linux":
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available, total = [int(info[k].split()[0]) for k in ("MemAvailable", "MemTotal")]
        return available < max(1024**2, total // 10)
    raise RuntimeError("expected Darwin or Linux")


def group_bytes(group):
    stats = subprocess.check_output(["ps", "-axo", "pgid=,rss="], timeout=5, text=True)
    return sum(int(rss) * 1024 for pgid, rss in (line.split() for line in stats.splitlines())
               if int(pgid) == group)


def stop(proc):
    # A failed driver may leave its training worker alive. Only signal the
    # isolated group created by this invocation, never the caller's group.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Darwin can return EPERM on the final kill as the last children
        # exit. Do not lose the stop reason, or ignore a surviving worker.
        if sys.platform != "darwin" or proc.poll() is None:
            raise
        states = subprocess.check_output(["ps", "-axo", "pgid=,state=,rss="], timeout=5, text=True)
        for line in states.splitlines():
            group, state, rss = line.split()
            # A large child may appear as ?E (exiting) with its address
            # space already released, before it disappears or becomes Z.
            if int(group) == proc.pid and not (state.startswith("Z") or ("E" in state and int(rss) == 0)):
                raise
    proc.wait(timeout=5)


def run(command, folder, env, *, timeout_s, rss_mib, reserve_mib):
    """Record an attempt even if its wall, RSS, pressure or disk guard trips."""
    start = monotonic()
    low = shutil.disk_usage(folder).free
    high = samples = 0
    reason = None
    with (folder / "stdout").open("xb") as out, (folder / "stderr").open("xb") as err:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                env=env, start_new_session=True)
        try:
            while True:
                try:
                    proc.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                samples += 1
                low = min(low, shutil.disk_usage(folder).free)
                high = max(high, group_bytes(proc.pid))
                if high >= rss_mib * MIB:
                    reason = "group RSS"
                elif low < reserve_mib * MIB:
                    reason = "disk reserve"
                elif pressure():
                    reason = "host pressure"
                elif monotonic() - start >= timeout_s:
                    reason = "wall limit"
                if reason:
                    break
        finally:
            if proc.returncode != 0:
                stop(proc)
    return dict(exit=proc.returncode, stop=reason, wall_s=monotonic() - start,
                samples=samples, sampled_group_bytes=high, minimum_free_bytes=low)
