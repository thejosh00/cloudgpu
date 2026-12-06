"""Self-terminating billing guard: idle window and lifetime cap. Stdlib-only; runs on the instance.

``cloudgpu up`` arms this when the profile sets ``auto_terminate_hours``: the module
copies itself to /etc/cloudgpu/autoterminate.py, writes a root-only config (Lambda API
key, instance id, deadline, idle window), and installs a systemd timer that re-runs the
check every few minutes. The instance terminates itself via the Lambda API when either
rule fires, so a forgotten ``cloudgpu down`` stops billing even with no machine watching:

- the hard ceiling: the deadline (``auto_terminate_hours`` after the latest ``up``) has
  passed, whatever the activity reads; or
- idleness, when ``idle_terminate_minutes`` is set (> 0): this run reads idle and no
  active reading has been seen for that many minutes.

Each ``up`` re-arms, so the deadline and the idle clock both start again at the latest
``up``. When the window is 0 or absent (a config from before idle termination included)
only the ceiling applies, and no idle state is read or written.

Before the request, when the bucket sync is installed, the guard runs one final sync
(``final_sync``) with the same rules as ``cloudgpu down``'s (``datasync_setup.final``):
timer stopped, a run in progress waited for, one fresh run of the existing unit that must
succeed and record a success at or after its start. It is limited to
``FINAL_LIMIT_SECONDS`` in total; stopping the bill wins, so past the limit or after a
failure the guard requests termination anyway. The attempt, and which rule fired, is
recorded once per arming (root-only, beside the config, keyed by the deadline): a retried
request does not sync again, and a retry after an idle termination keeps terminating even
if activity reads differently by then (the sync timer is already stopped). One line per
guard termination, naming the rule, is appended to ``<persistent dir>/cloudgpu/guard.log``, the only thing
the guard writes off the instance's own disk; a failure to write either never blocks
termination.

Each ``--check`` logs one line reading the instance's activity (``read_activity``): GPU
utilisation from nvidia-smi, ComfyUI's /queue on loopback, and running jobs in
ai-toolkit's SQLite database (opened read-only); which apps are read is the app registry's
``activity`` (remote/apps/registry.py), recorded in the config by ``arm``. Each source is active, idle (including
an app that isn't installed or running) or unknown (it couldn't be read); combined, any
active source makes the instance active, else any unknown one makes it unknown. With an
idle window, an active reading moves the last-active time kept in root-only state beside
the config (``IDLE_STATE_PATH``; ``arm`` starts it at the arming time). An unknown reading
means "can't tell": it neither counts as idle nor resets the clock, so while readings are
unknown only the ceiling can terminate. A missing or unreadable idle state never
terminates for idleness: that run starts the clock again from now.

Everything else lives on the instance-local disk (root-owned; the config is mode 600) and
dies with the instance. This file must
stay standalone (stdlib imports only, no package-relative imports): the /etc copy runs
outside the package via ``python3 /etc/cloudgpu/autoterminate.py --check``. The one exception,
``app_activity``, imports the app registry only when loaded as part of the package (``arm``
writes what it returns into the config, which is where the /etc copy finds the app readers).
"""

from __future__ import annotations

import calendar
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import NamedTuple

ETC_DIR = "/etc/cloudgpu"
SCRIPT_PATH = f"{ETC_DIR}/autoterminate.py"
CONF_PATH = f"{ETC_DIR}/autoterminate.json"
UNIT_NAME = "cloudgpu-autoterminate"
API_BASE = "https://cloud.lambda.ai/api/v1"
USER_AGENT = "cloudgpu/0.1.0"
# Where the final sync's outcome for the current deadline is recorded (root-only).
FINAL_RECORD_PATH = f"{ETC_DIR}/autoterminate-final.json"
# When the instance was last seen active, for the idle window (root-only).
IDLE_STATE_PATH = f"{ETC_DIR}/autoterminate-idle.json"
# The whole final sync, from deciding to sync to sending the request (plan v2, Phase 3).
FINAL_LIMIT_SECONDS = 10 * 60
FINAL_POLL_SECONDS = 5
# Kept out of the sync's share of the limit for the guard log write, which is on a network
# filesystem that can hang; the guard stops waiting for it after this long.
GUARD_LOG_WAIT_SECONDS = 15
# Appended to on the persistent filesystem, beside cloudgpu/state.json.
GUARD_LOG_NAME = "guard.log"

# The bucket sync, as datasync_setup.py installs it. Repeated because this file must stay
# standalone; tests/test_autoterminate_final_3_5.py fails if they drift apart.
SYNC_UNIT = "cloudgpu-datasync"
SYNC_SPEC_PATH = f"{ETC_DIR}/datasync.json"
SYNC_SERVICE_PATH = f"/etc/systemd/system/{SYNC_UNIT}.service"
SYNC_TIMER_PATH = f"/etc/systemd/system/{SYNC_UNIT}.timer"
SYNC_LAST_SUCCESS = "/var/lib/cloudgpu-sync/last-success"

# Activity (plan v2, Phase 6). A GPU counts as busy above this utilisation: an idle GPU with
# models loaded reads 0%, and real work (sampling, training) reads well above it.
GPU_BUSY_ABOVE_PERCENT = 10
NVIDIA_SMI = "nvidia-smi"
# ComfyUI listens on loopback only, on remote/apps/comfyui.py's COMFYUI_PORT. This file can't
# import it (the /etc copy runs standalone), so it is repeated here; tests/test_app_registry.py
# checks the two agree.
COMFYUI_PORT = 8188
COMFYUI_QUEUE_URL = f"http://127.0.0.1:{COMFYUI_PORT}/queue"
# ai-toolkit keeps its jobs in this SQLite file at the root of its app dir
# (<persistent dir>/apps/ai-toolkit, remote/apps/aitoolkit.py); upstream's Job.status.
AITOOLKIT_DB_RELPATH = ("apps", "ai-toolkit", "aitk_db.db")
AITOOLKIT_RUNNING_STATUS = "running"
# Every activity read (a command, a request, waiting on a db lock) is cut off after this.
ACTIVITY_TIMEOUT_SECONDS = 5
ACTIVE, IDLE, UNKNOWN = "active", "idle", "unknown"


def log(msg: str) -> None:
    print(f">>> {msg}", file=sys.stderr, flush=True)


def _sudo(*cmd: str) -> None:
    subprocess.run(["sudo", *cmd], check=True, timeout=60)


def _sudo_install(content: str, dest: str, mode: str) -> None:
    """Write ``content`` to a root-owned file via a private temp file + sudo install."""
    tmp = f"/tmp/cloudgpu-{os.path.basename(dest)}.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(content)
    try:
        _sudo("install", "-o", "root", "-g", "root", "-m", mode, tmp, dest)
    finally:
        os.remove(tmp)


def unit_texts() -> tuple[str, str]:
    """(service, timer) unit file contents (pure; testable without sudo)."""
    service = f"""[Unit]
Description=cloudgpu auto-terminate check

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 {SCRIPT_PATH} --check
"""
    timer = """[Unit]
Description=cloudgpu auto-terminate: cap instance lifetime

[Timer]
OnBootSec=2min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
"""
    return service, timer


def parse_key_file(text: str) -> str:
    """Extract the API key from LAMBDA_API_KEY=... lines."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("LAMBDA_API_KEY="):
            key = line.split("=", 1)[1].strip()
            if key:
                return key
    raise ValueError("key file has no LAMBDA_API_KEY=... line")


def arm(hours: float, instance_id: str, key_file: str, persistent_dir: str | None = None,
        idle_minutes: float = 0) -> int:
    """Install the root-only config + self-copy + systemd timer. Returns the deadline epoch.

    ``idle_minutes`` > 0 also terminates after that long with no activity; the idle clock
    starts now, so a fresh arming gets a full window. 0 turns idle termination off."""
    try:
        with open(key_file) as f:
            api_key = parse_key_file(f.read())
    finally:
        # Transferred for this handoff only (the root copy is canonical): remove it even
        # when parsing fails, so a bad file never lingers in ubuntu's home.
        os.remove(key_file)

    now = int(time.time())
    deadline = now + int(hours * 3600)
    conf = {
        "instance_id": instance_id,
        "deadline_epoch": deadline,
        "api_key": api_key,
        "armed_at": now,
        "hours": hours,
        "persistent_dir": persistent_dir,
        "idle_terminate_minutes": idle_minutes if idle_minutes > 0 else 0,
        # Which apps' activity to read and how, from the app registry: the /etc copy can't read it.
        "activity": app_activity(),
    }
    _sudo("install", "-d", "-o", "root", "-g", "root", "-m", "755", ETC_DIR)
    _sudo_install(json.dumps(conf, indent=2) + "\n", CONF_PATH, "600")
    if idle_minutes > 0:
        _sudo_install(json.dumps(_idle_record(conf, now)) + "\n", IDLE_STATE_PATH, "600")
    else:
        _sudo("rm", "-f", IDLE_STATE_PATH)
    with open(os.path.abspath(__file__)) as f:
        _sudo_install(f.read(), SCRIPT_PATH, "644")
    service, timer = unit_texts()
    _sudo_install(service, f"/etc/systemd/system/{UNIT_NAME}.service", "644")
    _sudo_install(timer, f"/etc/systemd/system/{UNIT_NAME}.timer", "644")
    _sudo("systemctl", "daemon-reload")
    _sudo("systemctl", "enable", "--now", f"{UNIT_NAME}.timer")
    log(
        f"Auto-terminate armed: instance {instance_id} terminates at "
        f"{time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(deadline))} "
        f"({hours:g}h from now)"
        + (f", or after {idle_minutes:g} minutes idle" if idle_minutes > 0 else "")
        + ". Re-run 'cloudgpu up' to extend."
    )
    return deadline


def disarm() -> None:
    """Remove the timer + config (idempotent; silent when never armed)."""
    timer_unit = f"/etc/systemd/system/{UNIT_NAME}.timer"
    if not (os.path.exists(CONF_PATH) or os.path.exists(timer_unit)):
        return
    subprocess.run(
        ["sudo", "systemctl", "disable", "--now", f"{UNIT_NAME}.timer"],
        check=False, timeout=60,
    )
    _sudo("rm", "-f", CONF_PATH, SCRIPT_PATH, FINAL_RECORD_PATH, IDLE_STATE_PATH,
          f"/etc/systemd/system/{UNIT_NAME}.service", timer_unit)
    _sudo("systemctl", "daemon-reload")
    log("Auto-terminate disarmed.")


def due(conf: dict, now: float) -> bool:
    return now >= float(conf["deadline_epoch"])


def terminate(conf: dict) -> None:
    """Ask the Lambda API to terminate this instance."""
    body = json.dumps({"instance_ids": [conf["instance_id"]]}).encode()
    req = urllib.request.Request(
        f"{API_BASE}/instance-operations/terminate",
        data=body,
        headers={
            "Authorization": f"Bearer {conf['api_key']}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60):
        pass


def _stamp(when: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when))


def _last_success() -> tuple[float, str] | None:
    """(seconds, text) of the sync's last good run, or None (read directly: we are root)."""
    try:
        with open(SYNC_LAST_SUCCESS) as f:
            text = f.read().strip()
        return calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ")), text
    except (OSError, ValueError):
        return None


class _CutOff(Exception):
    """The final sync's time limit was reached."""


def _left(end: float) -> float:
    left = end - time.monotonic()
    if left <= 0:
        raise _CutOff
    return left


def _systemctl(end: float, *args: str) -> subprocess.CompletedProcess:
    """One systemctl call, never allowed to run past the limit."""
    return subprocess.run(["systemctl", *args], check=False, capture_output=True, text=True,
                          timeout=min(60.0, _left(end)))


def _sync_state(end: float, prop: str) -> str:
    done = _systemctl(end, "show", f"--property={prop}", "--value", f"{SYNC_UNIT}.service")
    return (done.stdout or "").strip()


def final_sync(limit: float = FINAL_LIMIT_SECONDS - GUARD_LOG_WAIT_SECONDS) -> str:
    """The guard's final sync, within ``limit`` seconds. Returns the outcome as one phrase.

    Same rules as ``datasync_setup.final``: stop the timer, wait for a run in progress
    rather than join it, run the service once more, and count it only on the unit's
    result and a last-success time at or after its start. Unlike ``down``'s, the timer is
    not started again after a failure (termination follows at once), and nothing here
    raises: every way it can end is an outcome, and termination is requested after it.
    Only systemctl is run; the bucket key is never read or passed.
    """
    if not all(os.path.exists(p) for p in (SYNC_SPEC_PATH, SYNC_SERVICE_PATH, SYNC_TIMER_PATH)):
        return "no sync installed"
    end = time.monotonic() + limit

    def failed(why: str) -> str:
        last = _last_success()
        return f"failed: {why}; last success {last[1] if last else 'never'}"

    try:
        if _systemctl(end, "stop", f"{SYNC_UNIT}.timer").returncode != 0:
            return failed("the sync timer could not be stopped")
        waited = False
        while _sync_state(end, "ActiveState") in ("activating", "deactivating"):
            if not waited:
                log("A sync run is in progress; waiting for it to finish...")
                waited = True
            time.sleep(min(FINAL_POLL_SECONDS, _left(end)))
        log("Running the final sync...")
        started = int(time.time())
        try:
            # Starting a oneshot returns when its run has ended, non-zero if it failed.
            code = subprocess.run(["systemctl", "start", f"{SYNC_UNIT}.service"], check=False,
                                  timeout=_left(end)).returncode
        except subprocess.TimeoutExpired:
            raise _CutOff from None
        result = _sync_state(end, "Result")
        if code != 0 or result != "success":
            return failed(f"the run's result was {result or 'unknown'}")
        last = _last_success()
        if last is None or last[0] < started:
            return failed("the run recorded no new success")
        return f"synced at {last[1]}"
    except _CutOff:
        last = _last_success()
        return f"cut off at the time limit; last success {last[1] if last else 'never'}"
    except subprocess.TimeoutExpired:
        if time.monotonic() >= end:
            last = _last_success()
            return f"cut off at the time limit; last success {last[1] if last else 'never'}"
        return failed("systemctl did not answer")
    except (OSError, subprocess.SubprocessError) as e:
        return failed(str(e))


def _attempted(conf: dict) -> tuple[str, str] | None:
    """(rule, outcome) of this arming's final sync, or None if not attempted.

    Keyed by the deadline, which every arming sets afresh; a record from before the idle
    rule has no rule and was the ceiling's."""
    try:
        with open(FINAL_RECORD_PATH) as f:
            record = json.load(f)
        if record.get("deadline_epoch") == conf["deadline_epoch"]:
            return str(record.get("rule") or CEILING_RULE), str(record.get("outcome"))
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _record_attempt(conf: dict, rule: str, outcome: str, now: float) -> None:
    try:
        fd = os.open(FINAL_RECORD_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"deadline_epoch": conf["deadline_epoch"], "rule": rule,
                       "outcome": outcome, "at": _stamp(now)}, f)
    except OSError as e:
        log(f"could not record the final sync attempt ({e}); a retry will sync again")


def append_guard_log(conf: dict, outcome: str, now: float, rule: str = "") -> None:
    """One line on the persistent filesystem that outlives the instance. Never raises.

    That filesystem is writable by the app user, so as root: no symlink is followed (for
    the cloudgpu directory or the file), nothing is created but the file, and anything but
    a regular file is left alone (O_NONBLOCK, so a FIFO can't hold termination up).
    """
    persistent_dir = conf.get("persistent_dir")
    if not persistent_dir:
        log("not writing the guard log: the persistent filesystem was not given when armed")
        return
    line = (f"{_stamp(now)} guard terminating instance {conf['instance_id']}: "
            + (f"{rule}; " if rule else "") + f"final sync {outcome}\n")
    directory = os.path.join(persistent_dir, "cloudgpu")
    try:
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(GUARD_LOG_NAME, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW
                         | os.O_NONBLOCK, 0o644, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError(f"{GUARD_LOG_NAME} is not a regular file")
            os.write(fd, line.encode())
        finally:
            os.close(fd)
    except OSError as e:
        log(f"could not write {os.path.join(directory, GUARD_LOG_NAME)}: {e}")


class Reading(NamedTuple):
    """One source's (or the combined) activity: ACTIVE, IDLE or UNKNOWN, and why."""
    state: str
    reason: str


def read_gpu() -> Reading:
    """Busy if any GPU's utilisation is above GPU_BUSY_ABOVE_PERCENT; unknown if unreadable."""
    smi = shutil.which(NVIDIA_SMI)
    if smi is None:
        return Reading(UNKNOWN, f"{NVIDIA_SMI} not found")
    try:
        done = subprocess.run([smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              check=False, capture_output=True, text=True,
                              timeout=ACTIVITY_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return Reading(UNKNOWN, f"nvidia-smi did not answer within {ACTIVITY_TIMEOUT_SECONDS:g}s")
    except (OSError, subprocess.SubprocessError) as e:
        return Reading(UNKNOWN, f"nvidia-smi could not run: {e}")
    if done.returncode != 0:
        return Reading(UNKNOWN, f"nvidia-smi failed (exit {done.returncode})")
    try:
        values = [int(line.strip()) for line in (done.stdout or "").splitlines() if line.strip()]
    except ValueError:
        return Reading(UNKNOWN, f"nvidia-smi gave unreadable utilisation {done.stdout.strip()!r}")
    if not values:
        return Reading(UNKNOWN, "nvidia-smi listed no GPU")
    shown = "/".join(f"{v}%" for v in values)
    if max(values) > GPU_BUSY_ABOVE_PERCENT:
        return Reading(ACTIVE, f"utilisation {shown} (above {GPU_BUSY_ABOVE_PERCENT}%)")
    return Reading(IDLE, f"utilisation {shown} (at most {GPU_BUSY_ABOVE_PERCENT}%)")


def read_comfyui() -> Reading:
    """Busy if ComfyUI's queue has a running or pending prompt; idle if it isn't running."""
    # No proxy: the request is to loopback, whatever the environment says.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(COMFYUI_QUEUE_URL, timeout=ACTIVITY_TIMEOUT_SECONDS) as resp:
            queue = json.loads(resp.read(1 << 20))
    except urllib.error.HTTPError as e:
        return Reading(UNKNOWN, f"/queue answered HTTP {e.code}")
    except urllib.error.URLError as e:
        if isinstance(e.reason, ConnectionRefusedError):
            return Reading(IDLE, "not running")
        if isinstance(e.reason, (TimeoutError, OSError)) and "timed out" in str(e.reason):
            return Reading(UNKNOWN, f"/queue did not answer within {ACTIVITY_TIMEOUT_SECONDS:g}s")
        return Reading(UNKNOWN, f"/queue could not be read: {e.reason}")
    except TimeoutError:
        return Reading(UNKNOWN, f"/queue did not answer within {ACTIVITY_TIMEOUT_SECONDS:g}s")
    except (OSError, ValueError) as e:
        return Reading(UNKNOWN, f"/queue could not be read: {e}")
    running = queue.get("queue_running") if isinstance(queue, dict) else None
    pending = queue.get("queue_pending") if isinstance(queue, dict) else None
    if not isinstance(running, list) or not isinstance(pending, list):
        return Reading(UNKNOWN, "/queue answer has no queue_running/queue_pending lists")
    if running or pending:
        return Reading(ACTIVE, f"queue {len(running)} running, {len(pending)} pending")
    return Reading(IDLE, "queue empty")


def aitoolkit_db_path(persistent_dir: str) -> str:
    return os.path.join(persistent_dir, *AITOOLKIT_DB_RELPATH)


def read_aitoolkit(persistent_dir: str | None) -> Reading:
    """Busy if ai-toolkit's database has a running job; idle if the app or db isn't there.

    The db is opened read-only (``mode=ro``: never created, written or rolled back, no
    journal made) and closed straight after one SELECT, so the only lock taken is SQLite's
    shared read lock for that query; a writer holding it is waited on for at most
    ACTIVITY_TIMEOUT_SECONDS, then the reading is unknown.
    """
    if not persistent_dir:
        return Reading(UNKNOWN, "the persistent filesystem was not given when armed")
    path = aitoolkit_db_path(persistent_dir)
    if not os.path.isdir(os.path.dirname(path)):
        return Reading(IDLE, "not installed")
    if not os.path.exists(path):
        return Reading(IDLE, "no job database")
    uri = f"file:{urllib.parse.quote(path)}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True, timeout=ACTIVITY_TIMEOUT_SECONDS,
                              isolation_level=None, check_same_thread=False)
        try:
            # Checked first: SQLite reads a double-quoted name that is no column as a
            # string, so a renamed column would otherwise match nothing and look idle.
            columns = {row[1] for row in con.execute("PRAGMA table_info(Job)")}
            if not {"name", "status"} <= columns:
                return Reading(UNKNOWN, "job database has no Job table with name and status")
            rows = con.execute("SELECT name FROM Job WHERE status = ?",
                               (AITOOLKIT_RUNNING_STATUS,)).fetchall()
        finally:
            con.close()
    except sqlite3.Error as e:
        return Reading(UNKNOWN, f"job database could not be read: {e}")
    if rows:
        names = ", ".join(str(r[0]) for r in rows)
        return Reading(ACTIVE, f"{len(rows)} job running ({names})")
    return Reading(IDLE, "no job running")


def combine(readings: dict[str, Reading]) -> Reading:
    """Active if any source is, else unknown if any is, else idle; the reason names the
    sources that decided it."""
    for state in (ACTIVE, UNKNOWN, IDLE):
        deciding = [f"{name}: {r.reason}" for name, r in readings.items() if r.state == state]
        if deciding:
            return Reading(state, "; ".join(deciding))
    return Reading(UNKNOWN, "no source read")


def app_activity() -> dict[str, list[str]]:
    """Each app's activity reader from the app registry (remote/apps/registry.py): app name ->
    [reader function in this file, conf keys passed to it]. Only inside the package; the /etc
    copy runs standalone and reads what ``arm`` wrote into its config instead."""
    if not __package__:
        return {}
    from .apps import registry  # package only: the standalone copy never gets here
    return registry.activity_readers()


def _app_source(reader: str, args: list):
    """A source calling this file's ``reader`` (looked up when read, so a test's fake counts);
    a name that isn't one of this file's readers reads unknown."""
    def read():
        fn = globals().get(reader) if reader.startswith("read_") and reader != "read_activity" else None
        if not callable(fn):
            return Reading(UNKNOWN, f"no activity reader {reader!r}")
        return fn(*args)
    return read


def read_activity(conf: dict) -> Reading:
    """Read every source at once, each in a daemon thread bounded beyond its own timeout,
    so a source that hangs (a stuck filesystem, say) is unknown instead of holding the
    guard up. The sources are the GPU and each app's reader, as ``arm`` recorded them in the
    conf (from the app registry); a conf without them, inside the package, reads the registry."""
    activity = conf["activity"] if "activity" in conf else app_activity()
    sources = {"gpu": read_gpu}
    for app, (reader, *keys) in activity.items():
        sources[app] = _app_source(reader, [conf.get(key) for key in keys])
    results: dict[str, Reading] = {}

    def run(name, read):
        try:
            results[name] = read()
        except Exception as e:  # a reader bug is an unreadable source, never a crash
            results[name] = Reading(UNKNOWN, f"read failed: {e!r}")

    threads = {name: threading.Thread(target=run, args=(name, read), daemon=True)
               for name, read in sources.items()}
    for t in threads.values():
        t.start()
    for name, t in threads.items():
        t.join(ACTIVITY_TIMEOUT_SECONDS + 2)
    readings = {name: results.get(name) or Reading(UNKNOWN, "did not answer in time")
                for name in sources}
    return combine(readings)


def _read_logged(conf: dict) -> Reading:
    """This ``--check``'s one activity reading, logged. Never raises: a failure is unknown."""
    try:
        reading = read_activity(conf)
    except Exception as e:
        reading = Reading(UNKNOWN, f"could not be read: {e!r}")
    log(f"activity: {reading.state} ({reading.reason})")
    return reading


def idle_window_minutes(conf: dict) -> float:
    """The conf's idle window; 0 (off) when absent, 0, negative or unreadable."""
    try:
        minutes = float(conf.get("idle_terminate_minutes") or 0)
    except (TypeError, ValueError):
        return 0.0
    return minutes if minutes > 0 else 0.0


def _idle_record(conf: dict, last_active: float) -> dict:
    # Keyed by the deadline so state left by an earlier arming is never taken for this one.
    return {"deadline_epoch": conf["deadline_epoch"], "last_active": last_active}


def _load_last_active(conf: dict) -> float | None:
    """When this arming was last seen active, or None if the state is missing or bad."""
    try:
        with open(IDLE_STATE_PATH) as f:
            record = json.load(f)
        if record.get("deadline_epoch") != conf["deadline_epoch"]:
            return None
        last = record.get("last_active")
        if isinstance(last, bool) or not isinstance(last, (int, float)):
            return None
        return float(last)
    except (OSError, ValueError, AttributeError):
        return None


def _save_last_active(conf: dict, when: float) -> None:
    try:
        fd = os.open(IDLE_STATE_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(_idle_record(conf, when), f)
    except OSError as e:
        log(f"could not record the idle clock ({e}); idleness can't terminate until it can")


def idle_rule(conf: dict, reading: Reading, now: float) -> str | None:
    """Advance the idle clock with this reading; the rule's name if idleness is due.

    Off (None, nothing read or written) without a window. Active resets the clock to now;
    unknown leaves it as it is; only an idle reading with no active one for the whole
    window is due. A missing or unreadable clock is started again from now and never due.
    """
    window = idle_window_minutes(conf)
    if not window:
        return None
    last = _load_last_active(conf)
    if last is None:
        log("idle clock missing or unreadable; starting it again from now")
        _save_last_active(conf, now)
        return None
    if reading.state == ACTIVE:
        _save_last_active(conf, now)
        return None
    quiet = (now - last) / 60
    if reading.state == IDLE and quiet >= window:
        return f"idle for {quiet:.0f} minutes (window {window:g})"
    log(f"last active {quiet:.0f} minutes ago (idle window {window:g} minutes)")
    return None


CEILING_RULE = "hard ceiling reached"


def check() -> int:
    """Timer entry point (runs as root from the /etc copy every few minutes)."""
    try:
        with open(CONF_PATH) as f:
            conf = json.load(f)
    except (OSError, ValueError) as e:
        log(f"no valid config at {CONF_PATH}: {e}")
        return 1
    reading = _read_logged(conf)
    now = time.time()
    earlier = _attempted(conf)
    if earlier is not None:
        # Decided on an earlier run (the sync timer is stopped): only the request is retried.
        rule, outcome = earlier
        log(f"terminating: {rule}; the final sync was already attempted ({outcome})")
    else:
        idle = idle_rule(conf, reading, now)
        if due(conf, now):
            rule = CEILING_RULE
        elif idle is not None:
            rule = idle
        else:
            log(f"deadline in {(float(conf['deadline_epoch']) - now) / 3600:.1f}h; nothing to do")
            return 0
        log(f"terminating: {rule}; final sync first "
            f"(at most {FINAL_LIMIT_SECONDS / 60:g} minutes)")
        outcome = final_sync()
        log(f"final sync: {outcome}")
        _record_attempt(conf, rule, outcome, time.time())
        # In a thread with a bound, so a hung network filesystem can't hold termination up.
        writer = threading.Thread(target=append_guard_log,
                                  args=(conf, outcome, time.time(), rule), daemon=True)
        writer.start()
        writer.join(GUARD_LOG_WAIT_SECONDS)
        if writer.is_alive():
            log(f"gave up waiting for the guard log after {GUARD_LOG_WAIT_SECONDS}s")
    log(f"terminating instance {conf['instance_id']} via the Lambda API...")
    try:
        terminate(conf)
    except (urllib.error.URLError, OSError) as e:
        log(f"terminate request failed ({e}); the timer retries in a few minutes")
        return 1
    log("termination requested")
    return 0


if __name__ == "__main__":
    sys.exit(check() if "--check" in sys.argv else 0)
