"""Runs ON a Colab VM, sent by scripts/colab/launch.sh via `colab exec -f` (P-8, D-011).

Deliberately thin like scripts/kaggle/run.py: all training logic lives in the package. The
action and its inputs arrive as `colab exec --env` variables:
    OA_ACTION  setup | launch | peek | kill
    OA_REPO, OA_SHA        (setup)   clone the public repo, check out the exact pushed commit
    OA_SHA, OA_CONFIG      (launch)  start training DETACHED, output to /content/train.log;
                                     OA_CONFIG may list several configs "a.yaml,b.yaml": they
                                     run one after another on this VM (a queue: Colab gives one
                                     GPU session at a time)
    OA_TRAIN_ARGS          (launch)  optional extra args, e.g. --stop-after 800
    OA_CMD                 (launch)  orthoagent subcommand: train (default) | bench (T-013),
                                     or `shell`: run OA_TRAIN_ARGS as `bash <repo script> ...`
                                     (e.g. scripts/colab/llm_eval.sh, T-031); OA_CONFIG unused
    OA_TAIL                (peek)    log lines to show (default 15)
    OA_STALL_MIN           (peek)    minutes without a write (to the log or ACTIVITY_DIRS) that
                                     mean STALLED (default 60)
The HF token arrives as the file /content/.hf_token (`colab upload`) and only ever reaches the
training process's env: never argv, never printed.
Tested by tests/test_colab_launcher.py (importing this file must stay side-effect free).
"""

import contextlib
import os
import re
import shlex
import signal
import subprocess
import sys
from pathlib import Path

SRC = "/content/orthoagent"
LOG = "/content/train.log"
PID = "/content/train.pid"
TOKEN_FILE = "/content/.hf_token"
EXIT_RE = re.compile(r"^OA_EXIT (\d+)$", re.M)


STALL_MIN = 60  # default: no log write for this long = hung (env OA_STALL_MIN overrides)
# Job output folders: some phases write only there while train.log stays quiet (the RFT round
# samples for ~1 h into /content/rft/<round>/; IDEAS P-14). Any write in them counts as activity.
ACTIVITY_DIRS = (
    "/content/rft",
    "/content/runs",
    "/content/llm_eval",
    "/content/knee_eval",
    "/content/sft",
)


def last_write_age(log: str, dirs: tuple[str, ...], now: float) -> float | None:
    """Seconds since the newest write to the log or any file under dirs; None without a log."""
    if not os.path.exists(log):
        return None
    newest = os.path.getmtime(log)
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                with contextlib.suppress(OSError):  # a file may vanish mid-walk
                    newest = max(newest, os.path.getmtime(os.path.join(root, f)))
    return now - newest


def status(
    log_text: str | None, age_s: float | None = None, stall_s: float = STALL_MIN * 60
) -> tuple[str, int | None]:
    """RUNNING until the launch wrapper's exit line appears; then FINISHED (0) or FAILED.
    STALLED: no exit line and the log untouched for stall_s (age_s = seconds since the last
    write): a hung job that would otherwise keep the VM, and its compute units, for ever.
    IDLE: no log at all (None), so no job was ever launched on this VM (a lost launch exec)."""
    if log_text is None:
        return "IDLE", None
    m = EXIT_RE.findall(log_text)
    if not m:
        if age_s is not None and age_s > stall_s:
            return "STALLED", None
        return "RUNNING", None
    rc = int(m[-1])
    return ("FINISHED" if rc == 0 else "FAILED"), rc


def child_env(token_file: str | Path, sha: str, base: dict) -> dict:
    path = Path(token_file)
    token = path.read_text().strip() if path.exists() else ""
    if not token:
        raise SystemExit(f"HF_TOKEN missing: upload it first to {path} (colab upload).")
    if not token.startswith("hf_"):
        raise SystemExit(f"HF_TOKEN in {path} does not look like a Hugging Face token (hf_...).")
    # no tqdm bars from checkpoint uploads: they flood train.log (seen in T-021)
    return {
        **base,
        "HF_TOKEN": token,
        "ORTHOAGENT_GIT_SHA": sha[:7],
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }


def launch_cmd(
    src: str, config: str, n_gpu: int, log: str, extra: str = "", subcmd: str = "train"
) -> list[str]:
    """A shell wrapper that runs `orthoagent <subcmd>` once per config (comma-separated list,
    in order, continuing after a failure) and appends `OA_EXIT <rc>` to the log: rc is 0 only
    if every config succeeded."""
    if subcmd not in ("train", "bench", "shell"):
        raise SystemExit(f"OA_CMD must be train|bench|shell, got {subcmd!r}")
    q = shlex.quote(log)
    if subcmd == "shell":
        script = shlex.join(["bash", *shlex.split(extra)])
        return [
            "/bin/bash",
            "-c",
            f"cd {shlex.quote(src)}; : > {q}; {{ {script} >> {q} 2>&1; }}; echo OA_EXIT $? >> {q}",
        ]
    parts = [f"cd {shlex.quote(src)}", "rc=0", f": > {q}"]
    for cfg in [c.strip() for c in config.split(",") if c.strip()]:
        train = ["-m", "orthoagent.cli", subcmd, "--config", f"{src}/{cfg}"]
        if subcmd == "train":
            train += ["--output-root", "/content/runs"]
        train += shlex.split(extra)
        if n_gpu > 1 and subcmd == "train":
            train = ["-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}", *train]
        run = shlex.join([sys.executable, *train])
        parts.append(f"echo {shlex.quote('=== OA_CONFIG ' + cfg)} >> {q}")
        parts.append(f"{{ {run} >> {q} 2>&1 || rc=$?; }}")
    parts.append(f"echo OA_EXIT $rc >> {q}")
    return ["/bin/bash", "-c", "; ".join(parts)]


def sh(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, check=False).returncode
    if rc:
        raise SystemExit(f"command failed (exit {rc}): {' '.join(cmd)}")


def setup(repo: str, sha: str) -> None:
    if not os.path.exists(SRC):
        sh("git", "clone", "--quiet", f"https://github.com/{repo}.git", SRC)
    sh("git", "-C", SRC, "fetch", "--quiet", "origin", sha)
    sh("git", "-C", SRC, "checkout", "--quiet", sha)
    # Colab ships CUDA torch/torchvision; only light deps + the hub client install.
    sh(sys.executable, "-m", "pip", "install", "--quiet", "-e", f"{SRC}[hub]")
    print(f"SETUP OK at {sha[:7]}", flush=True)


def launch(sha: str, config: str, extra: str, subcmd: str = "train") -> None:
    if os.path.exists(LOG) and status(Path(LOG).read_text())[0] == "RUNNING":
        raise SystemExit(f"a run is already going (see {LOG}); peek or kill it first.")
    env = child_env(TOKEN_FILE, sha, dict(os.environ))
    import torch

    n_gpu = torch.cuda.device_count()
    print(f"GPUs: {n_gpu} x {torch.cuda.get_device_name(0) if n_gpu else 'none'}", flush=True)
    cmd = launch_cmd(SRC, config, n_gpu, LOG, extra, subcmd)
    print("+", cmd[-1], flush=True)
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)  # survives this exec call
    Path(PID).write_text(str(proc.pid))
    print(f"LAUNCHED pid={proc.pid} log={LOG}", flush=True)


def peek(tail: int) -> None:
    import time

    text = Path(LOG).read_text() if os.path.exists(LOG) else None
    print("\n".join((text or "").splitlines()[-tail:]))
    age = last_write_age(LOG, ACTIVITY_DIRS, time.time())
    stall_s = float(os.environ.get("OA_STALL_MIN", STALL_MIN)) * 60
    state, rc = status(text, age, stall_s)
    print(f"STATUS {state}" + ("" if rc is None else f" exit={rc}"), flush=True)


KILLED_RC = 137  # 128 + SIGKILL, like a shell reports it


def kill(pid_file: str = PID, log: str = LOG) -> None:
    """SIGKILL the whole training process group (the preemption test of T-012), then mark the
    log finished: the wrapper died too, so nobody else writes OA_EXIT, and without it the next
    launch would refuse ("a run is already going")."""
    pid = int(Path(pid_file).read_text())
    with contextlib.suppress(ProcessLookupError):  # already dead is fine
        os.killpg(pid, signal.SIGKILL)
    with open(log, "a") as f:
        f.write(f"\nOA_EXIT {KILLED_RC}\n")
    print(f"KILLED process group {pid}", flush=True)


def main() -> None:
    action = os.environ.get("OA_ACTION", "")
    if action == "setup":
        setup(os.environ["OA_REPO"], os.environ["OA_SHA"])
    elif action == "launch":
        launch(
            os.environ["OA_SHA"],
            os.environ["OA_CONFIG"],
            os.environ.get("OA_TRAIN_ARGS", ""),
            os.environ.get("OA_CMD", "train"),
        )
    elif action == "peek":
        peek(int(os.environ.get("OA_TAIL", "15")))
    elif action == "kill":
        kill()
    else:
        raise SystemExit(f"OA_ACTION must be setup|launch|peek|kill, got {action!r}")


if __name__ == "__main__":  # `colab exec -f` runs the file in the kernel as __main__
    main()
