"""Kaggle script-kernel launcher. TEMPLATE: scripts/kaggle/push.sh fills the __PLACEHOLDERS__.

Runs on Kaggle, not locally. It is deliberately thin: clone the exact commit, install, train
with auto-resume. All logic lives in the package, so Kaggle, Colab and the laptop run the same
code. Secrets (Kaggle -> Add-ons -> Secrets, attach to the notebook):
    HF_TOKEN   Hugging Face write token, starts with hf_ (checkpoint store). Required.
    GH_TOKEN   GitHub personal access token (ghp_... / github_pat_...). Only used if the
               anonymous clone fails, i.e. the repo is private. NOT an SSH key or fingerprint.

Secrets never go into a command line: argv is printed here and in tracebacks.
Tested by tests/test_kaggle_launcher.py (importing this file must stay side-effect free).
"""

import base64
import os
import subprocess
import sys

REPO = "__REPO__"
SHA = "__SHA__"
CONFIG = "__CONFIG__"
SRC = "/kaggle/working/orthoagent"


def clean(value: str | None) -> str | None:
    """Secrets pasted into Kaggle often carry spaces/newlines; empty means absent."""
    value = (value or "").strip()
    return value or None


def hf_token_problem(token: str | None) -> str | None:
    if not token:
        return (
            "HF_TOKEN missing. Kaggle -> this notebook -> Add-ons -> Secrets: add HF_TOKEN"
            " and tick it for this notebook."
        )
    if not token.startswith("hf_"):
        return "HF_TOKEN does not look like a Hugging Face token (expected hf_...)."
    return None


def sh(*cmd: str, cwd: str | None = None, env: dict | None = None, runner=subprocess.run):
    """Run a command, echo it, and on failure exit with a short message (no traceback)."""
    shown = " ".join(cmd)
    print("+", shown, flush=True)
    rc = runner(cmd, cwd=cwd, env=env, check=False).returncode
    if rc:
        raise SystemExit(f"command failed (exit {rc}): {shown}")


def git_auth_env(token: str) -> dict:
    """Token for github.com via git's env config (git >= 2.31), never via argv or URL."""
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        **os.environ,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}",
        "GIT_TERMINAL_PROMPT": "0",
    }


def clone(repo: str, dest: str, gh_token: str | None, runner=subprocess.run) -> dict | None:
    """Anonymous clone first (public repo); retry with GH_TOKEN. Returns the git env to reuse."""
    url = f"https://github.com/{repo}.git"
    try:
        sh("git", "clone", "--quiet", url, dest, runner=runner)
        return None
    except SystemExit:
        if not gh_token:
            raise SystemExit(
                f"cannot clone {url}: make the repo public or add a GH_TOKEN secret"
                " (a GitHub personal access token with read access)."
            ) from None
    print("anonymous clone failed; retrying with GH_TOKEN", flush=True)
    env = git_auth_env(gh_token)
    try:
        sh("git", "clone", "--quiet", url, dest, env=env, runner=runner)
    except SystemExit:
        raise SystemExit(
            f"cannot clone {url} with GH_TOKEN either: check it is a valid GitHub personal"
            " access token (ghp_... or github_pat_...) with read access to the repo."
        ) from None
    return env


def main() -> None:
    from kaggle_secrets import UserSecretsClient  # only exists on Kaggle

    secrets = UserSecretsClient()

    def secret(name: str) -> str | None:
        # Labels are case-sensitive; accept GH_TOKEN or gh_token. Kaggle answers HTTP 400
        # when the secret is not attached to this notebook.
        for label in (name, name.lower()):
            try:
                return clean(secrets.get_secret(label))
            except Exception:
                pass
        return None

    hf_token = secret("HF_TOKEN")
    if problem := hf_token_problem(hf_token):
        sys.exit(problem)
    gh_token = secret("GH_TOKEN")
    print(f"secrets: HF_TOKEN ok, GH_TOKEN {'present' if gh_token else 'absent'}", flush=True)
    os.environ["HF_TOKEN"] = hf_token
    os.environ["ORTHOAGENT_GIT_SHA"] = SHA[:7]

    env = None
    if not os.path.exists(SRC):
        env = clone(REPO, SRC, gh_token)
    sh("git", "-C", SRC, "fetch", "--quiet", "origin", SHA, env=env)
    sh("git", "-C", SRC, "checkout", "--quiet", SHA)
    # torch/torchvision are preinstalled with CUDA on Kaggle; only light deps + hub client.
    sh(sys.executable, "-m", "pip", "install", "--quiet", "-e", f"{SRC}[hub]")

    import torch

    n_gpu = torch.cuda.device_count()
    print(f"GPUs: {n_gpu} x {torch.cuda.get_device_name(0) if n_gpu else 'none'}", flush=True)
    train = [
        "-m",
        "orthoagent.cli",
        "train",
        "--config",
        f"{SRC}/{CONFIG}",
        "--output-root",
        "/kaggle/working/runs",
    ]
    if n_gpu > 1:
        dist = ["-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}"]
        sh(sys.executable, *dist, *train, cwd=SRC)
    else:
        sh(sys.executable, *train, cwd=SRC)


if __name__ == "__main__":  # Kaggle runs the script (as a notebook cell) under __main__
    main()
