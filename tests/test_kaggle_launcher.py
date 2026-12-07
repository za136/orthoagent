"""scripts/kaggle/run.py: secrets handling and cloning (regression tests for the T-012 failures).

Kaggle runs once produced `https://x-access-token: SHA256:... @github.com/...` (a whitespace-
padded SSH fingerprint stored as GH_TOKEN) and the failure traceback printed the secret.
"""

import base64
import importlib.util
import subprocess
from pathlib import Path

import pytest

RUN_PY = Path(__file__).resolve().parents[1] / "scripts" / "kaggle" / "run.py"
TOKEN = "ghp_SECRETsecretSECRET123"


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("kaggle_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # must not need kaggle_secrets/torch or run anything on import
    return mod


class FakeRunner:
    """Stands in for subprocess.run; fails the first `fail_first` calls."""

    def __init__(self, fail_first: int = 0):
        self.calls: list[tuple[tuple[str, ...], dict | None]] = []
        self.fail_first = fail_first

    def __call__(self, cmd, cwd=None, env=None, check=False):
        self.calls.append((tuple(cmd), env))
        rc = 128 if len(self.calls) <= self.fail_first else 0
        return subprocess.CompletedProcess(cmd, rc)


def test_clean_strips_whitespace_and_empties(run):
    assert run.clean("  hf_abc \n") == "hf_abc"
    assert run.clean("   ") is None
    assert run.clean(None) is None


def test_hf_token_must_look_like_an_hf_token(run):
    assert run.hf_token_problem("hf_abcdefghijklmnop") is None
    assert "missing" in run.hf_token_problem(None)
    assert "hf_" in run.hf_token_problem("SHA256:g17Urx7wWHHc2uBg4WjT8voTC")


def test_public_clone_never_uses_the_token(run, capsys):
    runner = FakeRunner()
    run.clone("owner/repo", "/tmp/dest", gh_token=TOKEN, runner=runner)
    ((cmd, env),) = runner.calls
    assert "https://github.com/owner/repo.git" in cmd
    assert env is None
    assert TOKEN not in capsys.readouterr().out


def test_private_clone_passes_token_via_env_not_argv(run, capsys):
    runner = FakeRunner(fail_first=1)
    run.clone("owner/repo", "/tmp/dest", gh_token=TOKEN, runner=runner)
    assert len(runner.calls) == 2
    cmd, env = runner.calls[1]
    assert all(TOKEN not in part for part in cmd)
    header = env["GIT_CONFIG_VALUE_0"]
    assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    assert base64.b64decode(header.split()[-1]).decode() == f"x-access-token:{TOKEN}"
    assert TOKEN not in capsys.readouterr().out


def test_failed_clone_error_does_not_leak_token(run, capsys):
    runner = FakeRunner(fail_first=2)
    with pytest.raises(SystemExit) as exc:
        run.clone("owner/repo", "/tmp/dest", gh_token=TOKEN, runner=runner)
    assert TOKEN not in str(exc.value)
    assert TOKEN not in capsys.readouterr().out


def test_failed_clone_without_token_says_what_to_do(run):
    with pytest.raises(SystemExit) as exc:
        run.clone("owner/repo", "/tmp/dest", gh_token=None, runner=FakeRunner(fail_first=1))
    assert "GH_TOKEN" in str(exc.value)
