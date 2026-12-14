"""scripts/colab/remote.py: the code `scripts/colab/launch.sh` runs on a Colab VM (P-8).

Lessons from T-012 encoded here: the HF token only ever travels as a file and a child env var
(never argv or printed output), and "is training done?" must not depend on /proc/<pid> (the
finished trainer stays a zombie of the Colab kernel), so the launch wrapper appends an exit line.
"""

import importlib.util
from pathlib import Path

import pytest

REMOTE_PY = Path(__file__).resolve().parents[1] / "scripts" / "colab" / "remote.py"
TOKEN = "hf_SECRETsecretSECRET123"


@pytest.fixture(scope="module")
def remote():
    spec = importlib.util.spec_from_file_location("colab_remote", REMOTE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # must not need torch/colab or run anything on import
    return mod


def test_status_running_finished_failed(remote):
    assert remote.status("step 25 loss 0.6\n") == ("RUNNING", None)
    assert remote.status("") == ("RUNNING", None)  # just launched: the wrapper truncated it
    assert remote.status(None) == ("IDLE", None)  # no log at all: nothing was launched here
    done = 'step 3000\n{"stop_reason": "max_steps"}\nOA_EXIT 0\n'
    assert remote.status(done) == ("FINISHED", 0)
    assert remote.status("Traceback ...\nOA_EXIT 1\n") == ("FAILED", 1)


def test_silent_log_is_stalled_and_the_peek_says_so(remote, tmp_path, monkeypatch, capsys):
    """Review F-02 / the 2026-12-08 lesson: a hung job never writes OA_EXIT, so the autostop
    watcher would keep a paid VM alive for ever. A log untouched for stall_s is STALLED, which
    autostop treats like FAILED (stop the VM: checkpoints are on the Hub). A finished log is
    never stalled, however old."""
    assert remote.status("step 5\n", age_s=3601, stall_s=3600) == ("STALLED", None)
    assert remote.status("step 5\n", age_s=10, stall_s=3600) == ("RUNNING", None)
    assert remote.status("OA_EXIT 0\n", age_s=99999, stall_s=3600) == ("FINISHED", 0)
    log = tmp_path / "train.log"
    log.write_text("step 5\n")
    import os

    os.utime(log, (0, 0))  # untouched since 1970
    monkeypatch.setattr(remote, "LOG", str(log))
    monkeypatch.setenv("OA_STALL_MIN", "60")
    remote.peek(1)
    assert "STATUS STALLED" in capsys.readouterr().out


def test_a_job_writing_only_its_output_folder_is_not_stalled(remote, tmp_path, monkeypatch, capsys):
    """IDEAS P-14 (2026-12-14): the T-039 RFT round samples for about an hour, writing only to
    /content/rft/<round>/, while train.log stays quiet. A train.log-only check called that healthy
    job STALLED, and autostop would have stopped the VM. Activity anywhere in the job's output
    folders counts; a job silent everywhere is still STALLED."""
    import os

    log = tmp_path / "train.log"
    log.write_text("=== RFT rft1\n")
    os.utime(log, (0, 0))
    out = tmp_path / "rft" / "rft1"
    out.mkdir(parents=True)
    sample = out / "samples-xray-synthetic.jsonl"
    sample.write_text("{}\n")  # written just now
    monkeypatch.setattr(remote, "LOG", str(log))
    monkeypatch.setattr(remote, "ACTIVITY_DIRS", (str(tmp_path / "rft"), str(tmp_path / "nope")))
    monkeypatch.setenv("OA_STALL_MIN", "60")
    remote.peek(1)
    assert "STATUS RUNNING" in capsys.readouterr().out

    os.utime(sample, (0, 0))  # now silent everywhere: really hung
    remote.peek(1)
    assert "STATUS STALLED" in capsys.readouterr().out


def test_no_log_is_idle_and_autostop_releases_the_vm(remote, tmp_path, monkeypatch, capsys):
    """2026-12-10: a launch exec dropped before the job started. The peek of a VM without a
    log said RUNNING, so launch.sh's dropped-exec check and the autostop watcher both believed
    a job that never existed, and an L4 sat idle for half an hour. No log means IDLE: nothing
    runs there, so the dropped-exec check fails (the caller retries) and autostop stops it."""
    monkeypatch.setattr(remote, "LOG", str(tmp_path / "never-written.log"))
    remote.peek(5)
    assert "STATUS IDLE" in capsys.readouterr().out
    ctl = (Path(__file__).parents[1] / "scripts/colab/ctl.sh").read_text()
    idle = next(line for line in ctl.splitlines() if '"STATUS IDLE")' in line)
    assert "colab stop" in idle and "exit 1" in idle
    launch = (Path(__file__).parents[1] / "scripts/colab/launch.sh").read_text()
    assert 'grep -q "STATUS RUNNING"' in launch  # only a job that exists counts as started


def test_launch_retries_setup_and_launch_execs():
    """2026-12-10: an exec's reply was lost twice (once mid-launch, once in setup, where the CLI
    then waited out its 15-minute timeout). Setup and launch each get short timeouts and three
    tries; a launch retry is safe because the VM refuses a second run."""
    launch = (Path(__file__).parents[1] / "scripts/colab/launch.sh").read_text()
    for action in ("OA_ACTION=setup", "OA_ACTION=launch"):
        before = launch.split(action)[0]
        assert before.rfind("for try in 1 2 3") > before.rfind("done"), action
    assert "a run is already going" in launch


def test_autostop_stops_the_vm_on_stalled():
    text = (Path(__file__).parents[1] / "scripts/colab/ctl.sh").read_text()
    assert '"STATUS STALLED"' in text.split("autostop)")[1].split(";;")[0]


def test_child_env_reads_token_file_and_sets_sha(remote, tmp_path):
    tok = tmp_path / ".hf_token"
    tok.write_text(f"  {TOKEN}\n")
    env = remote.child_env(tok, sha="abcdef1234567", base={"PATH": "/bin"})
    assert env["HF_TOKEN"] == TOKEN
    assert env["ORTHOAGENT_GIT_SHA"] == "abcdef1"
    assert env["PATH"] == "/bin"


@pytest.mark.parametrize("content", [None, "", "SHA256:notatoken"])
def test_child_env_refuses_missing_or_bad_token(remote, tmp_path, content):
    tok = tmp_path / ".hf_token"
    if content is not None:
        tok.write_text(content)
    with pytest.raises(SystemExit) as exc:
        remote.child_env(tok, sha="abc1234", base={})
    assert "HF_TOKEN" in str(exc.value)


def test_launch_command_never_contains_the_token(remote):
    cmd = remote.launch_cmd("/content/orthoagent", "configs/x.yaml", n_gpu=1, log="/c/train.log")
    joined = " ".join(cmd)
    assert TOKEN not in joined
    assert "orthoagent.cli train --config /content/orthoagent/configs/x.yaml" in joined
    assert "--output-root /content/runs" in joined
    assert "OA_EXIT" in joined and "/c/train.log" in joined
    assert "torch.distributed.run" not in joined


def test_launch_command_uses_torchrun_for_multi_gpu(remote):
    cmd = remote.launch_cmd("/content/orthoagent", "configs/x.yaml", n_gpu=2, log="/c/train.log")
    assert "--nproc_per_node=2" in " ".join(cmd)


def test_launch_command_passes_extra_train_args(remote):
    cmd = remote.launch_cmd("/s", "c.yaml", n_gpu=1, log="/l", extra="--stop-after 800")
    assert "--stop-after 800" in " ".join(cmd)


def test_launch_command_runs_bench_single_process(remote):
    cmd = remote.launch_cmd(
        "/s", "c.yaml", n_gpu=2, log="/l", extra="--grid precision=fp16,fp32", subcmd="bench"
    )
    joined = " ".join(cmd)
    assert "orthoagent.cli bench --config /s/c.yaml" in joined
    assert "--grid precision=fp16,fp32" in joined
    assert "torch.distributed.run" not in joined and "--output-root" not in joined


def test_launch_command_queues_several_configs(remote, tmp_path):
    """Colab gives one GPU session at a time: a comma-separated config list runs in order on
    one VM, keeps going after a failure, and the final exit line reports any failure."""
    import subprocess

    log = tmp_path / "train.log"
    cmd = remote.launch_cmd(str(tmp_path), "a.yaml, b.yaml", n_gpu=1, log=str(log))
    joined = " ".join(cmd)
    assert joined.index("/a.yaml") < joined.index("/b.yaml")
    assert joined.count("orthoagent.cli train") == 2
    # Run the wrapper for real with a python that fails on the first config only.
    fake = tmp_path / "fakepy"
    fake.write_text('#!/bin/bash\n[[ "$*" == *a.yaml* ]] && { echo boom; exit 3; }; echo ok\n')
    fake.chmod(0o755)
    script = cmd[-1].replace(remote.sys.executable, str(fake))
    subprocess.run(["/bin/bash", "-c", script], check=True)
    text = log.read_text()
    assert "=== OA_CONFIG a.yaml" in text and "boom" in text and "ok" in text
    assert remote.status(text) == ("FAILED", 3)


def test_launch_command_shell_runs_a_repo_script(remote):
    cmd = remote.launch_cmd(
        "/s", "c.yaml", n_gpu=1, log="/l", extra="scripts/x.sh a b", subcmd="shell"
    )
    assert "bash scripts/x.sh a b" in cmd[-1] and "OA_EXIT" in cmd[-1]
    assert "orthoagent.cli" not in cmd[-1]


def test_kill_marks_the_log_finished(remote, tmp_path):
    import subprocess

    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    pid_file, log = tmp_path / "train.pid", tmp_path / "train.log"
    pid_file.write_text(str(proc.pid))
    log.write_text("step 1\n")
    remote.kill(str(pid_file), str(log))
    assert proc.wait(timeout=5) == -9
    assert remote.status(log.read_text()) == ("FAILED", remote.KILLED_RC)
    remote.kill(str(pid_file), str(log))  # already dead: still fine


def test_llm_eval_pushes_only_its_own_tag():
    """2026-12-09: llm_eval.sh shares /content/llm_eval between the SFT and base runs of one VM,
    and pushed the whole folder, so SFT results landed in llm_eval/gemma4-e4b-base/ too."""
    text = (Path(__file__).parents[1] / "scripts/colab/llm_eval.sh").read_text()
    push = text.split("push() {")[1].split("}")[0]
    assert "allow_patterns" in push and "$TAG-*" in push


def test_rft_round_samples_train_cases_with_train_prompts_only():
    """T-039: the round samples the student on TRAIN cases with the train-only prompt pools
    (eval cases or prompts in the training data would void the eval), and waits on its sampling
    cells only (a bare `wait` would also wait for llama-server and the heartbeat, for ever)."""
    import re

    text = (Path(__file__).parents[1] / "scripts/colab/rft.sh").read_text()
    sampling = text[text.index('python -m orthoagent.cli eval-scenarios "${LLM[@]}"') :]
    sampling = sampling[: sampling.index("pids+=")]
    for flag in ("--split train", "--prompts train", "--with-tools", "--repeats", "--temperature"):
        assert flag in sampling or flag in text.split("LLM=(")[1].split(")")[0], flag
    assert "--base-data" in text and "SKIP_BASE=1" in text
    assert re.search(r"^\s*wait\s*$", text, re.M) is None


def test_rft_round_takes_known_knobs_as_arguments():
    """launch.sh --cmd shell runs `bash <script> <args>`: no env reaches the script, so knobs come
    as KEY=VALUE arguments. An unknown one stops the script before it touches anything."""
    import subprocess

    rft = Path(__file__).parents[1] / "scripts/colab/rft.sh"
    r = subprocess.run(["bash", str(rft), "REPEAT=6"], capture_output=True, text=True)
    assert r.returncode == 2 and "unknown knob: REPEAT=6" in r.stderr


def test_unsloth_version_pins_live_in_one_script():
    """Every job that trains or merges a LoRA installs Unsloth the same way (T-035 compares a
    merge against GGUFs that sft_e2e.sh exported: a drifted pin would confound it)."""
    colab = Path(__file__).parents[1] / "scripts/colab"
    pinned = sorted(f.name for f in colab.glob("*.sh") if "transformers==" in f.read_text())
    assert pinned == ["unsloth_install.sh"]
    for name in ("sft_e2e.sh", "t035_bf16.sh"):
        assert "bash scripts/colab/unsloth_install.sh" in (colab / name).read_text(), name
