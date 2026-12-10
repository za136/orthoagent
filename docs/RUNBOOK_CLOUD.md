# Runbook: Kaggle, Colab and the Hugging Face checkpoint store

Golden rule: **the cloud runs a pushed commit plus a config file, never a notebook full of
code.** Notebooks are 10-line launchers. If a session dies, relaunching the same config
anywhere continues the same run (D-006, D-007).

## One-time setup (T-011)

1. **Hugging Face**
   - Create a write token: huggingface.co → Settings → Access Tokens → "Write".
   - Create the private model repo `orthoagent-runs`. `HubStore` also creates it on first use.
   - Laptop: `uv tool install "huggingface_hub[cli]"` then `hf auth login`.
2. **Kaggle**
   - kaggle.com → Settings → API → "Create New Token" → save the token as `~/.kaggle/access_token`
     (`chmod 600`).
   - `uv tool install kaggle --with six`, then check with `kaggle kernels list --mine`.
   - Phone verification is required on the Kaggle account for GPU + internet.
   - Add-ons → Secrets: add `HF_TOKEN` (starts with `hf_`). The repo is public, so `GH_TOKEN`
     is not needed. If the repo goes private again, `GH_TOKEN` must be a GitHub personal access
     token (`github_pat_...`/`ghp_...`, read-only "Contents"), **not** an SSH key or its
     `SHA256:...` fingerprint.
   - **Secrets only reach versions started from the Kaggle editor.** Versions pushed by the
     CLI get HTTP 400 for every secret (seen 2026-12-07, versions 5–6). See "Launch on Kaggle".
3. **Colab**
   - Left sidebar → 🔑 Secrets: add `HF_TOKEN` and enable notebook access.

## Launch on Kaggle (T4x2)

```bash
git push                                            # Kaggle can only run pushed commits
scripts/kaggle/push.sh configs/fracture/cls_synth_gpu.yaml   # uploads the code for that SHA
# The CLI-started version fails fast with "HF_TOKEN missing" (no secrets for CLI runs). Then:
# kaggle.com -> open the notebook -> Edit -> Add-ons -> Secrets: HF_TOKEN ticked
#            -> Save Version -> "Save & Run All (Commit)"   (NOT "Quick Save", which never runs)
kaggle kernels status <kaggle-user>/oa-<run-id>     # running / complete / error
kaggle kernels output <kaggle-user>/oa-<run-id> -p /tmp/out   # logs after it ends
```

- The launcher (`scripts/kaggle/run.py`) clones the exact SHA, installs the package, and uses
  `torchrun --nproc_per_node=2` when it sees 2 GPUs.
- **Accelerator:** verify on the first push which GPU Kaggle assigns (the log prints
  `GPUs: N x <name>`). If it is not T4x2, set Notebook → Settings → Accelerator → "GPU T4 x2"
  in the Kaggle UI once, then re-push. Record what worked in HANDOFF.md.
- Kaggle sessions stop after about 12 h, and the weekly GPU quota is about 30 h. Checkpoints
  every 10 min mean you lose at most 10 min.

## Launch on Colab from the laptop (`colab` CLI): the default GPU path (D-011)

`uv tool install google-colab-cli`; first use opens a browser for OAuth. `colab skill` prints
the full manual. One command per run (P-8, verified live 2026-12-07):

```bash
scripts/colab/launch.sh configs/fracture/X.yaml [--gpu T4|L4|A100] [--train-args "--stop-after 800"]
scripts/colab/ctl.sh peek oa-<run-id>     # log tail + STATUS RUNNING | FINISHED exit=0 | FAILED exit=N
scripts/colab/ctl.sh kill oa-<run-id>     # SIGKILL training (preemption test); VM stays up
scripts/colab/ctl.sh stop oa-<run-id>     # ALWAYS: idle VMs burn compute units
```

Throughput grid instead of training (T-013): `--cmd bench --session oa-bench-t4 --train-args
"--grid precision=fp32,fp16 --grid num_workers=0,2 --out /content/bench.jsonl"`, then
`colab download -s oa-bench-t4 /content/bench.jsonl docs/experiments/X.jsonl`.

`launch.sh` refuses uncommitted/unpushed work, creates (or reuses) session `oa-<run-id>`, uploads
the HF token as a file, runs `scripts/colab/remote.py` (setup at the pushed SHA, then detached
training that appends `OA_EXIT <rc>` to `/content/train.log`). Gotcha: on 2026-12-07 `colab exec`
over the legacy tunnel hung on 4 of 5 calls (no error, forever); `colab --public-api exec` was
reliable, but the public API answers 403 to `new`/`sessions` for this account. So the scripts
use the public API for `exec` only and wrap each exec in a hard `timeout`.

What the scripts do by hand (the T-012 recipe):

```bash
colab new -s oa-run --gpu T4          # L4/A100 may answer HTTP 503 = no capacity: retry or use T4
colab upload -s oa-run ~/.cache/huggingface/token /content/.hf_token   # token never in code/argv
colab exec -s oa-run -f setup.py      # clone REPO, fetch, checkout SHA, pip install -e .[hub]
colab exec -s oa-run -f launch.py     # Popen(train ..., start_new_session=True) > /content/train.log
colab exec -s oa-run -f peek.py       # tail the log; repeat
colab stop -s oa-run                  # ALWAYS: idle VMs burn compute units
```

- `launch.py` reads `/content/.hf_token` into `HF_TOKEN` in the child env only, and sets
  `ORTHOAGENT_GIT_SHA`. Never block `colab exec` on training: run it detached and poll the log.
- "Is it done?": check the log for the final JSON (`"stop_reason"`), not `/proc/<pid>`: the
  finished trainer stays a zombie of the kernel and `/proc/<pid>` still exists.
- Preemption test used for T-012: `os.killpg(pid, SIGKILL)`, `colab stop`, then a **new**
  session with the same config → `resumed_from` = last Hub checkpoint.
- Colab Secrets (`userdata.get`) need the browser UI; with the CLI use the upload above.

### Living with lost VMs (learned 2026-12-08/09)
- **The laptop is the session's keep-alive.** When it suspends, Colab CLI sessions die within
  ~20 minutes (seen twice: a U-Net and an SFT run stopped ~20 min after the laptop slept). VMs
  also died once with the laptop awake. Plan every GPU job to be killed at any time:
  - training resumes from the Hub (`core/store.py`; the SFT script uses `hub_strategy=checkpoint`);
  - eval scripts push results after every step (`llm_eval.sh`, `bench3d.sh`, the YOLO baseline);
  - after a wake, check `colab sessions` and the Hub, then relaunch the same command.
- **Queue jobs** with a laptop-side chain: wait for the previous job's `ctl.sh autostop SESSION`
  watcher PID to exit, then `launch.sh` the next one (one session per GPU type at a time). The
  chains sleep with the laptop too and wake up to dead sessions: kill them and relaunch by hand.
- **Capacity:** A100 and G4 answered HTTP 503 all day on 2026-12-08, and H100 is not entitled
  on this account. L4 (24 GB, bf16) is the big-job GPU, T4 the default.
- `ctl.sh autostop SESSION [MIN]` stops the VM once the job reports FINISHED/FAILED/STALLED, or
  after 6 unanswered polls. STALLED = no log write for `OA_STALL_MIN` minutes (default 60; set it
  higher for a job with a known long silent phase): a hung job no longer holds a VM for ever.

## Launch on Colab in the browser (T4 / L4 / A100)

New notebook → Runtime → Change runtime type → GPU. One cell:

```python
import os, subprocess, sys
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
REPO, SHA, CONFIG = "za136/orthoagent", "main", "configs/fracture/cls_synth_gpu.yaml"
if not os.path.exists("/content/orthoagent"):
    subprocess.run(["git", "clone", "-q", f"https://github.com/{REPO}.git",
                    "/content/orthoagent"], check=True)
subprocess.run(["git", "-C", "/content/orthoagent", "checkout", "-q", SHA], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/orthoagent[hub]"], check=True)
!cd /content/orthoagent && python -m orthoagent.cli train --config {CONFIG} --output-root /content/runs
```

- **L4 / A100: use bf16.** Copy the config with `precision: bf16`. The copy gets a different
  run id, which is correct, because it is a different experiment.
- To **resume a Kaggle run on Colab**, use the **same config file unchanged**. The trainer
  pulls `<run_id>/` from the HF Hub and continues.
- Colab disconnects when the browser is idle. Training keeps checkpointing; re-run the cell
  after reconnecting.

## Pull a run to the laptop

```bash
hf download <hf-user>/orthoagent-runs --include "<run_id>/*" --local-dir runs/
uv run orthoagent eval-agent --checkpoint runs/<run_id> --n 200
```

## Datasets in the cloud

- Small, public datasets (FracAtlas, a few GB): upload once as a **Kaggle Dataset** (attach it to
  the kernel through `dataset_sources` in kernel-metadata) and/or as an **HF dataset**
  (Colab: `hf download` into `/content/data`).
- Set `data.root` in the config to the mounted path (`/kaggle/input/<name>` on Kaggle).
  Adapters must not hard-code paths.

## Use the tools from any MCP client (T-037)

`orthoagent mcp` serves every tool of a registry plus the grounding gate (`check_report`) over
MCP stdio. A client such as Claude Code or Claude Desktop can then call the same deterministic
tools as our agent loop, and ask the gate whether its report is grounded in this session's calls.
Install the extra first: `uv sync --extra torch --extra mcp`.

Claude Code (project scope):
```bash
claude mcp add orthoagent -- uv --directory /path/to/orthoagent run orthoagent mcp \
  --dataset fracatlas --checkpoint runs/fa-cls-r18-<hash>
```
Claude Desktop (`claude_desktop_config.json`):
```json
{"mcpServers": {"orthoagent": {"command": "uv",
  "args": ["--directory", "/path/to/orthoagent", "run", "orthoagent", "mcp", "--combined"]}}}
```
The same flags as `orthoagent agent` choose the tools: `--dataset synthetic|fracatlas|grazpedwri`,
`--checkpoint`/`--detector` for our models, `--axis-model` for GRAZ angulation, and `--combined`
to add the knee tools. One server process holds one session's ledger. Restart it, or start a
new client, to reset what `check_report` counts as evidence.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `config hash ... expected ...` on resume | the config changed. Resume needs the identical config; a change means a new run |
| Resumed at step 0 in the cloud | HF_TOKEN missing, or `hub.repo_id` not set in the config |
| `CUDA out of memory` | lower `batch_size`, raise `grad_accum_steps` (same effective batch), use fp16/bf16 |
| DDP hangs at start | one rank crashed: read the full log; often a dataset path that exists on one rank only |
| Slow epochs, GPU util low | data loading is the bottleneck: raise `num_workers` (4 on Kaggle), pre-resize images once |
