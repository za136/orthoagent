"""Kaggle script-kernel launcher. TEMPLATE: scripts/kaggle/push.sh fills the __PLACEHOLDERS__.

Runs on Kaggle, not locally. It is deliberately thin: clone the exact commit, install, train
with auto-resume. All logic lives in the package, so Kaggle, Colab and the laptop run the same
code. Secrets (Kaggle -> Add-ons -> Secrets, attach to the notebook):
    GH_TOKEN   GitHub token with read access to the repo (private repo clone)
    HF_TOKEN   Hugging Face write token (checkpoint store, see core/store.py)
"""

import os
import subprocess
import sys

REPO = "__REPO__"
SHA = "__SHA__"
CONFIG = "__CONFIG__"
SRC = "/kaggle/working/orthoagent"


def sh(*cmd: str, cwd: str | None = None) -> None:
    shown = " ".join(c if "x-access-token" not in c else "<clone-url>" for c in cmd)
    print("+", shown, flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


from kaggle_secrets import UserSecretsClient  # noqa: E402  (only exists on Kaggle)

secrets = UserSecretsClient()


def secret(name: str) -> str:
    # Kaggle secret labels are case-sensitive; accept GH_TOKEN or gh_token.
    try:
        return secrets.get_secret(name)
    except Exception:
        return secrets.get_secret(name.lower())


gh_token = secret("GH_TOKEN")
os.environ["HF_TOKEN"] = secret("HF_TOKEN")
os.environ["ORTHOAGENT_GIT_SHA"] = SHA[:7]

if not os.path.exists(SRC):
    sh("git", "clone", "--quiet", f"https://x-access-token:{gh_token}@github.com/{REPO}.git", SRC)
sh("git", "-C", SRC, "fetch", "--quiet", "origin", SHA)
sh("git", "-C", SRC, "checkout", "--quiet", SHA)
# torch/torchvision are preinstalled with CUDA on Kaggle; only light deps + hub client install.
sh(sys.executable, "-m", "pip", "install", "--quiet", "-e", f"{SRC}[hub]")

import torch  # noqa: E402

n_gpu = torch.cuda.device_count()
print(f"GPUs: {n_gpu} x {torch.cuda.get_device_name(0) if n_gpu else 'none'}", flush=True)
train = ["-m", "orthoagent.cli", "train", "--config", f"{SRC}/{CONFIG}",
         "--output-root", "/kaggle/working/runs"]
if n_gpu > 1:
    sh(sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}", *train, cwd=SRC)
else:
    sh(sys.executable, *train, cwd=SRC)
