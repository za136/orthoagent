"""Kaggle script-kernel launcher. TEMPLATE: scripts/kaggle/push.sh fills the __PLACEHOLDERS__.

Runs on Kaggle, not locally. It is deliberately thin: clone the exact commit, install, train
with auto-resume. All logic lives in the package, so Kaggle, Colab and the laptop run the same
code. Secrets (Kaggle -> Add-ons -> Secrets, attach to the notebook):
    HF_TOKEN   Hugging Face write token (checkpoint store, see core/store.py). Required.
    GH_TOKEN   GitHub token with read access. Optional: only needed if the repo is private.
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


def secret(name: str) -> str | None:
    # Kaggle secret labels are case-sensitive; accept GH_TOKEN or gh_token.
    # Kaggle answers HTTP 400 when the secret is not attached to this notebook.
    for label in (name, name.lower()):
        try:
            return secrets.get_secret(label)
        except Exception:
            pass
    return None


hf_token = secret("HF_TOKEN")
if not hf_token:
    sys.exit(
        "HF_TOKEN not available to this notebook. Kaggle -> this notebook -> Add-ons -> Secrets:"
        " add HF_TOKEN and tick it for this notebook, then push again."
    )
os.environ["HF_TOKEN"] = hf_token
os.environ["ORTHOAGENT_GIT_SHA"] = SHA[:7]
gh_token = secret("GH_TOKEN")
auth = f"x-access-token:{gh_token}@" if gh_token else ""
print(f"secrets: HF_TOKEN ok, GH_TOKEN {'ok' if gh_token else 'absent (public clone)'}", flush=True)

if not os.path.exists(SRC):
    sh("git", "clone", "--quiet", f"https://{auth}github.com/{REPO}.git", SRC)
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
