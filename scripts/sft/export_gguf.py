"""T-035: merge our QLoRA adapter (T-034) into Gemma 4 E4B and export a q4_k_m GGUF.

Runs on a Colab VM via scripts/colab/sft_e2e.sh, after train_gemma4_qlora.py has pushed
<out-repo>-lora/final/. Replaces Unsloth's save_pretrained_gguf, which failed on the L4 on
2026-12-09 after 650/650 training steps (the log was lost with the VM). This path uses no
Unsloth: PEFT merges the adapter into the bf16 base on the CPU, and the pinned llama.cpp
release that llm_eval.sh serves with does the rest (convert_hf_to_gguf.py from its source at
the same tag, then the release's llama-quantize).

    python scripts/sft/export_gguf.py --lora-repo Zainul123/orthoagent-gemma4-e4b-sft-lora \
        --out-repo Zainul123/orthoagent-gemma4-e4b-sft-gguf

Output: <work>/gguf/<name>-Q4_K_M.gguf, uploaded to <out-repo> with export.json (provenance).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLAMA_BIN = Path("/content/llama")
LLAMA_SRC = Path("/content/llama.cpp")


def check_adapter_loaded(file_b: dict[str, float], model_b: dict[str, float]) -> int:
    """Refuse to export unless every lora_B in the model equals the adapter file's.

    PEFT initialises lora_B to zero, so a key it fails to map stays zero and the merge silently
    gives back the base model. Zero alone is no proof, though: Gemma 4 E4B's KV-shared layers
    (24-41) never train their k/v LoRA, which the file stores as zeros. So compare the |sum| of
    each tensor with the file's, module by module (PEFT names add `.default`).
    """
    model = {k.replace(".default.", "."): v for k, v in model_b.items()}
    if not file_b or not any(file_b.values()):
        raise SystemExit("adapter file has no lora_B weights, or they are all zero")
    if model.keys() != file_b.keys():
        raise SystemExit(f"model has {len(model)} LoRA modules, adapter file has {len(file_b)}")
    bad = [k for k, v in file_b.items() if abs(model[k] - v) > 1e-2 * max(abs(v), 1e-8)]
    if bad:
        raise SystemExit(
            f"{len(bad)} of {len(file_b)} lora_B weights differ from the adapter file "
            f"(not loaded?), e.g. {bad[0]}: file {file_b[bad[0]]}, model {model[bad[0]]}"
        )
    return len(file_b)


def merge(base: str, lora_dir: Path, out: Path) -> None:
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors import safe_open

    base_dir = Path(snapshot_download(base))
    arch = json.loads((base_dir / "config.json").read_text())["architectures"][0]
    model = getattr(transformers, arch).from_pretrained(
        base_dir, dtype=torch.bfloat16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(model, str(lora_dir))
    l1 = lambda t: float(t.detach().float().abs().sum())  # noqa: E731
    with safe_open(str(lora_dir / "adapter_model.safetensors"), "pt") as f:
        file_b = {k: l1(f.get_tensor(k)) for k in f.keys() if ".lora_B." in k}
    model_b = {n: l1(p) for n, p in model.named_parameters() if ".lora_B." in n}
    n_ok = check_adapter_loaded(file_b, model_b)
    n_zero = sum(v == 0 for v in file_b.values())
    print(f"adapter loaded: {n_ok} LoRA modules match the file ({n_zero} untrained)", flush=True)
    model = model.merge_and_unload()
    model.save_pretrained(str(out), max_shard_size="5GB")
    # tokenizer, chat template, processor/generation configs: the base's, unchanged by training
    for p in base_dir.iterdir():
        skip = p.suffix == ".safetensors" or p.name.endswith(".index.json")
        if p.is_file() and not skip and not (out / p.name).exists():
            shutil.copy(p, out / p.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-repo", required=True)
    ap.add_argument("--lora-subdir", default="final")
    ap.add_argument("--base", default="unsloth/gemma-4-E4B-it")  # bf16 twin of the 4-bit base
    ap.add_argument("--out-repo", required=True)
    ap.add_argument("--name", default="gemma4-e4b-sft")
    # "none" (T-035): stop at the bf16 GGUF in --work, no upload: the unquantized twin of a GGUF
    # we serve, evaluated on the same VM (~16 GB, not worth a Hub copy)
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--work", default="/content/sft")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    work = Path(args.work)
    merged, gguf_dir = work / "merged", work / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    lora_sha = api.model_info(args.lora_repo).sha
    d = snapshot_download(
        args.lora_repo,
        revision=lora_sha,
        allow_patterns=[f"{args.lora_subdir}/*"],
        local_dir=work / "lora-hub",
    )
    merge(args.base, Path(d) / args.lora_subdir, merged)

    subprocess.run(["bash", str(HERE.parent / "colab" / "llama_install.sh"), "--src"], check=True)
    env = dict(os.environ, PYTHONPATH=f"{LLAMA_SRC / 'gguf-py'}:{os.environ.get('PYTHONPATH', '')}")
    bf16 = work / f"{args.name}-bf16.gguf"
    convert = [sys.executable, str(LLAMA_SRC / "convert_hf_to_gguf.py"), str(merged)]
    subprocess.run([*convert, "--outtype", "bf16", "--outfile", str(bf16)], check=True, env=env)
    if args.quant.lower() == "none":
        print("EXPORT_DONE", json.dumps({"lora_repo": args.lora_repo, "lora_sha": lora_sha,
                                         "quant": "none", "file": str(bf16)}))  # fmt: skip
        return
    q = gguf_dir / f"{args.name}-{args.quant}.gguf"
    lib = f"{LLAMA_BIN}:{os.environ.get('LD_LIBRARY_PATH', '/usr/lib64-nvidia')}"
    quantize = [str(LLAMA_BIN / "llama-quantize"), str(bf16), str(q), args.quant]
    subprocess.run(quantize, check=True, env=dict(os.environ, LD_LIBRARY_PATH=lib))

    info = {"lora_repo": args.lora_repo, "lora_sha": lora_sha, "lora_subdir": args.lora_subdir}
    info |= {"base": args.base, "quant": args.quant, "llama_cpp": "b13056", "file": q.name}
    (gguf_dir / "export.json").write_text(json.dumps(info, indent=1))
    api.create_repo(args.out_repo, private=True, exist_ok=True)
    for f in (q, gguf_dir / "export.json"):
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=args.out_repo)
    print("EXPORT_DONE", json.dumps(info))


if __name__ == "__main__":
    main()
