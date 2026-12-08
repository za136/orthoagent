"""T-034: QLoRA fine-tune of Gemma 4 E4B on our teacher trajectories (T-033), then GGUF (T-035).

Runs on a Colab GPU (L4 preferred: bf16) via scripts/colab/sft_e2e.sh. Student = Gemma 4 E4B-it
(Apache-2.0, ungated): MedGemma 2 E4B's own base architecture and chat template (D-019). Recipe
follows Unsloth's Gemma 4 guide (FastModel, 4-bit, LoRA on language layers only), with OUR label
masking: only the model's own text is trained (tool calls, the <|tool_response> hand-over, the
final report); tool RESULTS, which Gemma renders inside the model turn, are masked
(orthoagent.evals.sft.train_spans), so the student never learns to predict tool outputs.

Preemption-safe like our trainer: checkpoints every --save-steps go to the private HF repo
<out-repo>-lora (hub_strategy="checkpoint"); a fresh VM resumes from its last-checkpoint.
Output: <work>/gguf/*.gguf (q4_k_m) uploaded to the private repo <out-repo>-gguf.

    python scripts/sft/train_gemma4_qlora.py --data-repo Zainul123/orthoagent-sft --data-dir v1 \
        --out-repo Zainul123/orthoagent-gemma4-e4b-sft --max-steps 650
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path


def load_rows(repo: str, path: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    f = hf_hub_download(repo, path, repo_type="dataset")
    return [json.loads(line) for line in open(f)]


def encode(rows, tok, render, max_seq):
    from orthoagent.evals.sft import token_labels, train_spans

    out, dropped = [], 0
    for ex in rows:
        text = render.apply_chat_template(ex["messages"], tools=ex["tools"], tokenize=False)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc["input_ids"]) > max_seq:
            dropped += 1
            continue
        labels = token_labels(enc["input_ids"], enc["offset_mapping"], train_spans(text))
        out.append(
            {
                "input_ids": enc["input_ids"],
                "attention_mask": [1] * len(enc["input_ids"]),
                "labels": labels,
            }
        )
    print(f"encoded {len(out)} examples, dropped {dropped} longer than {max_seq} tokens")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-repo", default="Zainul123/orthoagent-sft")
    ap.add_argument("--data-dir", default="v2")  # T-046: X-ray + knee (sft-mix)
    ap.add_argument("--model", default="unsloth/gemma-4-E4B-it")
    ap.add_argument("--out-repo", required=True)
    ap.add_argument("--work", default="/content/sft")
    ap.add_argument("--max-steps", type=int, default=650)  # ~1 epoch of v2 at bs 2 x accum 4
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=2304)  # v2 knee MRI examples reach ~2100
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--quant", default="q4_k_m")
    args = ap.parse_args()

    from unsloth import FastModel  # noqa: I001 - unsloth must be imported before transformers

    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import Trainer, TrainingArguments

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    lora_repo, gguf_repo = f"{args.out_repo}-lora", f"{args.out_repo}-gguf"
    api = HfApi()
    for r in (lora_repo, gguf_repo):
        api.create_repo(r, private=True, exist_ok=True)

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq,
        load_in_4bit=True,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.r,
        lora_alpha=args.r,
        lora_dropout=0,
        bias="none",
        random_state=3407,
        use_gradient_checkpointing="unsloth",
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)  # Gemma 4 may come back as a processor
    render = tok if getattr(tok, "chat_template", None) else tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    def split(name: str) -> list[dict]:
        rows = load_rows(args.data_repo, f"{args.data_dir}/{name}.jsonl")
        return encode(rows, tok, render, args.max_seq)

    train, val = split("train"), split("val")
    sample = train[0]
    print("TRAINED TEXT OF EXAMPLE 0:", tok.decode([t for t in sample["labels"] if t != -100]))

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda key, v: [b[key] + [v] * (n - len(b[key])) for b in batch]  # noqa: E731
        return {
            "input_ids": torch.tensor(pad("input_ids", pad_id)),
            "attention_mask": torch.tensor(pad("attention_mask", 0)),
            "labels": torch.tensor(pad("labels", -100)),
        }

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    targs = TrainingArguments(
        output_dir=str(work / "ckpt"),
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        warmup_steps=20,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        weight_decay=0.001,
        optim="adamw_8bit",
        bf16=bf16,
        fp16=not bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=args.save_steps,
        save_total_limit=2,
        seed=3407,
        report_to="none",
        remove_unused_columns=False,
        push_to_hub=True,
        hub_model_id=lora_repo,
        hub_private_repo=True,
        hub_strategy="checkpoint",
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(val[:64]),
        data_collator=collate,
    )
    # resume after a lost VM: the Hub holds last-checkpoint/ (optimizer, scheduler, RNG, step)
    resume = None
    try:
        d = snapshot_download(
            lora_repo, allow_patterns=["last-checkpoint/*"], local_dir=work / "hub"
        )
        if glob.glob(os.path.join(d, "last-checkpoint", "trainer_state.json")):
            resume = os.path.join(d, "last-checkpoint")
            print("RESUMING from", resume)
    except Exception as e:  # noqa: BLE001 - a fresh run has nothing to resume
        print("no hub checkpoint:", type(e).__name__)
    trainer.train(resume_from_checkpoint=resume)
    print("FINAL_LOG", json.dumps(trainer.state.log_history[-3:]))
    model.save_pretrained(str(work / "lora"))
    tokenizer.save_pretrained(str(work / "lora"))
    api.upload_folder(repo_id=lora_repo, folder_path=str(work / "lora"), path_in_repo="final")

    model.save_pretrained_gguf(str(work / "gguf"), tokenizer, quantization_method=args.quant)
    ggufs = sorted(glob.glob(str(work / "gguf" / "**" / "*.gguf"), recursive=True))
    ggufs += sorted(glob.glob(str(work / "*.gguf")))
    print("GGUF files:", ggufs)
    for g in ggufs:
        api.upload_file(path_or_fileobj=g, path_in_repo=Path(g).name, repo_id=gguf_repo)
    print("SFT_DONE", json.dumps({"lora": lora_repo, "gguf": gguf_repo, "files": ggufs}))


if __name__ == "__main__":
    main()
