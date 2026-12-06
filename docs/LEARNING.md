# Learning map: what each part of the repo teaches

Read the file, run the command, then try the "experiment" to make the concept stick. Concepts
are ordered roughly by when you need them.

## Training fundamentals

| Concept | Where | Try this |
|---|---|---|
| Training loop: forward → loss → backward → optimizer step | `train/trainer.py` (the `for batch in loader` block) | Set `lr: 0.3` in a copy of `cls_smoke.yaml` and watch the loss diverge |
| Loss for classification (cross-entropy) | `train/tasks.py::ClassificationTask.loss` | Print `logits.softmax(-1)` for one batch before and after training |
| Evaluation: accuracy vs AUROC | `train/tasks.py::evaluate`, `binary_auroc` | Train with `fracture_rate: 0.1`: accuracy looks good while AUROC tells the truth |
| LR schedule: warmup + cosine | `trainer.py::lr_factor` | Plot `lr` from `metrics.jsonl` (pandas) |
| Gradient clipping | `clip_grad_norm_` in trainer | Log `grad_norm` and watch it spike when lr is too high |
| Batch norm, dropout, train vs eval mode | `models/classifier.py::TinyCNN` | Forget `model.eval()` in evaluate and see val metrics wobble |
| Transfer learning (ImageNet weights) | `GrayToImageNet`, `pretrained: true` | T-021: pretrained vs scratch on FracAtlas |

## GPU and scale

| Concept | Where | Try this |
|---|---|---|
| Mixed precision fp16 + GradScaler | `trainer.py::_autocast`, `GradScaler` | T-013: images/s fp32 vs fp16 on T4 |
| bf16 (L4/A100) and why it needs no scaler | `_resolve_precision` | Same run on Colab L4 with bf16 |
| Gradient accumulation (big effective batch on small VRAM) | `grad_accum_steps`, `boundary` logic | batch 64×1 vs 16×4: compare curves |
| Avoiding GPU syncs (`.item()` per step) | `run_loss += loss.detach()` | Put `.item()` back in the loop and measure the slowdown on GPU |
| Data loading bottlenecks | `num_workers`, `pin_memory` | T-013: GPU utilisation with 0 vs 4 workers |
| Multi-GPU DDP: ranks, all-reduce, `no_sync`, DistributedSampler | `_init_distributed`, `ResumableSampler(rank, world_size)` | `test_ddp_two_processes_on_cpu`, then T4x2 on Kaggle |
| Determinism vs speed (`cudnn.benchmark`) | `core/rng.py::seed_everything` | Same config with `deterministic: true/false` on GPU |
| Memory for 3D: patches, gradient checkpointing | Module B (T-041/T-042) | Peak memory vs patch size table |

## Reliability engineering for ML

| Concept | Where | Try this |
|---|---|---|
| Atomic writes (temp file + fsync + rename) | `core/fsutil.py` | Kill a run with `kill -9` during a save; the latest checkpoint still loads |
| Complete training state (what must go in a checkpoint) | `trainer.py::_save` | Remove `"rng"` from the checkpoint → `test_resume_is_bit_exact` fails. Explain why |
| Resumable data order | `train/sampler.py` | Read why the DataLoader gets a private generator |
| Reproducible run identity | `core/config.py::run_id`, `meta.json` | Change one hyperparameter: new run id |
| Preemption (SIGTERM) handling | `Trainer._on_sigterm` | `kill -TERM <pid>` during `orthoagent train` |

## Agents

| Concept | Where | Try this |
|---|---|---|
| Tool calling: JSON schema → model → tool call → result message | `tools/registry.py`, `agent/loop.py` | `orthoagent tools`, then read the messages of one run |
| Structured outputs + parsing | `agent/report.py` | Make `ScriptedBackend` return prose and see `REPORT_UNPARSEABLE` |
| Hallucination control by construction | `agent/grounding.py` | Write a report with an invented angle: which violation fires? |
| Baselines before LLMs | `RuleBackend` | Beat its numbers with an LLM on the T-032 harder set |
| Evals as the steering wheel | `evals/agent_eval.py` | Add a metric (e.g. turns over budget) |
| Local LLM serving (OpenAI-compatible) | `OpenAICompatBackend` | T-030 with Ollama + a 4-bit GGUF |
| Fine-tuning (SFT, LoRA/QLoRA), chat templates with tools | T-033/T-034 | Train on trajectories, compare on the eval grid |
| Quantization (4-bit GGUF) and its accuracy cost | T-035 | Same eval before/after quantizing |

## Domain (bones)

| Concept | Where |
|---|---|
| Fracture, angulation, displacement, fragments | `GLOSSARY.md`, `tools/geometry.py`, module A doc |
| Why pixels ≠ millimetres on X-ray | `geometry.displacement` docstring |
| Knee anatomy: femur, tibia, cartilage, OA grades | module B doc, `GLOSSARY.md` |
