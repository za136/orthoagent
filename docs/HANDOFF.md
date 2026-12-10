# HANDOFF: where we are

_Last updated: 2026-12-10 (session 8)._ Keep this short: current state, next task,
what is unverified. History goes in git and DECISIONS.md.

## State
- **`main` is current** (PRs #4 and #5 merged 2026-12-10). Session 8 works on `feat/session8-replan`.
- **Re-plan after a prior-art audit (docs/PRIOR_ART.md, D-023..D-025).** What changed:
  - T-026 (real angulation) uses the published Lübeck fragment-axis labels on 231
    GRAZPEDWRI-DX radiographs. Their best method is ours: line masks → PCA, 4.10° mean error.
    No hand-labelling, no labelling tool.
  - T-022 adds SKELEX (MSK foundation model, CC BY-NC-ND) as a research-only baseline row.
  - New T-037: MCP server for our tools + gate.
  - New T-038: SFT v3, prompt- and phrasing-diverse.
  - New T-039: rejection-sampling fine-tuning. GRPO is parked until Gemma 4 multi-turn tool
    rollouts work in TRL/Unsloth.
  - New T-047: RSNA 2026 knee MRI findings (blocked on the owner, see below).
  - New T-048: thickness bias correction.
- **Module A, real data (T-020…T-025)** done: FracAtlas cache `data/fracatlas-448` (Hub
  `Zainul123/orthoagent-data/fracatlas-448`).
  - Test AUROC: resnet18 0.889, convnext 0.899, fused classifier + detector 0.933 (D-016).
  - CenterNet AP50 0.275 vs YOLO11s 0.321.
  - Agent "rule + our models" grounded 1.0.
- **T-022 / T-026:** GRAZPEDWRI-DX images (4 zips, 16 GB, md5-checked) are downloaded on the
  laptop into `data/raw/grazpedwri/`. figshare gives ~35 MB/s here, so no Colab VM is needed.
  - The Lübeck labels are in a scratch clone of the pinned commit `30c7df2`. The adapter must
    clone that commit itself.
  - Next: a `prep-grazpedwri` cache (uint8 448 letterbox, boxes, pixel spacing, the derived
    fragment axes) → Hub, then the T-022 configs and T-026.
- **LLM (T-030…T-036).**
  - SFT v2 student (Gemma 4 E4B, D-019) is grounded 0.97 under its training prompt (combined).
  - Under the X-ray-only prompt it is no better than base (0.81 vs 0.84). On synthetic cases it
    is worse at unknown_case: 7/20 vs 20/20; it cites the failed call in a "cannot assess"
    finding.
  - Hence D-025: T-038 (SFT v3).
  - Regraded table: `uv run python scripts/analysis/llm_table.py medgemma2-e4b-q4 gemma4-e4b-base gemma4-e4b-sft`.
- **Module B (T-040…T-046)** done except the combined LLM run (in the job below).
  - Knee U-Net test cartilage Dice 0.859, thickness bias +0.1 mm (→ T-048).
  - KL test QWK 0.811.
- **GPU job:** L4 `oa-llm` runs base Gemma 4 `--stages combined` and then MedGemma 2 nothink
  `xray,knee,combined` (`scripts/colab/seq.sh`).
  - A laptop `ctl.sh autostop oa-llm` watcher releases the VM. It dies if the laptop suspends:
    then `colab sessions`, and stop or relaunch by hand.

## Unverified / known issues
- The strict gate flags an impression that quotes the user's (wrong) number to refute it. Kept
  strict on purpose (T-031).
- Kaggle T4x2 DDP is still unverified live. Data loading caps the 2-vCPU T4 (IDEAS P-10).
- Hardware shortcut: 97/99 FracAtlas images with metal are fractured (IDEAS A-x6).
- The licence of the Lübeck annotations is not stated: private research use only, never
  redistributed (D-023).

## Next task
1. T-022 cache: `prep-grazpedwri` (TDD) → build locally → push to the Hub → classifier pretrain
   config + FracAtlas fine-tune with `model.init_from`.
2. T-026: axis-label adapter (pinned clone), line-seg task, PCA axes, 5-fold protocol, GPU runs.
3. When `oa-llm` finishes: `llm_table.py` → `docs/experiments/T-031.md` (base models) and
   `T-034.md` (SFT v2 vs base, per prompt).
4. T-038 SFT v3 data (`orthoagent sft-mix` with per-trajectory prompt choice + paraphrases),
   then train on an L4 (~200 steps) and evaluate under all prompts.
5. T-037 MCP server.

## Open questions for the owner
- **T-047:** accept the rules of the Kaggle competition "RSNA Knee Abnormality Detection"
  (kaggle.com/competitions/rsna-knee-abnormality-detection/rules) with the account behind
  `~/.kaggle/access_token`. Only then can we download the data. Read the data-use clause: we
  assume non-commercial research use.
- MedGemma 2 safetensors are gated (HAI-DEF terms). If you accept them on
  huggingface.co/google/medgemma-2-E4B-it, `train_gemma4_qlora.py --model google/medgemma-2-E4B-it`
  fine-tunes MedGemma itself (D-019).
