# Prior art: what exists, what we reuse, what we still build

_Audit of 2026-12-10 (session 8): GitHub, Hugging Face, Kaggle and arXiv, checked against every
open task in SPEC.md. Re-run this audit before starting a new module: the field moves monthly._

Rule (D-008, D-024): build it ourselves when building it IS the lesson, and keep an off-the-shelf
version next to it as a baseline. Reuse outright when the thing is data, labels or a protocol:
nobody learns from re-labelling what others already labelled.

## Verdicts

| Our part | What exists | Verdict |
|---|---|---|
| Real-image angulation labels (A-1, T-026) | **Keuth et al. 2026**, "A New Angle on Bones" ([arXiv 2606.04700](https://arxiv.org/abs/2606.04700), [code + annotations](https://github.com/multimodallearning/RobustBonePoseEstimation)): oriented boxes for the proximal/distal fragments of the radius and ulna on **231 GRAZPEDWRI-DX radiographs**, labelled by 1 radiologist + 3 paediatric surgeons. Patient-grouped 5-fold CV. Best result 4.10° ± 3.94 (median 3.05) mean angle error, using line segmentation → morphological cleaning → PCA; landmark baseline 10.02° | **Adopt the labels** (D-023). This replaces hand-labelling ~200 FracAtlas long bones (A-1 option b) and the labelling tool (P-6). Their method is the one our `measure_angulation` already uses (masks → PCA axes), so we build it in our stack and compare. |
| MSK pretraining (T-022) | **SKELEX**: MAE ViT-L (0.3B) trained on >1.2M musculoskeletal radiographs ([npj Digit Med 2026](https://www.nature.com/articles/s41746-026-02826-9), [GitHub](https://github.com/skhoha/SKELEX), HF `skhoha/SKELEX`). Benchmarks include FracAtlas, MURA, knee OA and paediatric fractures. **CC BY-NC-ND 4.0** | **Research-only baseline row** in T-022. Never shipped, and no fine-tuned weights are redistributed (ND). Our GRAZPEDWRI pretrain stays (CC BY, and it is the lesson). |
| Paediatric wrist detector | YOLOv8/v9/v10 papers on GRAZPEDWRI-DX ([v9](https://arxiv.org/abs/2403.11249), [v10](https://arxiv.org/abs/2407.15689)). Splits and metrics differ between papers; public weights not verified | Our CenterNet + the YOLO11s baseline we already run (T-023) cover this. |
| Cartilage thickness (T-043) | CartiMorph / CartiMorph Toolbox ([GitHub](https://github.com/YongchengYAO/CartiMorph)): surface-normal thickness, FCL, 20-ROI atlas. MATLAB + Python, CC BY-NC | Keep ours (pure Python, tested, already a tool). CartiMorph is a cross-check if B-x3 needs one. |
| 3D segmentation (T-041) | nnU-Net, MONAI | Keep ours (the lesson). nnU-Net stays the baseline (B-x4). |
| Knee MRI **findings** | **RSNA 2026 Knee Abnormality Detection** (Kaggle, closed 2026-10-22, 6,299 teams): 12 findings per study (ACL/MCL tear, medial/lateral meniscal tear, OA in 3 compartments, effusion, synovitis, Baker's cyst, bone contusion, fracture). Metric = mean AUROC; top public LB 0.960. Training: 4,407 studies, each with its radiology report (9 languages); expert labels on a subset only. Public solutions: 2.5D slice windows + MIL attention pooling; a CC0 CoAtNet checkpoint (`dreaddevelopment/raptor-knee-widedense`, LB 0.924) | **New task T-047.** Blocked on the account owner accepting the competition rules. Data use is under the Kaggle rules (no redistribution; non-commercial per community write-ups; read the rules page when accepting). Our 2.5D MIL model is the lesson; the CC0 checkpoint is the baseline. |
| Agent framework | MedRAX / MedRAX-2 ([GitHub](https://github.com/bowang-lab/MedRAX), chest X-ray, LangChain/LangGraph), MMedAgent | Keep ours: small, typed, offline, and the grounding gate is the point. A LangChain layer adds nothing for a local 4B model. |
| "Numbers only from tools" | 2026 imaging agents built the same way: VoxelSage, LesionAgent, EchoMERIT (deterministic harness checks units/formulas) (listed in [awesome-medical-imaging-agents](https://github.com/Nanboy-Ronan/awesome-medical-imaging-agents)) | Confirms D-003. Nothing to adopt. |
| Tool protocol | **MCP** has become the standard way to hand imaging tools to any agent: nnInteractive Agent (DKFZ), MedMCP, CT-Flow | **Adopt** (T-037): serve our registry and the gate over MCP. Our own loop stays for evals and SFT data. |
| Small-LLM tool training | The 2026 recipe is SFT on tool trajectories, then RL with tool/verifier rewards (X-Ragent, CineMR, IBISAgent, EchoMERIT: 56.6% → 70.3% with verification-guided training) | Same direction (D-025): SFT v3 → verifier-filtered rejection sampling → GRPO with the gate as reward. GRPO is parked because Gemma 4 multi-turn tool rollouts are still broken in TRL/Unsloth ([TRL #7503](https://github.com/huggingface/trl/issues/7503), [TRL #8521](https://github.com/huggingface/trl/pull/8521)). |
| Medical base LLM | MedGemma 2 (2026-12-03): Gemma 4 based, E4B and 26B, native tool calling. MedAgentBench 53.3% (E4B) vs Gemma 4 E4B 48.7% (Google's own numbers) | Already our reference (D-015/D-019). Its safetensors are gated (HAI-DEF): a click by the account owner. |
| Spine X-ray, Cobb angle (S-1, Phase 4; **audit 2026-12-14**) | **AASCE 2019**: 609 frontal X-rays, 68 corner landmarks + PT/MT/TL Cobb angles; official site refused automated access, SpineWeb host reported down; Kaggle mirror `wahyurahmaniar/aasce-miccai-2019-x-ray-dataset` holds the 481 training images + landmarks + angles, licence "unknown"; a TFDS maintainer cites PDDL 1.0 (secondary). **Vertebrae for Scoliosis** (Mendeley 4kby36n3ng, CC BY 4.0, PA radiographs; annotation type to check). **BUU-LSPINE** (lumbar AP+LA, corner points, request form + data-use terms). **Spinal-AI2024** (CurvNet; 20k *synthetic* images from a generator trained on private data; no dataset licence). Code: CurvNet (Apache-2.0, no weights), SpineTK (no licence, no weights). Spine MRI/CT: RSNA 2024 lumbar, 2022 cervical (Kaggle) | **Adopt AASCE labels once the owner confirms the licence** (D-035): the 4-corner layout fits our landmark → geometry stack. Our Cobb geometry and landmark model are the lesson (T-050..T-055). Spinal-AI2024 not used (synthetic, unlicensed). Mendeley CC BY set = external test candidate; BUU-LSPINE = later lumbar tool. |

## Smaller notes
- GRAZPEDWRI-DX's `dataset.csv` has `pixel_spacing` (mm/px) for every image, so wrist cases can
  report millimetres (A-3) where FracAtlas cannot. Scale it with the cache's letterbox factor.
- The RSNA knee notebooks keep reports as training-only labels (text is absent at test time):
  an LLM-reads-the-report labeller is a natural job for our local LLM (IDEAS B-x5).
- Conformal prediction for tool outputs (FRAC-MAS, arXiv 2608.28662, listed in
  awesome-medical-imaging-agents) is a principled form of A-x1: a tool returns a prediction set,
  and the agent says "uncertain" when the set has more than one label.
