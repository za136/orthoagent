# AGY Senior Engineering, Architecture & Product Feedback (+ Feature Backlog)

_Date: 2026-12-14 · Author: Antigravity (AGY) · Baseline verified: `scripts/verify.sh -q` green (242 passed, smoke OK, 10,117 LOC across `src/orthoagent/`)._

_Handoff note for the implementing agent:_ Read this alongside `docs/HANDOFF.md`, `docs/reviews/2026-12-14-direction.md` (`D-037`), and `docs/DEPLOYMENT.md` (`D-039`). Every recommendation below respects `AGENTS.md` rules (torch-free `tools/`·`agent/`·`evals/`, numbers only from deterministic tools, never-guess statuses, pre-registered acceptance `D-031`, and license boundaries `D-021`/`D-023`/`D-035`).

> **Triage (Claude, 2026-12-14, D-040).** Every code claim was checked at the cited lines.
>
> **Confirmed, fixed with tests (T-076):**
> - the `+0.5` PCA offset;
> - the MCP report tuple;
> - the memmap warning.
>
> **Confirmed, now acceptance criteria:**
> - letterbox and DICOM → T-060;
> - `UNCHECKED_INPUT` and the hardware flag → T-061;
> - normalised conformal bands → T-064;
> - downstream geometry parity → T-067.
>
> **Accepted as new tasks:** F-7 draggable receipts → T-073 (with a labelling mode for our own CC BY
> labels); the impression-attribution gate → T-074; `response_format` + one repair turn → T-075.
>
> **Corrected:**
> - F-3's Genant wedge ratio needs a **lateral** view, and AASCE is frontal only.
> - Coronal balance and apical translation need C7 and the sacrum; AASCE has T1–L5 only.
> - F-1 needs bone outlines; our axis model predicts centre lines only.
> - "±8.5°" in F-8 is illustrative, not computed.
> - The F-6 datasets are unverified.
>
> **Parked:** F-2, F-4, F-6, F-9, F-11, the full `ModuleSpec`, and the `cli.py` split.
>
> **The Lübeck email is deferred by the owner while we are in development.**

---

## TL;DR

1. **What is already world-class:** The scientific method (`D-031`, patient-grouped splits, test folds touched once), preemption-proof trainer (`test_resume_is_bit_exact`), calibrated probabilities (`T-049`), strict grounding gate (`agent/grounding.py`), and `T-026` beating Keuth et al. 2026 (`3.28°` vs `4.10°`, $p = 0.004$) under a stricter protocol.
2. **What will bite next in Phase 4 & Phase 5 (6 concrete bottlenecks):**
   - **LLM SFT churn on a decoding problem:** `T-038`'s 14/18 `"region": null` failures can be eliminated at **0 GPU cost** via `llama.cpp` `response_format` (`json_schema` → GBNF grammar) + a bounded 1-turn gate-violation repair in `run_agent`.
   - **Pre-cached square image coupling:** `Case` + `predictors._check_size` assume pre-letterboxed `N×N` square arrays, while `ModelKLGrader` expects `uint8` and does an aspect-distorting resize. This will collide on `T-060` (`analyze <file>`), `T-061` (Input Guard), and `T-052` (`1024×512` tall spine X-rays).
   - **Duplicate PCA math with a `0.5 px` offset:** `tools/geometry.py::fit_axis` uses `(xs + 0.5, ys + 0.5)` while `data/fracture_axes.py::mask_axis` uses `(xs, ys)` (even though `line_masks` draws at `+ 0.5`). Unify before `T-062` (overlays) and `T-068` (TS golden fixtures).
   - **8-file switchboard sprawl:** Adding a bone touches `cli.py` (1,313 LOC), `core/config.py` (`_HASH_IF_SET`), `agent/loop.py`, `agent/backends.py`, `agent/grounding.py`, and `agent/mcp_server.py` (which hardcodes `(FractureReport, KneeReport)` at L65 and **will reject `SpineReport`** unless refactored).
   - **The Public Website Licensing Paradox:** `D-037` pivots to *"Measurements, not detection"*, yet **zero** current or planned angle models (`T-026` Lübeck wrist, `T-052` AASCE spine, `T-041` OAIZIB knee) have clear public-redistribution rights for in-browser ONNX weights (`DEPLOYMENT.md` §5). Without a `CC BY 4.0` angle track, `zainlabs-site` (`T-070`) launches with fracture boxes only.
   - **Hospital DICOM & Browser ONNX traps:** `MONOCHROME1` inverted intensities, lead-marker `uint16` saturation, detector-plane magnification (`ImagerPixelSpacing` ≠ true bone mm), and naive `INT8` quantization degrading 5-px segmentation lines / keypoint heatmaps.
3. **Highest-value new features to add:** Scale-free **% shaft displacement** (works even on uncalibrated X-rays), **distal radius reduction suite** (radial inclination, volar tilt, ulnar variance), **coronal balance & vertebral compression wedge ratios** (free from existing spine landmarks), **hardware/implant detection** (`A-x6` shortcut guard), **multi-view AP+Lateral study synthesis**, and **interactive "draggable receipts"** in `@orthoagent/web`.

---

## Part 1: Code, Architecture & Business-Logic Bottlenecks (With Exact Fixes)

### 1. Stop Teaching JSON Syntax via QLoRA: Add `response_format` (GBNF) + 1-Turn Gate Repair
- **Where:** `src/orthoagent/agent/backends.py` (`OpenAICompatBackend.chat`, L336–363) and `src/orthoagent/agent/loop.py` (`run_agent`, L98–114).
- **Evidence:** In `docs/experiments/T-038.md`, 14 of 18 combined-FracAtlas failures were `REPORT_UNPARSEABLE` solely because Gemma 4 E4B emitted `"region": null` instead of a string.
- **Why SFT/RFT is the wrong lever here:** `llama-server` (`llama.cpp`, already pinned at `b13056`) compiles JSON Schemas (`response_format: {"type": "json_schema", "json_schema": {"name": "report", "strict": true, "schema": ...}}`) into token-level **GBNF grammars**. Token masking makes `"region": null` **0.0% probable at sampling time** without any fine-tuning.
- **Two concrete engineering upgrades (after `oa-rft` is scored as pre-registered):**
  1. **Schema-constrained final answer (or pre-routed single-module schema):** Once `check_input` (`T-061`) routes the image to a module, pass only that module's 2–3 tools, single-module prompt, and flat Pydantic report JSON Schema. That also eliminates cross-module schema leakage (`KneeReport` nulls leaking into `FractureReport`).
  2. **Bounded 1-turn deterministic gate repair (`IDEAS G-1`, `max_repairs: int = 1` in `run_agent`):** When `turn.tool_calls` is empty and `parse_report` / `check_report` returns violations, append one feedback message listing the exact deterministic `Violation` codes/details (e.g., `FAILED_EVIDENCE`, `UNGROUNDED_FIELD`) and give the LLM **one** repair generation, re-checked by the exact same strict gate. Measure `grounded_rate` before and after repair separately so raw student quality stays transparent.

### 2. Decouple `Case` from Pre-Letterboxed Square Caches Before Building `T-060` & `T-052`
- **Where:**
  - `src/orthoagent/tools/xray_tools.py` (`Case`, L54–67)
  - `src/orthoagent/tools/predictors.py` (`_check_size` L42–46; `ModelKLGrader._logits` L305–313)
- **What breaks soon:**
  1. `Case.image` currently holds a pre-letterboxed `448×448` cache array (`float32 [0, 1]`), and `_check_size(case, want)` throws `ValueError` unless `(h, w) == (want, want)` (square only).
  2. `ModelKLGrader._logits` assumes `case.image` is `uint8 [0..255]` (`np.asarray(case.image, np.float32) / 255.0`) and runs `F.interpolate(..., size=(224, 224))` **without letterboxing** (aspect distortion).
  3. On `orthoagent analyze <file>` (`T-060`), one raw radiograph (e.g., `2500×2048` wrist or `2800×1100` full spine) must pass through `check_input` (`T-061`, e.g. `224×224`) and then through wrist (`448×448`), KL (`224×224`), or tall spine (`1024×512`, `T-052`). No single pre-letterboxed `Case.image` shape satisfies all predictors.
- **Clean fix:**
  - Define a pure, torch-free `LetterboxTransform(orig_hw, target_hw)` in `tools/geometry.py` (supporting rectangular `(target_h, target_w)` for Spine `1024×512` as well as square `(448, 448)`), with `.apply(image) -> np.ndarray` and `.to_original_points(pts)` / `.to_original_box(box)` (plus unit tests proving exact round-trip inversion).
  - Have `FileCaseStore` (`T-060`) store the **raw normalized original image** `float32 [0, 1]` at `(H_orig, W_orig)`. Cached dataset stores (`FracAtlasCaseStore`, `GrazCaseStore`) can still fast-path when `case.is_letterboxed_to == model_target_hw`, while `Predictor` owns letterboxing whenever given an un-letterboxed original `Case`.

### 3. Consolidate Duplicate Geometry & Fix the `0.5 px` PCA Endpoint Drift
- **Where:**
  - `src/orthoagent/tools/geometry.py::fit_axis` (L39–50) & `line_angle_deg` (L28–36)
  - `src/orthoagent/data/fracture_axes.py::principal_direction` / `mask_axis` (L204–226) & `angle_between_deg` (L151–155)
- **The bug:** `geometry.fit_axis` computes PCA on pixel centers `(xs + 0.5, ys + 0.5)`. `fracture_axes.mask_axis` omits `+ 0.5` (`(xs, ys)`), even though `fracture_axes.line_masks` (L173) rasterizes targets on pixel centers (`np.mgrid[...] + 0.5`).
- **Why fix now:** Angles are translation-invariant, so `T-026` angle metrics were unaffected—**but** `T-062` (visual receipt overlays) and `T-068` (golden fixtures for TypeScript `@orthoagent/web`) compare `(p0, p1)` segment coordinates directly. Put one canonical torch-free geometry implementation in `core/geometry.py` (or `tools/geometry.py` if `data/` doesn't need to import `tools/`—putting pure math in `core/geometry.py` lets both `data/` and `tools/` import it legally under `tests/test_architecture.py`!).

### 4. Replace the 8-File Module Switchboard with `ModuleSpec` & Split `cli.py`
- **Where:** `cli.py` (1,313 LOC), `agent/mcp_server.py` (L65), `agent/loop.py` (L50–65), `agent/backends.py` (L55–60, L290–303), `core/config.py` (L27–46, L117–128).
- **Concrete latent bug:** `agent/mcp_server.py:65` hardcodes `parse_report(text, (FractureReport, KneeReport))`. As soon as `SpineReport` (`T-055`) is added, MCP `check_report` will reject every valid spine report as `REPORT_UNPARSEABLE`.
- **Clean fix:**
  1. Add `src/orthoagent/agent/modules.py` defining a declarative `ModuleSpec` (`name`, `modalities`, `regions`, `report_model`, `system_prompt`, `rule_backend`, `build_registry`). Register Module A, Module B, and Module S in one `MODULES` tuple.
  2. Derive `ALL_REPORT_MODELS = tuple(m.report_model for m in MODULES)` automatically for `mcp_server.py` and combined `parse_report`.
  3. Split `src/orthoagent/cli.py` into `src/orthoagent/cli/{__init__,train,agent,eval,prep,calibrate,runtime}.py` while keeping `orthoagent = "orthoagent.cli:main"` in `pyproject.toml`.
  4. Fix the PyTorch read-only memmap warning surfaced during `pytest` at `src/orthoagent/data/datasets.py:386` (`np.asarray(self.cache.label(n)).copy()`).

### 5. Close Grounding Gate Loopholes Before Multi-Curve Spine & Public Input Land
- **Where:** `src/orthoagent/agent/grounding.py`.
- **Three high-value hardening rules:**
  1. **`UNCHECKED_INPUT` (`T-061` integration):** On raw-file sessions (`analyze` / `mcp` with `open_image`), if any finding cites a measurement tool without a preceding `check_input` call returning `status == "OK"` for that `case_id`, fail the gate.
  2. **`PROSE_ATTRIBUTION_MISMATCH` (`impression` entity-number swap):** Today `REGION_MISMATCH` checks `Finding` dicts, not `impression` sentences (`D-028` "Not covered"). In Spine (`main_deg`, `proximal_deg`, `distal_deg`) or Wrist (`radius`, `ulna`), a sentence in `impression` saying *"Ulna angulation is 14.2°"* when `radius=14.2°, ulna=3.1°` currently passes! Check single-entity clauses in `impression` against that entity's numbers.
  3. **Probability Percentage Rule (`IDEAS P-11`):** Permit `round(val * 100, d)` when immediately followed by `%` *only* if `val` came from a `probability` / `*_probability` key.

### 6. Real-World DICOM Guardrails (`T-060` & `T-069`) and Browser ONNX Quantization (`T-067`)
- **DICOM reader (`pydicom` locally + browser parser in `@orthoagent/web`) MUST enforce 4 checks:**
  1. **`PhotometricInterpretation`:** Invert pixels when `MONOCHROME1` (`max_val - px`) so bone is always bright (`MONOCHROME2`), matching PNG training caches.
  2. **Windowing / Bit-depth (`12-bit` / `16-bit`):** Apply DICOM VOI LUT (`WindowCenter`/`WindowWidth`) or `RescaleSlope`/`RescaleIntercept` when present; otherwise use robust `[p1, p99]` percentile stretch rather than `min/max` (a single `65535` lead `"L"`/`"R"` marker or cortical screw crushes bone contrast under `min/max`).
  3. **Radiographic Magnification Honesty (`AGENTS.md` Rule 5):** Distinguish `PixelSpacing` calibrated against an in-plane fiducial from `ImagerPixelSpacing` `(0018,1164)` (detector-plane spacing, which has 5–15% projection magnification error on `DX`/`CR`). Emit `spacing_status: "APPROX_DETECTOR_MM"` vs `"CALIBRATED_MM"` vs `"UNCALIBRATED"`.
  4. **Transfer Syntax Guard:** Explicitly return `UNSUPPORTED_DICOM_COMPRESSION` on JPEG-Lossless / JPEG-2000 syntax when optional pixel decoders aren't installed, rather than crashing.
- **Browser ONNX (`T-067` / `T-069`):**
  - Do **not** blindly apply full `INT8` PTQ to thin-structure U-Nets (`ModelAxisSegmenter` 5-px lines or `T-052` corner heatmaps): quantization noise shifts peak argmax/PCA axes. Use **FP16 weights with WebGPU EP (falling back to WASM)** or **selective quantization** (INT8 encoder + FP16/FP32 decoder/head), and gate `T-067` on **downstream geometry parity** (`max |Δangle_deg| < 0.25°` across the validation fold, zero status flips).
- **Solve the Public Weight Licensing Blocker (`DEPLOYMENT.md` §5 / `T-072`):**
  - Do not rely solely on waiting for email permission on Lübeck (`D-023`) or uncertain AASCE mirror terms (`D-035`).
  - **Fastest path to 100% public, redistributable browser angle models:**
    1. Check **Mendeley `4kby36n3ng` ("Vertebrae for Scoliosis", `CC BY 4.0`)** in `T-051`—if corner landmarks exist (or can be derived from vertebra masks/boxes), train a public `CC BY 4.0` Cobb model.
    2. Annotate **150 `GRAZPEDWRI-DX` (`CC BY 4.0`) wrist radiographs** with 2–4 oriented fragment boxes using a tiny 200-line canvas mode in `web/` (`P-6`). In one afternoon you permanently own `CC BY 4.0` wrist-angulation labels and public ONNX weights.

---

## Part 2: High-Leverage New Features & Engineering Roadmap

All features below follow the core architecture: **perception model / image transform → pure deterministic tool → typed report field + visual receipt → grounding gate rule + unit tests**.

### A. New Clinical Geometry & Measurement Features ("Measurements with Receipts")

#### F-1. Scale-Free Fracture Translation / Displacement (`% of Shaft Width`)
- **Problem it solves:** `docs/modules/A_fracture_xray.md` (`A-3`) notes that `measure_displacement` cannot report `mm` without a calibration ball (`UNCALIBRATED`). Clinicians actually grade shaft displacement in **percentage of cortical bone width** (e.g., *"35% translation"*, *"bayonet apposition > 100%"*) because it is magnification-invariant!
- **How to build it:** From the proximal and distal fragment masks/boxes at the fracture gap, measure perpendicular offset between the two fragment axes at the fracture midpoint divided by mean fragment width in pixels → `displacement_pct_shaft` + `displacement_px` (+ `displacement_mm` only when calibrated). Works on **every** X-ray immediately without calibration markers.

#### F-2. Distal Radius Reduction Suite (`tools/wrist.py` on `GRAZPEDWRI-DX`)
- **Clinical value:** In emergency & orthopedic practice, casting vs surgery on a wrist fracture depends on four numbers:
  1. **Radial Inclination (°)** on AP view (normal ~22–23°; < 15° indicates loss of reduction).
  2. **Volar / Dorsal Tilt (°)** on Lateral view (normal ~11° volar; > 10° dorsal tilt often indicates surgery).
  3. **Ulnar Variance (mm)** on AP view (distal radial articular surface vs ulnar dome, using `GRAZPEDWRI-DX` `pixel_spacing`).
  4. **Fragment Diaphyseal Angulation (°)** (already built in `T-026`!).
- **How to build it:** Small keypoint head (styloid tip, ulnar corner of lunate fossa, distal ulna articular dome, shaft axis) on the same `ResNet18-UNet` backbone.

#### F-3. Zero-Extra-Model Spine Measurements (`Coronal Balance`, `Apical Translation`, `Vertebral Wedge Ratio`)
- **Clinical value:** Once `T-052` detects 4 corners × $N$ vertebrae, three additional clinical numbers require **zero new neural networks**—pure `tools/spine.py` NumPy math:
  1. **Apical Vertebra Identification & Apical Vertebral Translation (AVT):** Identifies the most horizontally deviated vertebra of the main curve (crucial for Lenke surgical planning).
  2. **Coronal Trunk Shift / Plumb Offset (px / % vertebral width / mm):** Horizontal offset between T1 centroid and L5/S1 centroid.
  3. **Vertebral Compression Wedge Ratio (`anterior_height / posterior_height`):** Flags osteoporotic or traumatic wedge fractures using deterministic **Genant semi-quantitative cut-offs** (Grade 1 mild: 20–25% height loss; Grade 2 moderate: 25–40%; Grade 3 severe: > 40%).

#### F-4. Calibration Ball / Fiducial Auto-Detector (`detect_calibration_marker`)
- **Clinical value:** Pre-operative orthopedic templating X-rays include a standard `25.0 mm` or `25.4 mm` steel sphere.
- **How to build it:** Pure computer-vision tool (circular Hough / high-intensity high-circularity contour check with eccentricity guard against screw heads) that returns `{status: "MARKER_FOUND" | "NO_MARKER", diameter_px, mm_per_px}` for a user-confirmed marker diameter (default `25.0 mm`), upgrading `APPROX_DETECTOR_MM` / `UNCALIBRATED` to `CALIBRATED_MARKER_MM` with a drawn circle receipt on the overlay!

#### F-5. Hardware & Post-Operative Implant Guard (`detect_hardware`, fixes `IDEAS A-x6`)
- **Problem it solves:** `97/99` FracAtlas images containing plates, screws, or K-wires are labeled fractured (`A-x6`), creating a spurious shortcut and causing false "acute fracture" calls on healed post-op follow-up films.
- **How to build it:** Either a lightweight metal-density segmentation/classification head (FracAtlas already has `hardware` metadata tags, see `cli.py:1059`) or high-attenuation morphology detector. Emits `hardware_present: bool` so the report explicitly distinguishes `"Post-operative fixation hardware present"` and warns when angulation/detection runs over metal artifacts.

#### F-6. Next High-Value Orthopedic Measurement Modules (After Spine)
1. **Lower-Limb Alignment (`tools/alignment.py`):** Hip-Knee-Ankle angle (`HKA`), Mechanical Axis Deviation (`MAD` as % of tibial plateau width + mm), `mLDFA` (normal ~87°), `mMPTA` (normal ~87°), and Joint Line Convergence Angle (`JLCA`). This is the #1 commercial orthopedic AI measurement workflow (e.g., *IB Lab LAMA*, *PeekMed*). Open benchmark starting point: `imedslab/mrkr-knee-alignment` (Hugging Face).
2. **Hip Dysplasia & Morphology (`tools/hip.py`):** Lateral Center-Edge Angle of Wiberg (`LCEA`: < 20° dysplasia, 20–25° borderline, > 25° normal), Acetabular Index / Tönnis Angle, and Femoral Neck-Shaft Angle on AP pelvis X-rays. Open dataset candidate: `AV-DDH` (Mendeley Data, CC license).

---

### B. Product, UX & Multi-Step Agent Features

#### F-7. Interactive "Draggable Receipts" in `@orthoagent/web` (`T-069` Upgrade)
- **Why this is a killer feature:** Clinical usability studies consistently show clinicians trust automated radiographic angles when they can **inspect and nudge** an imperfect landmark in 2 seconds rather than rejecting the whole report.
- **How to build it:** Render each predicted endplate corner or fragment axis endpoint as an optional draggable SVG/Canvas handle in `@orthoagent/web`. Because TS `cobb_angles()` and `line_angle_deg()` execute in `< 1 ms`, dragging a corner updates the angle live at 60 FPS! Exported JSON / MedOS `bone_measurement` records both `ai_value` and `reviewed_value` (`human_adjusted: true`) for full auditability.

#### F-8. Quality-Conditioned Conformal `±` Error Bands (`T-064` Upgrade)
- **Why:** A single flat split-conformal 90% quantile on `T-026` gets dominated by rare noisy outliers (making a `2.2°` median-error model print `± 8.5°` on crystal-clear shafts).
- **How to build it:** Use **Normalized Split-Conformal Prediction** where the nonconformity score is $s_i = |y_i - \hat{y}_i| / \hat{\sigma}(x_i)$, with heuristic difficulty $\hat{\sigma}(x)$ derived deterministically from **fragment mask length (px) and mean probability peak** (or landmark heatmap sharpness for Cobb). Long, crisp masks receive tight, honest `± 2.5–3.5°` intervals; short/ambiguous masks receive wide intervals or trigger `LOW_CONFIDENCE` refusal.

#### F-9. Multi-View Study Synthesis (`orthoagent analyze-study <ap.dcm> <lat.dcm>`, `A-2`)
- **Why:** No real fracture study is a single image—a non-displaced fracture occult on AP is often obvious on Lateral, and 2D angulation is a projection (`θ_true ≈ arctan(sqrt(tan²(θ_ap) + tan²(θ_lat)))` for orthogonal views!).
- **How to build it:** Group 2+ images under one `study_id`. `check_input` tags view (`AP` vs `Lateral`), deterministic `combine_orthogonal_angulation(ap_deg, lat_deg)` computes true 3D magnitude + direction (e.g., *"18° dorsal, 6° radial apex"*), and the LLM synthesizes a study-level `StudyReport` citing per-view `call_id`s.

#### F-10. Longitudinal Progression & Delta Engine (`orthoagent compare <t0> <t1>`, `T-066`)
- **Why:** This is where the local LLM earns its keep over `RuleBackend` (`D-037` Insight 5).
- **How to build it:**
  1. Deterministic tool `compare_measurements(study_a, study_b)` computes exact signed deltas (`delta_deg`, `abs_delta_deg`), checks literature Minimal Clinically Important Difference / progression thresholds (e.g., `≥ 5.0°` for scoliosis Cobb progression; `≥ 5.0°` loss of wrist reduction; `> 0.15 mm` calibrated knee cartilage loss), and refuses comparison if modalities/regions/views mismatch (`INCOMPATIBLE_STUDIES`).
  2. Grounding gate verifies every stated delta in the LLM's longitudinal impression comes from `compare_measurements`—never mental subtraction by the LLM!

---

### C. Engineering Consolidation & MLOps Upgrades

#### F-11. Multi-Head Shared 2D Perception Trunk (Browser Speed & Size x2.5)
- **Bottleneck today:** Running classifier (`ResNet18`) + detector (`CenterNet ResNet18`) + axis/landmark U-Net (`SegNet ResNet18`) executes **three separate encoders** (~45 MB each in FP32).
- **Upgrade:** One shared `ResNet18-UNet` backbone (`models/dense.py`) with lightweight task heads:
  - Global pooled `cls_head` (fracture + hardware + view/region)
  - Stride-4 `centernet_head` (`hm`, `wh`, `off`)
  - Full-res `axis_or_keypoint_head`
  Distill or co-train once; `@orthoagent/web` downloads **one ~12–22 MB FP16 ONNX model** and runs inference in `< 400 ms` on WebGPU / `< 2 s` on WASM CPU.

#### F-12. Untethered Cloud Ops (`orthoagent status` + On-VM Watchdog + Hub Run Lease)
1. **`orthoagent status` (`IDEAS P-13`):** CLI command that queries `Zainul123/orthoagent-runs` on HF Hub, compares completed runs and `llm_eval/` folders against `docs/experiments/*.md`, and prints `"LANDED & UNSCORED"` runs in 2 seconds at the start of every session.
2. **On-VM Self-Stop (`scripts/colab/remote.py`):** Instead of requiring the laptop never to sleep (`ctl.sh autostop`), let the detached bash wrapper in `remote.py` push a small `status.json` on `OA_EXIT` and invoke `google.colab.runtime.unassign()` (or kernel shutdown) from inside the Colab VM itself.
3. **Hub Run Lease (`IDEAS P-7`):** Write `lease.json` (`host`, `pid`, `heartbeat_utc`) on Hub push; refuse to start a duplicate worker on the same `run_id` unless `--force-lease` or heartbeat age > 30 min.

---

## Suggested Execution Order for the Next Agent

1. **Close `T-039` (`oa-rft`)** per `HANDOFF.md` step 1 and apply the `D-037` stop rule.
2. **Architecture clean-up PR (before `T-060` grows):**
   - Unify pixel-center PCA geometry (`+0.5`) in one place + add rectangular `LetterboxTransform`.
   - Fix `datasets.py:386` read-only memmap copy warning.
   - Add `ModuleSpec` registry so `mcp_server.py` and `parse_report` auto-register `SpineReport`, and split `cli.py`.
   - Add `response_format` JSON Schema option to `OpenAICompatBackend` + optional `max_repairs=1` in `run_agent`.
3. **Track 1 (`T-060` → `T-062` → `T-061`):** Build `orthoagent analyze <file>` with the 4-check DICOM reader (`MONOCHROME1`, VOI LUT/percentile, `APPROX_DETECTOR_MM`, compression guard), visual overlay receipts, `UNCHECKED_INPUT` gate rule, and `F-1` `% shaft displacement`.
4. **Track 2 (`T-051`..`T-055`) + License Unblock (`T-072`):** Audit AASCE + `CC BY 4.0` Mendeley `4kby36n3ng` together so at least one angle model (Spine Cobb or 150 own-labeled `GRAZPEDWRI-DX` wrists) can legally ship as public ONNX weights in `@orthoagent/web` (`T-067`..`T-070`), complete with **normalized conformal `±` bands (`F-8`)** and **draggable canvas receipts (`F-7`)**.
