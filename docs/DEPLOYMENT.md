# DEPLOYMENT: how people and agents use orthoagent (D-039)

_Design, 2026-12-14. The owner asked: how do we make this usable, as an MCP server that plugs
into MedOS, or on our website, where people bring an X-ray and get it detected and measured?
Read docs/reviews/2026-12-14-product-direction.md first (D-037: "measurements with receipts")._

## TL;DR
- **Inference runs on the user's own device by default.** On the website, our models run
  **in the visitor's browser** (ONNX Runtime Web). The X-ray never leaves their computer. We
  store no health data, have no server to secure, and pay no GPU bill.
- **One core, three doors.** The Python core (models + tools + gate) stays the source of
  truth, and three surfaces sit on top of it:
  1. **Website:** a page on `zainlabs-site`, with the models in the browser.
  2. **MCP for agents:** `orthoagent mcp` runs locally for Claude Desktop/Code and MedOS
     agents. It gains file input.
  3. **MedOS:** contracts-first. Our results are written as MedOS JSON contracts
     (`bone_measurement`, and a 2D `viz_bundle` for labviz).
- **No public upload endpoint.** A server that receives strangers' X-rays processes health data
  (GDPR Art. 9). Offering "get your X-ray diagnosed" to the public, even for free, makes it a
  medical device under the EU MDR. The design avoids both on purpose.
- **Not every model may go public.** The angle model learned from labels whose licence is
  unstated (D-023), so it stays local until the authors agree. The FracAtlas-trained fracture
  models (CC BY 4.0) can go public, with attribution.

## 1. The picture

```
                       orthoagent core (Python, this repo): the source of truth
         models (PyTorch) · tools/ (pure numpy, torch-free) · grounding gate · report contracts
                 │                         │                               │
     export ONNX + golden fixtures   orthoagent mcp / analyze        --format medos
                 │                         │                               │
                 ▼                         ▼                               ▼
   ┌───────────────────────────┐ ┌──────────────────────────┐ ┌──────────────────────────────┐
   │ 1. WEBSITE (zainlabs-site)│ │ 2. AGENTS (local MCP)    │ │ 3. MedOS                     │
   │ /labor/roentgen page      │ │ Claude Desktop / Code,   │ │ contracts: bone_measurement, │
   │ ONNX Runtime Web (WASM/   │ │ MedOS agents, IDEs       │ │ imaging_study (+DX/CR),      │
   │ WebGPU) + TS geometry     │ │ stdio: image path in,    │ │ viz_bundle "radiograph";     │
   │ overlay on <canvas>       │ │ tools + check_report out │ │ ledger event per analysis;   │
   │ rule report, no LLM       │ │ (analysis only, MedOS    │ │ labviz shows the overlay     │
   │ image never uploaded      │ │  D-003 allows it)        │ │                              │
   └───────────────────────────┘ └──────────────────────────┘ └──────────────────────────────┘
        public, anyone                  your machine                 lab / clinic, self-hosted
```

**Why not a server that takes uploads?**

| Option | Privacy (GDPR Art. 9) | Cost | Fits our sites | Verdict |
|---|---|---|---|---|
| **In-browser inference** | nothing leaves the device | static files on Vercel | the 3D viewer already measures files locally; "no third-party requests" | **public website** |
| Public upload API (FastAPI / HF Space) | we process strangers' health data: consent, DPIA, deletion, breach duty; HF is US-hosted | a CPU box, abuse control | against MedOS D-007 and the site's B2B medical gate | **no** |
| Local MCP / CLI | on the user's machine | none | MedOS D-003: agents get analysis tools, not device commands | **agents** |
| Self-hosted server inside a lab (MedOS service node, EU) | the lab is the controller, on its own infrastructure | their hardware | MedOS D-005/D-007 | **later, on request** |

## 2. Door 1: the website (in-browser)

**What a visitor does:**
1. Opens the page and drops in a PNG, JPG or DICOM, or picks one of the sample images
   (FracAtlas and GRAZPEDWRI-DX are both CC BY 4.0, so we can show them with attribution).
2. The **input guard** (T-061) checks the image first. A chest X-ray, a photo or an
   unsupported view gets "not supported" and nothing else.
3. The models run in a web worker. The page draws the evidence on the image: the fracture box
   and, where licensed, the fragment axes with the angle between them.
4. A short rule-based report appears, every number with its line, its ± band (T-064) and
   "research demo, not a diagnosis".
5. A download button exports the report as JSON (the same contract as the CLI).

**How it is built:**
- **Models:** exported to ONNX (T-067, D-044), parity-tested against PyTorch on real cases, and
  loaded lazily, one per tool. The fracture classifier and detector ship as their float32
  files (44.8 + 57.7 MB, cached after the first visit): their fp16-weight files flipped one
  borderline decision, and int8 weights changed answers. The ONNX Runtime WASM files are
  self-hosted, because the site allows no third-party requests.
- **Geometry: a TypeScript port of `tools/` plus golden fixtures (T-068).**
  - Python stays the truth. It writes fixture files (input mask or landmarks → expected
    output), and the TS tests must match them. Any drift fails a test.
  - The alternative was running our Python in the browser (Pyodide). That reuses the code
    exactly, but costs a download of ~30 MB (numpy + scipy) before the first result. The
    functions are small (threshold, open/close, largest component, PCA, Cobb), so a port plus
    fixtures is the better trade.
- **No LLM on the page (v1).** For one image, the rule report is complete and grounded by
  construction (D-037 insight 5). An LLM explanation through the site's assistant would send
  the measurements to an API. That can be an opt-in later, never a default.
- **DICOM:** parsed in the browser. Only the pixels and the pixel spacing are kept, and the
  header (names, IDs) is dropped before anything else runs.
- **Where the code lives:** a small package `web/` in this repo (`@orthoagent/web`: worker,
  geometry, overlay, report), tested with Vitest. `zainlabs-site` imports it for one page
  (T-070), so the site's rules (approved dependencies, guard, e2e) apply there.

## 3. Door 2: MCP for agents (local)
`orthoagent mcp` exists (T-037): every tool plus `check_report`, over stdio. Two gaps:
- **Inputs are dataset case ids.** T-060 adds an image-file case store. The MCP server gets
  `open_image(path)`, which returns a `case_id` for the session, and the tools stay unchanged.
- **Packaging.** It should run with one line in a client's config:
  `uvx --from orthoagent orthoagent mcp`. That needs a PyPI release (or `git+https`) and
  weights pulled from the Hub on first use, only the ones the release register allows (§5).

Remote MCP over HTTP (like the site's `/api/mcp`) is **not** offered for image analysis: an
image sent there is an upload (§1). The site's MCP may list orthoagent as a project, nothing
more.

## 4. Door 3: MedOS (contracts-first)
MedOS rules: contracts are JSON Schema, there is a hash-chained ledger, agents never actuate,
and labviz is a local viewer. orthoagent plugs in as an **analysis provider**:
1. **`imaging_study`:** add the X-ray modalities `DX`/`CR` (today `CT`/`MR`). That is a MedOS
   change with its own D-entry.
2. **New `bone_measurement` contract:**

   | Field | What it holds |
   |---|---|
   | study ref | the imaging study it belongs to |
   | tool | the tool's name and version |
   | model | the model's id and version, plus the weights' sha256 |
   | value | the value with its unit (integer millidegrees / µm, MedOS units) |
   | status | the never-guess status |
   | evidence | the geometry, in image pixel coordinates |
   | gate | the gate verdict |

3. **`viz_bundle` scene `radiograph`:** the image (by sha256) plus 2D overlay primitives
   (lines, boxes, points). labviz draws it, like the `workcell` and `intervention` scenes.
4. **`orthoagent analyze <file> --format medos`** writes the study, the measurements and the
   bundle. MedOS's orchestrator ledgers them, and MedOS agents call orthoagent through MCP (door 2).
5. Later, knee MRI fits MedOS Scale 2 directly: our 3D segmentations become `anatomy_model`
   meshes in LPS mm.

## 5. What may be published (model release register, T-072)

| Model | Trained on | Licence of the training data | Public weights (browser, PyPI)? |
|---|---|---|---|
| Fracture classifier (T-021), detector (T-023), segmenter (T-024) | FracAtlas | CC BY 4.0 | **yes, with attribution** |
| Fragment-axis U-Net (T-026) | GRAZPEDWRI-DX images (CC BY 4.0) + Lübeck axis labels | **not stated (D-023)** | **no, until the authors agree.** Ask Keuth et al. (draft in T-072) |
| Knee 3D U-Net, KL grader | OAI-ZIB / OAI-derived | check each one before release | not needed for v1 (3D MRI is not a browser task) |
| Spine landmark model | AASCE (D-038) | research use | decided at T-053 |
| SKELEX | — | research-only weights (D-024) | never |

Until the axis model is cleared, the public page shows **fracture detection and localisation**
(the box), and the measurement part shows the Cobb angle once the spine lands, if cleared.
Angulation runs in doors 2 and 3, on the user's own machine.

## 6. Guardrails (DACH, non-commercial)
- **Intended purpose, written on the page and in the README:** a research and education
  demonstration of measurement methods. It is not for diagnosis or treatment decisions. The
  wording must not promise patients a diagnosis: under the EU MDR, software that gives
  diagnostic information about an individual is a medical device, paid or free. **Before
  marketing it to patients or clinicians, get a legal check.**
- **Audience:** professionals and learners, in line with the site's existing B2B
  lab/medical gate.
- **Privacy:** processing is local, so there is nothing to store. The Datenschutz page says so
  plainly. There is no analytics on the page and no image telemetry.
- **Attribution** of datasets and papers on the page (CC BY requires it).

## 7. Build order (SPEC Phase 5)
```
T-060 analyze <file> ─► T-062 overlays ─► T-067 ONNX + parity ─► T-068 TS geometry + fixtures ─► T-069 @orthoagent/web
      │                                                                                          │
      ├─► T-071 MCP open_image + --format medos ─► MedOS contracts (in the medos repo)          ▼
      └─► T-061 input guard (must ship before any public page) ─────────────────────► T-070 zainlabs-site page
T-072 release register + permission request (any time; blocks angulation on the public page)
```
**Public launch gate:** T-061 input guard passes its targets, T-064 ± bands, the release
register is done, the Datenschutz page is updated, and the intended-purpose text has been
reviewed by the owner.
