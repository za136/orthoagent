# Do we need to build a harness? (2026-12-23)

_Session 14. The owner asked: "suggest if we need to build harness and if there is any added
value". A harness is everything around the thing that does the work: it calls it, checks it and
decides what happens next. Every number below was measured today on stored runs and real commands._

## TL;DR
- **No new harness.** We already have three, and each one pays for itself.
- **What was missing is a second machine.** Since today GitHub runs every check on every pull
  request (T-082). Its first run found a bug that this laptop could not see.
- **Two small additions are worth it:** checks that read words, not only numbers (G-18), and one
  repair turn for the language model (T-075). A bigger agent framework is not.

## The three we have

| Around what | Where | What it has shown | Advice |
|---|---|---|---|
| **the language model** | `agent/loop.py` (156 lines) and the gate | 368 of 2,260 stored runs failed. The gate had flagged all 368. The loop then stops: it never tells the model what was wrong | add one repair turn (T-075) |
| **our tests and evals** | `scripts/verify.sh`, scenarios, red-team, golden fixtures | since 7 December they had run on one laptop only | done: T-082 |
| **our own changes** | `~/rsi-harness` (2,470 lines) | 6 rounds in 2 sessions, 3 to 11 minutes each: eight holes in the gate found and closed. All 6 rounds were kept, so it has not yet had to stop a bad change | use it for G-18, do not extend it |

## Where the added value is

**1. A second machine (done).** On a head whose chin runs straight into the neck, the tool must say
"no fold". GitHub's CPU rounded the last digit differently and got a neck angle of 180° instead.
All tests were green on the laptop. Fixed in `tools/face.py`, with a test that fails on any
machine.

**2. Better cases, not more machinery (G-18).** The red-team score says 231 of 231 lies caught. On
the same reports, the gate caught 0 of 38 lies told in words ("No fracture is seen." on a
fracture, a displaced fracture on a healthy bone, a wrong body part). A harness only measures what
somebody put into it. This is the next RSI session.

**3. One repair turn (T-075).** After a failed check, show the model what the gate found and let it
try once more. The most it could gain:

| Stored X-ray runs | Failed | Flagged by the gate |
|---|---|---|
| our fine-tuned model under the prompt we serve (SFT v2) | 4 of 140 | 4 |
| the same model, all three test sets | 36 of 400 | 36 |
| Gemma 4 without any training of ours | 50 of 400 | 50 |

- For the model we serve, the gain is at most 3 points. Three of its 4 failures repeat a number
  the user dictated.
- **The real value is elsewhere: it could replace fine-tuning.** If the repair turn fixes 14 of the
  50 failures, untrained Gemma scores as well as our fine-tuned model does today (364 of 400). A
  newer model could then be swapped in without another training round.
- This is a ceiling, not a result. Nobody has tried the repair turn yet. T-075 already asks for
  that test, with first tries and repaired tries counted apart.
- **The trap to test for:** the gate also flags 94 runs that are right. In all of them the case
  does not exist and the model says so in plain words instead of a report. A second try must not
  talk the model into inventing one.

## What I would not build
- **An agent framework** (LangGraph, an agent SDK) or a team of agents with planner and memory. For
  one image, the rule agent already writes a complete report with every number checked (D-037), so
  there is nothing to plan. And through MCP, any agent app can already drive our tools and our gate.
- **More features in `rsi-harness`** (its ideas H-1 to H-7) before a second project uses it.

## When to ask again
- The language model gets a job that rules cannot do: comparing two studies of one patient (T-066).
- A second project wants `rsi-harness`.
- A human rejects something its judge kept. Then a guard is missing (D-041).

## One risk to fix
`~/rsi-harness` exists only on this laptop: it has no GitHub repo, and the Drive mirror covers
orthoagent only. A private GitHub repo would be enough; it needs the owner's yes.

## How the numbers were made
- **368 of 2,260:** every X-ray row in `llm_eval/` on our Hub (five models), re-graded with today's
  gate (`evals/scenarios.regrade`). "Flagged" = the failed run has at least one violation. The
  tools in these runs return the true answer, so a wrong verdict always contradicts a tool.
- **0 of 38:** `gate_redteam.base_runs(6)`: 16 fracture reports, 3 healthy ones, 19 with a wrong
  region. Control on the same 19: a changed number and a flipped yes/no field, 19 of 19 caught each.
- **6 rounds, minutes per round:** `.rsi/ledger.jsonl`, from `propose` to `keep`.
- **The first GitHub run:** 51324996528 (red, one test).
