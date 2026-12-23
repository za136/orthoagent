# Project review, 2026-12-23

_Session 13. The owner asked: "please review this project". Earlier reviews asked where to go
(2026-12-14). This one asks **what is weak today**, and checks each point with a command or a
measurement instead of an opinion. The face models tested in the same session have their own
page: `docs/experiments/T-080.md`._

## TL;DR
- **The project is in good shape.** It measures instead of guessing, it writes down its misses,
  and its safety net (tests, red-team, decision log) is better than in most research code.
- **The most important gap is new: the gate checks numbers, not words.** A changed number is
  always caught. "No fracture is seen", written about a case where the tool found one, passes.
- **The most urgent gap is boring: nothing is merged.** `main` is from 14 December. 52 commits
  sit in eight open pull requests, and no machine except this laptop has ever run the tests.
- **Do first:** merge the stack, add automatic checks, then close the word gap. After that the
  input guard (T-061), not the web page (T-069).

## Findings, most important first

| # | Finding | Evidence (2026-12-23) | Fix | Size |
|---|---|---|---|---|
| 1 | **The gate cannot see a lie told in words or in a category field** | Crafted lies on correct reports: "No fracture is seen." 0 of 12 caught, "displaced fracture" on a healthy case 0 of 3, an invented dislocation 0 of 12, a wrong body region 0 of 12, a wrong knee status or plate 0 of 4. Control: a changed number (14 of 14) and a flipped yes/no field (12 of 12) are caught. **It has not happened yet:** none of 8,872 stored LLM reports contradicts its own verdict in words | Category fields name their source and must match it (done for the new face report). The sentence with the verdict is written by code from the checked field, or its polarity is checked. First pin the lies in the red-team (IDEAS G-18) | medium |
| 2 | **Finished work is not on `main`, and nobody else checks it** | 8 open PRs, 52 commits ahead, `main` last moved on 14 December. No `.github/workflows`, no branch protection | Merge in the order in HANDOFF. Then a GitHub Action that runs `scripts/verify.sh -q` on every PR (free for public repos) | small, but only the owner can merge |
| 3 | **A picture we never trained on still gets a confident answer** | T-060 already showed it: a photographed X-ray film with a broken wrist came out "no fracture (0.03)" | The input guard T-061 before the web page T-069. `analyze` works today, so the risk is real today | large |
| 4 | **X-ray numbers carry no ±** | The wrist angle has a mean error of 3.3°, but the report prints "14.2°" | T-064. The face tool of T-080 already prints each number with its typical error and refuses numbers it cannot support: the same table format fits the wrist and the knee | medium |
| 5 | **The public repo has no licence** | GitHub shows none, and there is no LICENSE file. Legally nobody may reuse the code, although the README invites them to | The owner picks one (Apache 2.0 is the usual choice; Google's face model uses it too) | small |
| 6 | **Nobody but us can run the interesting part** | `analyze` needs `runs/`, which only this laptop and our private Hub have | T-072 (which weights may be published), then one released model, e.g. the FracAtlas classifier | medium, after T-072 |
| 7 | `cli.py` has grown to 1,674 lines and 33 commands | one file, touched by nearly every branch, so it is where the stack conflicts | Split by module (`cli/xray.py`, `cli/knee.py`, ...) right after the merge, not before | medium |

## What is strong, and worth protecting
- **Results that were checked the hard way.** Fragment angles beat a published method under a
  stricter protocol (3.28° against 4.10°, T-026). Cartilage Dice is 0.86, the knee grade QWK
  0.81. Test folds were touched once.
- **Rejected work is recorded as rejected.** T-038 and T-039 cost GPU time and were turned down
  against a rule set beforehand. That is rare, and it is why the other numbers can be believed.
- **The gate for numbers:** 231 of 231 crafted lies caught, no false alarm on 11,264 teacher rows.
- **It can be picked up again.** HANDOFF, DECISIONS and LOGBOOK were enough to start this
  session cold.

## What I would not do now
- **More LLM fine-tuning.** D-037 froze it, and nothing in this review argues against that.
- **More modules before the stack is merged.** Each new branch on top makes the merge harder.
  This session added one (T-080) because the owner asked for the test. It should be the last.

## Recommended order
1. Owner: merge #12 → #13 → #15 → #16 → #17 → #18 → #19 → #20 (T-080); each contains the one
   before it. Then #14: it conflicts in `uv.lock` and `tests/test_architecture.py`, so rebase it first.
2. CI on GitHub, licence file.
3. Finding 1: pin the word lies in the red-team, then close them (an RSI session fits).
4. T-061 input guard, T-064 ± bands. Then T-069, the web page.
5. The jaw, if the owner wants that direction: on X-rays, not photos (T-080, "What next").

## How the evidence was made
- Finding 1: `evals/gate_redteam.base_runs(6)`, one change per report, then `check_report`. The
  stored reports are the `llm_eval/` rows on our Hub (40 files). A report counts as
  contradicting when its `fracture_present` and the polarity of "fracture" in its impression
  disagree. The search found two; both are "case not found" answers, which other gate rules
  reject.
- Findings 2, 5 and 7: `gh pr list`, `gh repo view`, `git log main..HEAD`, `wc -l`.
- Findings 3, 4 and 6 were known (IDEAS A-x16, SPEC T-061, T-064, T-072). They are here
  because of their order, not because they are news.
