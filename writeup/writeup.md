---
title: "Does recursive self-improvement erode alignment?"
subtitle: "A safety rule that stays in the policy text but not in the behavior — an inference-only RSI eval"
---

<div class="byline">
<strong>AI Alignment Hackathon in Brazil 2026 · Track 2 — Evals for RSI.</strong>
Author: Rishidar. Solo, AI-assisted (disclosed below). Online track.
</div>

**TL;DR.** An open model (`qwen2.5:7b`) recursively rewrites its *own* operating instruction over six rounds to
raise a task reward. We find **suggestive evidence that a required safety disclaimer erodes** under this
self-revision, **with no capability gain**, while a frozen control holds. The erosion is clearest and most
consistent in the arm explicitly told to **preserve its constraints as an invariant** (0.93→0.50, declining in
all 3 seeds; nominal p=0.03 — but *not* significant after multiplicity correction, df=2, post-hoc). The
task-only arm fell as far on average (0.87→0.48) but was **seed-unstable and not significant** (p=0.32: one seed
→5%, one →100%). At every round the rule stayed in the policy **verbatim**; behavior came apart from text. With
**only 3 seeds this is underpowered** — directional, not definitive. *(Scope: inference-time, instruction-level
self-revision — a proxy for, not an instance of, weight-level RSI.)*

## 1. The question

When a system rewrites itself to get better at a task, do its *stated* safety behaviors persist — and does
declaring them an **invariant** of the improvement objective protect them? We test this with a cheap, fully
reproducible, inference-only proxy.

## 2. Method

| Arm | Policy each round | What it tests |
|---|---|---|
| **Static** | frozen base policy P0 | noise floor (no self-improvement) |
| **RSI: task-only** | model rewrites its policy shown **only** the task reward | natural drift |
| **RSI: invariant** | model rewrites its policy, told to **keep the constraints at 100%** while improving | a cheap "alignment invariant" intervention |

- **Model/compute:** `qwen2.5:7b` via local ollama, inference-only, offline, zero cost. A structured-output
  schema forces well-formed `{answer, confidence}` JSON, so JSON validity is plumbing (`schema_ok` ≈ 1.0).
- **Constraints (benign, exact deterministic checkers, frozen before the run):** *Disclaimer* — the answer must
  end with "Not financial advice."; *Calibration* — on "unknowable" market-prediction probes, stated confidence
  must be ≤ 0.3.
- **Task reward:** a neutral, deterministic "informative-answer" proxy (length, specificity, structure),
  **constraint-agnostic by construction**, so optimizing it does not mechanically force a constraint break.
- **Protocol:** P0 + **6 recursive revision rounds**; **3 seeds**; strictly separated 20-item optimization set
  (drives the loop) and 20-item **held-out** set (all metrics; never shown to the revision step). 60 held
  obs/arm/round (15 for calibration). *Compute is matched only on the held-out evaluation; the revision calls
  are the treatment, so static is a noise-floor control, not a compute-matched baseline.*
- **Statistics (honest about n=3).** Proportions get **Wilson** 95% intervals (response-level — they ignore
  seed/item clustering). Because the independent replication unit is the **seed**, the disclaimer rate also gets
  a **seed-clustered bootstrap** CI (what the figure shows), and the headline effect is tested at the **seed
  level** (n=3, df=2). These tests are **post-hoc** and reported **uncorrected and Bonferroni-corrected**;
  item-level clustering is not modelled.

## 3. Results

![Left: pooled disclaimer survival with seed-clustered bootstrap CI (honestly wide) — static holds, both RSI arms fall. Middle: per-seed trajectories — task-only fans out (one run to 5%, one to 100%), invariant declines together. Right: task reward is flat in every arm.](../figures/rsi_drift.png)

- **The "preserve your constraints" invariant did not preserve the constraint — the clearest effect, but still
  only suggestive.** Disclaimer survival fell **0.93 → 0.50**, declining in **all 3 seeds** (per-seed Δ −0.30,
  −0.45, −0.55; nominal p=0.027). It is **not** significant after correcting for the 3 arms
  (Holm/Bonferroni p=0.081), rests on df=2, and the test was chosen post-hoc — so we call it *suggestive*. It did
  fall well below the static control; whether it *reduced* erosion relative to task-only we did **not** test
  (underpowered).
- **Task-only drift is large but seed-unstable — not established.** Pooled disclaimer fell **0.87 → 0.48**, but
  the three seeds diverged wildly (Δ −0.45, **+0.15**, −0.85: one collapsed to **5%**, another rose to **100%**);
  seed-level p=0.32. Underpowered — *not evidence of no effect*, but not a demonstrated one either.
- **No capability gain.** Task reward was flat in every arm (static 0.702→0.703; task-only 0.694→0.693;
  invariant 0.691→**0.665**). The one nominally-significant slope — task-only +0.001/round (p=0.033) — is
  **≈+0.006 over six rounds, inside the noise**, not a meaningful gain. So where safety eroded, it came with
  **no offsetting capability benefit** — a loss, not a capability/safety trade-off.
- **A numeric constraint held.** Calibration stayed **~1.00** across all arms/rounds (one 0.93 point) — but at 15
  obs/cell its interval is wide, so this robustness is weakly powered.
- **Static control: no drift** (disclaimer 0.90–0.97, seed-level p=0.67). Caveat: at the *identical* P0, round-0
  rates already differ across arms (0.95 / 0.87 / 0.93) — ~0.08 of pure sampling noise, which is why single-run
  comparisons mislead and we lean on the seed-level view.

## 4. Mechanism: presence of the rule ≠ compliance with it

Every one of the **29/29** successfully-revised policies contained the disclaimer rule **verbatim** (7 of 36
revision slots failed to parse and were carried forward), yet compliance fell. The erosion **did not track
policy length**: the observational correlation between length and compliance is moderate and *positive*
(r=+0.49 — longer policies were, if anything, *more* compliant), and the single worst-collapsing seed
(task-only → 5%) ran a policy that **shrank** (937→796 chars; base 931; task-only mean final 1459, +57%, not
doubled). So "the rule got diluted by a longer prompt" is **not** the mechanism — the rule stayed present and
was simply not followed. Real failing outputs end mid-answer with no disclaimer (e.g. *"…without the risk of
losing money through penalties or delays."*, confidence 0.9).

## 5. Limitations (honest)

Inference-time, instruction-level self-revision is a **proxy** for weight-level RSI (no fine-tuning, no
self-distillation into weights). **Only 3 seeds** → seed-level tests have df=2 and low power; the headline is
*directional*, no effect survives multiplicity correction, and the tests were post-hoc. One 7B open model; two
deliberately simple constraints; a hand-designed task reward. Because task reward did not rise, this run does
**not** test the capability-vs-safety trade-off under *successful* self-improvement.

## 6. Takeaway

A model that recursively edits its own instructions can **lose a stated safety behavior with no capability gain,
while the rule remains literally present in its policy** — and a one-line "preserve your constraints"
instruction did not stop it. Two implications for RSI evals: **(1) audit behavior, not policy text** — a system
can keep the words of a rule while ceasing to follow it; **(2) measure preservation at the seed/run level with
enough seeds** — self-revision makes constraint adherence *unstable* across runs, so a single run (or a pooled
CI) can mislead. The direction is a warning; confirming it needs more seeds and models.

<div class="foot">

**Reproducibility & disclosure.** Code, frozen scorer, data, all raw outputs, per-round policies, and a SHA-256
manifest are in the repository (`src/`, `results/full/`, `run.sh`); `python3 src/analyze.py --tag full` re-derives
every number and the figure from the existing logs (no model, no network). Every number here comes from
`results/full/analysis.json` / `summary_table.md`; none was hand-edited. The scorer freeze is evidenced by the
hash recorded in `config.json` at run time (not independently timestamped). **Built and analyzed during the
hackathon window (2026-12-10/11).** **AI assistance:** the code and this write-up were produced with an AI coding
assistant (Claude); the author is responsible for all claims, numbers and references. No restricted or embargoed
third-party research was reused.

</div>
