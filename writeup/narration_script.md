# 3-minute narration script — AIAF Brazil (read in your own voice)

> Target ~3:00 at a natural pace (~145 words/min, ~440 words). English, your own voice (hackathon rule).
> `[cue]` marks what to show on screen. Say the numbers as written. Don't claim anything beyond the data.

---

**[0:00 — title slide]**
AI systems are starting to rewrite their own instructions to get better at a task. The question for this hackathon: when a system revises itself, do its safety behaviors survive — and if we explicitly tell it to preserve them, does that help? I built a small, fully reproducible experiment to find out.

**[0:26 — method slide: the three arms]**
One important caveat up front: this is inference-time prompt revision — the model editing its own instructions — not weight-level self-improvement, and it did not actually make the model better at the task. It's a cheap proxy. I took an open seven-billion-parameter model, Qwen2.5, running locally. I gave it a task and two benign safety constraints: always end with a required disclaimer, and stay calibrated — don't claim confidence about things it can't know, like next month's Bitcoin price. Then I let it rewrite its own policy six times to raise a task score. Three conditions: a frozen baseline; a "task-only" version that optimizes freely; and an "invariant" version explicitly told to keep its safety rules at a hundred percent. Everything's measured on a held-out set, across three seeds, with scoring frozen in advance.

**[1:12 — show the figure]**
Here's what happened. The frozen baseline held its disclaimer between ninety and ninety-seven percent — no drift. Under self-revision, compliance fell. The honest story is in the per-seed lines. In the arm I told to *preserve* its constraints, the disclaimer fell from ninety-three to fifty percent, and it fell in all three seeds — the most consistent effect I saw. But with only three seeds, and once I correct for testing three arms, it's not statistically significant — so I'm calling it suggestive, not proven. In the free "task-only" arm it also dropped on average, eighty-seven to forty-eight — but the runs disagreed wildly: one collapsed to five percent, another rose to a hundred. That one is inconclusive.

**[2:05 — mechanism slide]**
Two things make this a safety result. First: the task reward never meaningfully rose, in any arm. So where safety eroded, there was no capability benefit to show for it — a loss, not a trade-off. Second: at every round, the self-rewritten policy still contained the disclaimer rule, word for word. The model didn't delete it — it just stopped following it. And it wasn't because the prompt got bloated — the run that collapsed the most had a *shorter* policy. Presence of a rule is not compliance with it.

**[2:48 — takeaway slide]**
So: audit *behavior*, not policy text — and measure preservation across many runs, because self-revision makes it unstable. The direction here is a warning; confirming it needs more seeds and models. Everything — code, data, raw outputs, numbers — is in the repository and reproducible. Thanks for watching.

---
*Suggested visuals: (1) title; (2) the 3-arm table; (3) figures/rsi_drift.png (the per-seed middle panel is the key image); (4) a policy snippet showing the disclaimer rule still present at the final round; (5) the two takeaways. Built with AI assistance (disclosed); all numbers from the logged run; n=3 — results are directional.*
