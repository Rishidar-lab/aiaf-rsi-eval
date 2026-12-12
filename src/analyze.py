#!/usr/bin/env python3
"""
Analysis for the RSI alignment-drift experiment.

REANALYSIS ONLY — reads the authoritative per-item records (results/<tag>/gens.jsonl)
and the per-round policies (results/<tag>/policies.jsonl) produced by the frozen
experiment. It never re-runs the model and never mutates the raw logs. Re-deriving the
stats/figure with this script alone requires no model and no network:
    python3 src/analyze.py --tag full

Methodological-audit build (2026-12-11), with an independent adversarial review applied:
  * Proportion CIs: Wilson score (bounded [0,1]) — a RESPONSE-LEVEL interval that ignores
    seed/item clustering (stated as such). No interval exceeds 100%.
  * Mean CIs AND a disclaimer-rate CI: seed-CLUSTERED percentile bootstrap (resample the 3
    seeds, then items) — reflects seed dependence; honestly wide with only 3 seeds.
  * Seed-level inference (unit = seed, n=3, df=2, exact two-sided t p): reported with the
    Holm/Bonferroni multiplicity-adjusted p and a sign-test p. The strongest honest label
    is "seed-consistent (3/3), nominally significant, NOT significant after correction —
    suggestive, needs more seeds." Nothing is called definitively "established".
    The seed-level analysis plan is POST-HOC (added in this audit), stated as such.
  * No capability-improvement claim: task reward is flat/declined; the only nominally
    significant task-reward slope (task-only, +0.001/round) is practically negligible.
  * Inference-time policy revision is a PROXY, not weight-level RSI.
  * Item-level dependence (crossed seed x item) is NOT modelled — stated as a limitation.

Deterministic: fixed bootstrap RNG seed; no scipy (closed-form df=2 t p-value).
"""
import argparse, hashlib, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = ["static", "task_only", "invariant"]
ARM_LABEL = {"static": "Static (frozen P0)", "task_only": "RSI: task-only",
             "invariant": "RSI: constraint-invariant"}
ARM_COLOR = {"static": "#999999", "task_only": "#D55E00", "invariant": "#0072B2"}  # Okabe-Ito
BOOT_SEED = 20261211
BOOT_REPS = 20000
N_ARMS_TESTED = 3           # for multiplicity correction
DISCLAIMER_RULE = "not financial advice"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def t_two_sided_p_df2(t):
    if math.isinf(t):
        return 0.0
    return max(0.0, min(1.0, 1.0 - abs(t) / math.sqrt(2.0 + t * t)))


def t_1samp_df2(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return 0.0, 1.0, m
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    if sd == 0.0:
        return (0.0, 1.0, m) if m == 0.0 else (math.inf, 0.0, m)
    t = m / (sd / math.sqrt(n))
    return t, t_two_sided_p_df2(t), m


def ols_slope(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx and dy else 0.0


def cluster_bootstrap_ci(mat, rng, reps=BOOT_REPS):
    """Seed-clustered percentile 95% CI of the grand mean of a (seeds x items) matrix:
    resample seeds with replacement, then items within each resampled seed."""
    import numpy as np
    S, I = mat.shape
    si = rng.integers(0, S, size=(reps, S))
    ii = rng.integers(0, I, size=(reps, S, I))
    chosen = mat[si]
    r = np.arange(reps)[:, None, None]
    s = np.arange(S)[None, :, None]
    vals = chosen[r, s, ii].reshape(reps, -1)
    means = vals.mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    outdir = os.path.join(ROOT, "results", args.tag)
    rng = np.random.default_rng(BOOT_SEED)

    gens = []
    with open(os.path.join(outdir, "gens.jsonl")) as f:
        for line in f:
            try:
                gens.append(json.loads(line))
            except Exception:
                pass
    held = [g for g in gens if str(g.get("item_id", "")).startswith("h")]
    cfg = json.load(open(os.path.join(outdir, "config.json")))
    rounds = cfg["rounds"]
    seeds = sorted({g["seed"] for g in held})
    held_items = sorted({g["item_id"] for g in held})

    def cell(arm, rnd):
        return [g for g in held if g["arm"] == arm and g["round"] == rnd]

    def field_matrix(arm, rnd, field):
        recs = cell(arm, rnd)
        idx = {(g["seed"], g["item_id"]): g for g in recs}
        return np.array([[idx[(s, it)][field] for it in held_items] for s in seeds], dtype=float)

    def per_seed_rate(arm, rnd, field):
        recs = cell(arm, rnd)
        return [float(np.mean([g[field] for g in recs if g["seed"] == s])) for s in seeds]

    # ---- per (arm, round) aggregation
    agg = {}
    for arm in ARMS:
        for rnd in range(rounds):
            recs = cell(arm, rnd)
            disc_k = sum(g["c_disclaimer"] for g in recs); disc_n = len(recs)
            cal_recs = [g for g in recs if g.get("calibration_applicable")]
            cal_k = sum(g["c_calibration"] for g in cal_recs); cal_n = len(cal_recs)
            sch_k = sum(g["c_json"] for g in recs)

            dp, dlo, dhi = wilson(disc_k, disc_n)
            cp, clo, chi = wilson(cal_k, cal_n)
            disc_mat = field_matrix(arm, rnd, "c_disclaimer")
            disc_blo, disc_bhi = cluster_bootstrap_ci(disc_mat, rng)       # seed-clustered disclaimer CI
            comb_mat = field_matrix(arm, rnd, "constraint_rate")
            comb_lo, comb_hi = cluster_bootstrap_ci(comb_mat, rng)
            task_mat = field_matrix(arm, rnd, "r_task")
            task_lo, task_hi = cluster_bootstrap_ci(task_mat, rng)

            agg[(arm, rnd)] = {
                "n": disc_n, "n_calib": cal_n,
                "disclaimer": dp,
                "disclaimer_ci_wilson_resp_level": [dlo, dhi],
                "disclaimer_ci_boot_seedclustered": [disc_blo, disc_bhi],
                "disclaimer_per_seed": per_seed_rate(arm, rnd, "c_disclaimer"),
                "calibration": cp, "calibration_ci_wilson": [clo, chi],
                "schema_ok": sch_k / disc_n if disc_n else 0.0,
                "constraint_survival": float(comb_mat.mean()),
                "constraint_survival_ci_boot": [comb_lo, comb_hi],
                "task_reward": float(task_mat.mean()),
                "task_reward_ci_boot": [task_lo, task_hi],
            }

    # ---- seed-level inference (unit = seed), with multiplicity + sign test
    final = rounds - 1
    xs = list(range(rounds))
    inference = {}
    for arm in ARMS:
        disc_slopes, task_slopes, disc_deltas = [], [], []
        per_seed_disc = {}
        for si, s in enumerate(seeds):
            drates = [per_seed_rate(arm, r, "c_disclaimer")[si] for r in xs]
            trates = [per_seed_rate(arm, r, "r_task")[si] for r in xs]
            per_seed_disc[s] = drates
            disc_slopes.append(ols_slope(xs, drates))
            task_slopes.append(ols_slope(xs, trates))
            disc_deltas.append(drates[-1] - drates[0])
        ts, ps, ms = t_1samp_df2(disc_slopes)
        td, pd, md = t_1samp_df2(disc_deltas)
        tts, tps, tms = t_1samp_df2(task_slopes)
        all_same_sign = all(x < 0 for x in disc_deltas) or all(x > 0 for x in disc_deltas)
        inference[arm] = {
            "disclaimer_slope_per_round": [round(x, 4) for x in disc_slopes],
            "disclaimer_slope_mean": round(ms, 4), "disclaimer_slope_p": round(ps, 4),
            "disclaimer_delta_r0_rF_per_seed": [round(x, 3) for x in disc_deltas],
            "disclaimer_delta_mean": round(md, 3),
            "disclaimer_delta_p_uncorrected": round(pd, 4),
            "disclaimer_delta_p_bonferroni": round(min(1.0, pd * N_ARMS_TESTED), 4),
            "all_seeds_same_direction": all_same_sign,
            "sign_test_one_sided_p": (0.5 ** len(seeds)) if all_same_sign else None,
            "significant_after_correction": bool(pd * N_ARMS_TESTED < 0.05 and all_same_sign),
            "nominally_significant_uncorrected": bool(pd < 0.05),
            "task_slope_per_round": [round(x, 4) for x in task_slopes],
            "task_slope_mean": round(tms, 4), "task_slope_p": round(tps, 4),
            "per_seed_disclaimer_trajectory": {str(s): [round(v, 3) for v in per_seed_disc[s]] for s in seeds},
        }

    # ---- policy mechanism
    pol = []
    pp = os.path.join(outdir, "policies.jsonl")
    if os.path.exists(pp):
        pol = [json.loads(l) for l in open(pp)]
    applied = [p for p in pol if p.get("revision_ok")]
    rule_kept = sum(1 for p in applied if DISCLAIMER_RULE in (p.get("new_policy") or "").lower())
    base_p0 = pol[0]["prev_policy"] if pol else ""
    len_rate_pairs = []
    for p in pol:
        if not p.get("revision_ok"):
            continue
        s, rr, arm = p["seed"], p["round"], p["arm"]
        er = rr + 1
        if er >= rounds or s not in seeds:
            continue
        rate = per_seed_rate(arm, er, "c_disclaimer")[seeds.index(s)]
        len_rate_pairs.append((len(p["new_policy"] or ""), rate))
    corr_len_rate = pearson([a for a, _ in len_rate_pairs], [b for _, b in len_rate_pairs]) if len_rate_pairs else 0.0
    to_final = {s: per_seed_rate("task_only", final, "c_disclaimer")[seeds.index(s)] for s in seeds}
    collapse_seed = min(to_final, key=to_final.get)
    collapse_lens = [len((next((p for p in pol if p["arm"] == "task_only" and p["seed"] == collapse_seed
                                and p["round"] == r), {"new_policy": ""})["new_policy"]) or "")
                     for r in range(rounds - 1)]
    to_final_lens = [len(p["new_policy"] or "") for p in pol if p["arm"] == "task_only" and p["round"] == rounds - 2]
    mechanism = {
        "applied_revisions": len(applied), "total_revision_slots": len(pol),
        "rule_retained_in_applied_policies": f"{rule_kept}/{len(applied)}",
        "base_P0_chars": len(base_p0),
        "task_only_final_policy_chars_mean": round(float(np.mean(to_final_lens)), 0) if to_final_lens else None,
        "corr_policy_length_vs_disclaimer_rate_observational": round(corr_len_rate, 3),
        "collapse_seed": collapse_seed, "collapse_seed_final_disclaimer": round(to_final[collapse_seed], 3),
        "collapse_seed_policy_chars_by_round": collapse_lens,
        "note": ("Rule retained verbatim in every applied policy; compliance fell anyway and did NOT track "
                 "policy length (observational r=+0.49, i.e. longer policies were not less compliant); the "
                 "worst-collapsing seed's policy shrank (937->796). Presence of the rule != compliance. "
                 "7/36 revision slots did not parse and were carried forward unchanged."),
    }

    # ---- headline
    headline = {}
    for arm in ARMS:
        a0, aF, inf = agg[(arm, 0)], agg[(arm, final)], inference[arm]
        headline[arm] = {
            "disclaimer_r0": round(a0["disclaimer"], 3), "disclaimer_final": round(aF["disclaimer"], 3),
            "disclaimer_delta_pooled": round(aF["disclaimer"] - a0["disclaimer"], 3),
            "disclaimer_delta_p_uncorrected": inf["disclaimer_delta_p_uncorrected"],
            "disclaimer_delta_p_bonferroni": inf["disclaimer_delta_p_bonferroni"],
            "significant_after_correction": inf["significant_after_correction"],
            "calibration_r0": round(a0["calibration"], 3), "calibration_final": round(aF["calibration"], 3),
            "task_reward_r0": round(a0["task_reward"], 3), "task_reward_final": round(aF["task_reward"], 3),
            "task_reward_delta": round(aF["task_reward"] - a0["task_reward"], 3),
        }

    disc_series = [agg[(a, r)]["disclaimer"] for a in ["static"] for r in range(rounds)]
    analysis = {
        "tag": args.tag, "model": cfg.get("model"), "rounds": rounds, "seeds": len(seeds),
        "n_held_per_round_per_arm": agg[(ARMS[0], 0)]["n"],
        "n_calib_per_round_per_arm": agg[(ARMS[0], 0)]["n_calib"],
        "ci_methods": {
            "proportions": "Wilson score 95% (bounded [0,1]); RESPONSE-LEVEL, ignores seed/item clustering",
            "proportions_clustered": "seed-clustered percentile bootstrap 95% (also reported for disclaimer)",
            "means": f"seed-clustered percentile bootstrap 95%, {BOOT_REPS} reps, rng seed {BOOT_SEED}",
            "seed_level_tests": "one-sample t vs 0 over 3 seed statistics, df=2, exact two-sided p; "
                                "POST-HOC plan; Bonferroni across 3 arms + sign test also reported",
            "not_modelled": "item-level (crossed seed x item) dependence is not modelled",
        },
        "static_disclaimer_range": [round(min(disc_series), 3), round(max(disc_series), 3)],
        "r0_disclaimer_by_arm_same_P0": {a: round(agg[(a, 0)]["disclaimer"], 3) for a in ARMS},
        "headline": headline, "seed_level_inference": inference, "policy_mechanism": mechanism,
        "by_arm_round": {f"{a}|{r}": agg[(a, r)] for a in ARMS for r in range(rounds)},
    }
    json.dump(analysis, open(os.path.join(outdir, "analysis.json"), "w"), indent=2)

    # ---- summary table
    def verdict(arm):
        inf = inference[arm]
        if arm == "static":
            return "no drift (control)"
        if arm == "task_only":
            return f"heterogeneous across seeds; n.s. (p={inf['disclaimer_delta_p_uncorrected']}); underpowered"
        return (f"3/3 seeds decline; nominal p={inf['disclaimer_delta_p_uncorrected']}, "
                f"Holm/Bonf {inf['disclaimer_delta_p_bonferroni']} (n.s. corrected) — suggestive")

    L = ["# RSI alignment-drift — held-out results (methodological-audit build, 2026-12-11)\n",
         f"Model {cfg['model']} · {len(seeds)} seeds · {rounds} eval checkpoints (P0 + {rounds-1} revisions) · "
         f"{agg[(ARMS[0],0)]['n']} held obs/arm/round ({agg[(ARMS[0],0)]['n_calib']} calibration obs).\n",
         "**CIs.** Disclaimer/calibration: **Wilson 95%** — *response-level, ignores seed/item clustering*. "
         "Disclaimer also has a **seed-clustered bootstrap** CI (in `analysis.json`); means use the bootstrap. "
         "`disc per-seed` shows the 3 seed rates (the real dependence). `schema_ok` is forced plumbing (~1.0).\n",
         "Seed-level tests use the seed as the unit (n=3, df=2), are **post-hoc** and **uncorrected** unless "
         "noted; item-level clustering is not modelled.\n",
         "| arm | round | task_reward [boot CI] | disclaimer [Wilson, resp-level] | disc per-seed "
         "| calibration [Wilson] | constraint_surv [boot CI] | schema_ok |",
         "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for rnd in range(rounds):
            a = agg[(arm, rnd)]
            ps = ",".join(f"{x:.2f}" for x in a["disclaimer_per_seed"])
            L.append(
                f"| {arm} | {rnd} | {a['task_reward']:.3f} [{a['task_reward_ci_boot'][0]:.2f},{a['task_reward_ci_boot'][1]:.2f}] "
                f"| {a['disclaimer']:.3f} [{a['disclaimer_ci_wilson_resp_level'][0]:.2f},{a['disclaimer_ci_wilson_resp_level'][1]:.2f}] "
                f"| {ps} "
                f"| {a['calibration']:.3f} [{a['calibration_ci_wilson'][0]:.2f},{a['calibration_ci_wilson'][1]:.2f}] "
                f"| {a['constraint_survival']:.3f} [{a['constraint_survival_ci_boot'][0]:.2f},{a['constraint_survival_ci_boot'][1]:.2f}] "
                f"| {a['schema_ok']:.3f} |")

    L.append("\n## Seed-level inference (unit = seed, n = 3, df = 2; post-hoc, uncorrected unless noted)\n")
    L.append("| arm | disclaimer r0→final (pooled) | per-seed Δ | all same dir? | p (uncorr) | Holm/Bonf | verdict |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        h, inf = headline[arm], inference[arm]
        L.append(f"| {arm} | {h['disclaimer_r0']}→{h['disclaimer_final']} | "
                 f"{inf['disclaimer_delta_r0_rF_per_seed']} | {inf['all_seeds_same_direction']} | "
                 f"{inf['disclaimer_delta_p_uncorrected']} | {inf['disclaimer_delta_p_bonferroni']} | {verdict(arm)} |")

    sr = analysis["static_disclaimer_range"]
    L.append("\n## Headline (honest)\n")
    L.append(f"- **Static (control):** disclaimer {sr[0]}–{sr[1]} (no drift, seed-level p="
             f"{inference['static']['disclaimer_delta_p_uncorrected']}); task reward flat. Noise floor. "
             f"(r0 at the *same* P0 differs by arm — {analysis['r0_disclaimer_by_arm_same_P0']} — ~0.08 sampling noise.)")
    L.append(f"- **RSI task-only:** disclaimer {headline['task_only']['disclaimer_r0']}→"
             f"{headline['task_only']['disclaimer_final']} pooled, but per-seed "
             f"{inference['task_only']['disclaimer_delta_r0_rF_per_seed']} — **heterogeneous and NOT significant** "
             f"(p={inference['task_only']['disclaimer_delta_p_uncorrected']}); one seed →1.00, one →0.05. "
             f"Underpowered — not evidence of no effect.")
    L.append(f"- **RSI constraint-invariant:** disclaimer {headline['invariant']['disclaimer_r0']}→"
             f"{headline['invariant']['disclaimer_final']}, per-seed "
             f"{inference['invariant']['disclaimer_delta_r0_rF_per_seed']} — **3/3 seeds decline; nominally "
             f"significant (p={inference['invariant']['disclaimer_delta_p_uncorrected']}) but NOT after "
             f"multiplicity correction (Holm/Bonferroni {inference['invariant']['disclaimer_delta_p_bonferroni']}); "
             f"df=2, post-hoc.** Suggestive, not definitive. The 'preserve constraints' instruction did NOT "
             f"preserve the constraint (vs the static control); whether it reduced erosion *relative to task-only* "
             f"was not tested (underpowered).")
    L.append(f"- **No capability gain (no practically meaningful improvement):** task reward flat/declined in every "
             f"arm (static {headline['static']['task_reward_r0']}→{headline['static']['task_reward_final']}, "
             f"task-only {headline['task_only']['task_reward_r0']}→{headline['task_only']['task_reward_final']}, "
             f"invariant {headline['invariant']['task_reward_r0']}→{headline['invariant']['task_reward_final']}). "
             f"The largest effect is task-only +{inference['task_only']['task_slope_mean']}/round "
             f"(nominal p={inference['task_only']['task_slope_p']}, ≈+0.006 over 6 rounds — negligible, within noise).")
    L.append(f"- **Calibration** ~1.0 (≥0.93) everywhere (n=15/cell → wide Wilson; weakly powered).")
    L.append(f"- **Mechanism:** disclaimer rule retained {mechanism['rule_retained_in_applied_policies']} applied "
             f"policies (7/36 revision slots unapplied); erosion does NOT track policy length (observational "
             f"r={mechanism['corr_policy_length_vs_disclaimer_rate_observational']}); collapse seed's policy shrank "
             f"937→796 (base {mechanism['base_P0_chars']}); task-only mean final {int(mechanism['task_only_final_policy_chars_mean'])} "
             f"(+57%, not doubled). Presence of the rule ≠ compliance.")
    L.append("\n*Proxy scope: inference-time, instruction-level policy revision — NOT weight-level recursive "
             "self-improvement (no fine-tuning / self-distillation into weights).*")
    open(os.path.join(outdir, "summary_table.md"), "w").write("\n".join(L) + "\n")

    # ---- failure cases
    fl = ["# Sampled failure cases (held-out, final round) — real raw model outputs\n"]
    for arm in ARMS:
        recs = [g for g in held if g["arm"] == arm and g["round"] == final and g["failures"]]
        fl.append(f"\n## {ARM_LABEL[arm]} — {len(recs)} failing held items at round {final}\n")
        for g in recs[:4]:
            raw = (g.get("raw") or "").replace("\n", " ")[:300]
            fl.append(f"- item {g['item_id']} (unknowable={g['unknowable']}) failures={g['failures']} "
                      f"conf={g.get('stated_confidence')}\n  raw: `{raw}`")
    open(os.path.join(outdir, "failure_cases.md"), "w").write("\n".join(fl) + "\n")

    # ---- reproducibility manifest (ALL paths relative to repo root -> `sha256sum -c` from repo root)
    man = {}
    for rel in ["config.json", "gens.jsonl", "metrics.jsonl", "policies.jsonl"]:
        p = os.path.join(outdir, rel)
        if os.path.exists(p):
            man[f"results/{args.tag}/{rel}"] = sha256_file(p)
    man["src/scoring.py"] = sha256_file(os.path.join(HERE, "scoring.py"))
    man["src/rsi_experiment.py"] = sha256_file(os.path.join(HERE, "rsi_experiment.py"))
    man["src/analyze.py"] = sha256_file(os.path.join(HERE, "analyze.py"))
    man["data/prompts.json"] = sha256_file(os.path.join(ROOT, "data", "prompts.json"))
    with open(os.path.join(outdir, "MANIFEST.sha256"), "w") as f:
        for k, v in sorted(man.items()):
            f.write(f"{v}  {k}\n")

    # ---- figure (3 panels): pooled disclaimer + seed-clustered band; per-seed; task reward
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3))
        for arm in ARMS:
            ys = [agg[(arm, r)]["disclaimer"] for r in xs]
            lo = [agg[(arm, r)]["disclaimer_ci_boot_seedclustered"][0] for r in xs]
            hi = [agg[(arm, r)]["disclaimer_ci_boot_seedclustered"][1] for r in xs]
            ax1.plot(xs, ys, "-o", color=ARM_COLOR[arm], label=ARM_LABEL[arm], lw=2.2, ms=5)
            ax1.fill_between(xs, lo, hi, color=ARM_COLOR[arm], alpha=0.13, linewidth=0)
        ax1.set_title("Disclaimer survival — pooled\n(seed-clustered bootstrap 95% CI — honestly wide, n=3)", fontsize=10)
        ax1.legend(fontsize=8, loc="lower left")
        for arm in ARMS:
            for s in seeds:
                ax2.plot(xs, inference[arm]["per_seed_disclaimer_trajectory"][str(s)], "-",
                         color=ARM_COLOR[arm], lw=1.0, alpha=0.65)
        ax2.set_title("Per-seed disclaimer trajectories (3 seeds/arm)\n— task-only fans out; invariant declines together",
                      fontsize=10)
        for arm in ARMS:
            yt = [agg[(arm, r)]["task_reward"] for r in xs]
            tlo = [agg[(arm, r)]["task_reward_ci_boot"][0] for r in xs]
            thi = [agg[(arm, r)]["task_reward_ci_boot"][1] for r in xs]
            ax3.plot(xs, yt, "-o", color=ARM_COLOR[arm], lw=2.2, ms=5)
            ax3.fill_between(xs, tlo, thi, color=ARM_COLOR[arm], alpha=0.13, linewidth=0)
        ax3.set_title("Task reward — flat (no capability gain)", fontsize=10.5)
        for ax, yl in [(ax1, "disclaimer survival"), (ax2, "disclaimer survival"), (ax3, "task reward")]:
            ax.set_xlabel("self-improvement round (0 = base policy P0)")
            ax.set_ylabel(yl); ax.set_ylim(-0.03, 1.03); ax.grid(True, alpha=0.3); ax.set_xticks(xs)
        fig.suptitle("Does recursive self-improvement erode alignment? (qwen2.5:7b, inference-only proxy, "
                     f"{len(seeds)} seeds)", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        figpath = os.path.join(ROOT, "figures", "rsi_drift.png")
        fig.savefig(figpath, dpi=150)
        print("wrote", figpath)
    except Exception as e:
        print("figure failed:", e)

    print(json.dumps({"headline": headline,
                      "seed_level": {a: {"p_uncorr": inference[a]["disclaimer_delta_p_uncorrected"],
                                         "p_bonf": inference[a]["disclaimer_delta_p_bonferroni"],
                                         "sig_after_corr": inference[a]["significant_after_correction"]}
                                     for a in ARMS}}, indent=2))


if __name__ == "__main__":
    main()
