# %% [markdown]
# # 09 Combined: best design per task plus rank features if they helped, decided at run time
#
# **Expected runtime:** about 5-8 minutes with 8 threads in the expected case (rank features did not help, so
# only two seed-0 reproducibility fits run, plus two FoldData builds and two perturbation tests). Worst case
# (rank features helped on both tasks, GymHGNN pick on t1): about 30 minutes, hard limit 45. Run headless with
# `--timeout-min 50`. Every fit is stored in `results/combined/confirm_runs.jsonl` and skipped on a re-run;
# follow progress with `tail -f results/combined/progress.log`.
#
# **Idea.** Round 2 tried two ideas: the GraphGym design space (You, Ying & Leskovec, NeurIPS 2020; lecture 19;
# notebooks 07 and 08) and a rank map of the numeric features for real-table imperfections (PluRel, lecture 16;
# notebook 06). This notebook decides, per task and only from saved validation results, what the final round-2
# recipe is. If the rank features helped on validation, it trains the design pick with rank features and
# checks the combination against the same adoption rule.
#
# **Hypothesis.** The two ideas act on different parts of the model (the architecture vs the input scaling), so
# their gains could add up. The pilot evidence predicts `rf_helps = false` on both tasks, in which case the recipe
# is the design pick (or the best round-2 candidate) and nothing is retrained.
#
# **Protocol.** Fold 117: supervision 109-115, validation 116; second validation 115 (supervision 109-114) as a
# pass / fail guard only; refit 109-116 at the same-seed validation E* (horizon max_epochs); test 117 reported
# only. Seeds 0, 1, 2. Task 1 at t0 = 0 under "+stream", Task 2 "plain". Congress 118 is never built and 119 is
# never loaded.
#
# **Selection rule (validation only).** reference = the best 3-seed val-116 mean among the learned baselines and
# the improvements adopted in earlier rounds (expected: lineage_g3 for t1, R-GCN for t2). design = the
# family pick of 07 / 08 with the highest val-116 mean (the selection.json winner; the 115 guard never
# selects). rf_on = `verdict.rf_helps[task]` of 06.
# A recipe is **adopted** iff its val-116 mean beats the reference by more than `config.D_TOL` (0.005 Recall@20,
# 0.01 AUROC) AND it passed the 115 guard (positive mean gain on 115 and at least 2 of 3 seeds above the
# reference mean). rf models alone are never adopted (no 115 check). If nothing passes, the recipe is the best
# round-2 candidate by validation, labelled "not adopted". The decision code loads only role == 'val' rows;
# test rows are attached after the decisions are frozen (hash-checked).

# %%
import json
import sys
from pathlib import Path

import pandas as pd
import torch

for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:     # make `import baselines` work from any folder
    if (_p / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p)); break
    if (_p / "notebooks" / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p / "notebooks")); break

from baselines import config, data, features, models, report, train
import improvements.combined as CB
import improvements.leaderboard as LB

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# %%
THREADS = 8
QUICK = False                     # True = 2-epoch smoke test (writes to results/combined/quick/, repro not compared)

cfg = config.RunConfig(mode="simple", tasks=("t1", "t2"), seeds=CB.SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
assert not cfg.locked_118, "Congress 118 is locked"
train.set_threads(cfg.threads)
timer = report.Timer()
OUT = CB.out_dir(cfg)
REG = CB.register(models, config)
print(f"fold {CB.FOLD} | seeds {CB.SEEDS} | threads {cfg.threads}" + (" | QUICK" if cfg.quick else "")
      + f" | registered {', '.join(REG.name)} | output {OUT}")

# %% [markdown]
# ## 1. Inputs and validation-only decisions
# Reads selection.json of 07 / 08, verdict.json of 06, the cached baselines, the round-1 results and
# results/registry.json, and fails loudly if any file is missing or has the wrong schema. Every number used
# below is recomputed from the validation rows of the result files and cross-checked against the JSON files.

# %%
INP = CB.load_inputs()
DEC_FRAME = CB.decision_frame(INP)
assert (DEC_FRAME.role == "val").all(), "decision frame holds validation rows only"
PLANS = {t: CB.plan(t, INP, DEC_FRAME) for t in ("t1", "t2")}
for t, p in PLANS.items():
    ref, des, rf = p["reference"], p["design"], p["rf"]
    lb_ref = LB.reference(t, 2)["model"]
    assert lb_ref == ref["model"], f"{t}: leaderboard reference {lb_ref} != {ref['model']}"
    d = des["design"]
    print(f"{t}: reference {ref['model']} val116 {ref['val']['mean']:.4f} +- {ref['val']['sd']:.4f} ({ref['how']}); "
          f"ref115 {p['ref115']['mean']:.4f}")
    print(f"    design: " + ("none" if d is None else
          f"{d['family']} {d['model']} val116 {d['val116']['mean']:.4f} (gain {d['gain116']:+.4f}), 115 gain "
          f"{d['gain115']:+.4f} ({d['wins115']}/3) passed {d['passed_115']}, design_passes {des['design_passes']}"
          + (" [flagged: the design pick failed the 115 guard]" if des["flagged_no_pass"] else "")))
    print(f"    rf_on {rf['rf_on']}" + (f" (source {', '.join(rf['source_models'])})" if rf["rf_on"] else "")
          + f" -> action {p['action']}" + ("" if p["source"] is None else f", source {p['source']['slug']}/{p['source']['model']}"))

# %% [markdown]
# ## 2. Fits
# `retrain` (rf_on): the design pick's exact model and train config inside `rank_features.active('rf')`, named
# `combined_<task>`: validation 116 x 3 seeds, validation 115 x 3 seeds, refit at E* and test 117. `copy`: one
# seed-0 validation fit of the recipe's source, which must reproduce the stored value within 1e-6 with the same
# E*. Each FoldData is checked (nothing above 117, every feature name passes the allowlist) and the perturbation
# test (one thread) runs on a trained model of each task. One line is printed per fit.

# %%
with timer("load corpus"):
    corpus = data.load_corpus(cfg)
COMBS, REPS = {}, {}
for t, p in PLANS.items():
    with timer(f"{t} {p['action']}"):
        if p["action"] == "retrain":
            COMBS[t], REPS[t] = CB.combined_fits(p, cfg, corpus, OUT), None
        else:
            COMBS[t], REPS[t] = None, CB.repro_fit(p, cfg, corpus, OUT)

# %% [markdown]
# ## 3. Leak checks
# Every check below raises if it fails. New feature names (the zero__ indicators of the rank map, if any) pass
# `features.assert_allowed`; no FoldData holds a Congress above 117; the perturbation test moved post-cutoff
# events by 1000 days and the scores did not change.

# %%
LEAK = []
for t in PLANS:
    fcs = COMBS[t]["feature_checks"] if COMBS[t] else [REPS[t]["feature_check"]]
    pert = COMBS[t]["perturbation"] if COMBS[t] else REPS[t]["perturbation"]
    for fc in fcs:
        features.assert_allowed(fc["indicators"])
        assert fc["max_congress"] <= 117
        LEAK.append(dict(task=t, check=f"allowlist + max Congress ({fc['fd']})", detail=f"{fc['n_names']} names, "
                         f"{len(fc['indicators'])} zero__ indicators, max Congress {fc['max_congress']}", ok=True))
    LEAK.append(dict(task=t, check=f"perturbation (Congress {pert['congress']}, threads 1)",
                     detail=f"days {pert['days']}, {pert['bills']} bills", ok=pert["ok"]))
    if REPS[t]:
        LEAK.append(dict(task=t, check="seed-0 reproducibility (<= 1e-6, same E*)",
                         detail=f"diff {REPS[t]['diff']:+.1e}, E* {REPS[t]['E_star_session']}/{REPS[t]['E_star_source']}",
                         ok=REPS[t]["ok"]))
report.show(pd.DataFrame(LEAK).set_index(["task", "check"]), "checks:")

# %% [markdown]
# ## 4. Recipe and label per task
# The recipe and its label are fixed from validation rows only. Test 117 numbers are attached afterwards, and a
# hash confirms that they changed nothing. `bias` is the expected upward bias of picking the best of two
# confirmed candidates (about sd_3seed / sqrt(pi)).

# %%
DECS = {t: CB.finalize(p, COMBS[t]) for t, p in PLANS.items()}
DECS = {t: CB.attach_test(DECS[t], PLANS[t], INP, COMBS[t]) for t in PLANS}
OUTS = CB.save(PLANS, DECS, REPS, COMBS, INP, cfg, OUT, timer)
report.show(CB.summary_table(PLANS, DECS), "round-2 recipe vs reference (val 116 decides; test 117 reported only):")
for t, d in DECS.items():
    print(f"{t}: {d['model']} ({d['slug']}) beats the reference by {d['gain_val116_vs_ref']:+.4f} on validation "
          f"(D_TOL {config.D_TOL[t]}), 115 passed {d['passed_115']}: {d['label'].upper()}")
    for r in d["reasons"]:
        print(f"    - {r}")
if OUTS["results"] is not None:
    df = pd.read_csv(OUTS["results"])
    assert not (df.fold >= 118).any() and not ((df.role == "test") & (df.fold != 117)).any(), "a scored row uses Congress 118"
print("recommendation: before any write-up of a round-2 win, confirm on rolling folds "
      "(validate 115 / test 116, and validate 114 / test 115).")
report.show(timer.table(), "\ntiming:")
print(f"saved {OUTS['recipe']}, {OUTS['meta']}" + (f", {OUTS['results']}" if OUTS["results"] else " (no results.csv: nothing retrained)"))
