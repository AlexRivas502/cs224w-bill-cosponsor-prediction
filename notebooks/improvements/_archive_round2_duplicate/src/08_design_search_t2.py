# %% [markdown]
# # 08 Design search for bill advancement (t2): GraphGym controlled random search, confirmed on fresh seeds
#
# **Expected runtime: about 70 minutes at 8 threads (hard limit 100 minutes).** Equivalence tests and FoldData about
# 5 minutes, LightGym screening 33 runs x about 38 s (21 min), GymRGCN screening 30 runs (about 25 min; max
# aggregation is about 3x slower), confirmation on validation 116 (about 9 min), the 115 check (about 6 min) and the
# final refit + test (about 5 min). If the GymHGNN gate opens, add about 30 minutes. Run headless from the repo root,
# alone on the machine:
# `uv run --no-project --python 3.11 --with pandas==3.1.0 --with numpy==2.4.6 --with scipy==1.17.1 --with pyarrow==26.0.1 --with torch --with torch_geometric --with scikit-learn python tools/improvements/run_notebook.py notebooks/improvements/08_design_search_t2.ipynb --timeout-min 110`.
# Every fit is appended to a log under `results/design_search_t2/` and skipped on a re-run. Follow progress with
# `tail -f notebooks/improvements/results/design_search_t2/progress.log`.
#
# **Idea (GraphGym, You, Ying & Leskovec, NeurIPS 2020; CS224W lecture 19).** The same controlled random search as
# notebook 07 (draw random base designs, change one dimension at a time, rank the values inside each group), here for
# bill advancement, a feature-driven task: GraphGym found that feature-driven and structure-driven tasks prefer
# different designs, so the t2 search is separate.
#
# **Families.**
# - **G3 = LightGym**, new: G3 LightGCN-feat whose per-type mix-MLP gets conn {concat, mean, last}, post {1, 2, 3},
#   norm {none, layer, batch}, act {relu, prelu, swish} and dropout {0, 0.2, 0.5}. Base 0 = FROZEN G3 (concat, 2,
#   none, relu, dropout 0.5), bases 1-2 from numpy seed 2801. lr and the TrainConfig stay at FROZEN.
# - **RG = GymRGCN**, new: R-GCN with aggregation {mean, sum, max}, layers {1, 2, 3}, num_bases {2, 4, 8}, norm,
#   act, dropout and connectivity {stack, skip-sum, skip-cat}. Base 0 = FROZEN R-GCN (mean, 2 layers, 4 bases,
#   layer norm, relu, 0.2, skip-sum), base 1 from numpy seed 2802 (its aggregation drawn from mean / sum).
# - **GH = the pilot GymHGNN**: its 20 complete seed-100 runs around one random base are reused after the same code
#   check as 07. No new GH screening. Its best pilot run (0.8051) is below the gate (0.8093), so GH is expected to stop
#   there; the gate is computed at run time.
# Parameter budgets are matched for GH only; G3 and RG record their parameter ratio to the incumbent (flag above 1.5x).
#
# **Hypothesis.** A design of R-GCN or G3 that our tuning never tried (sum / max aggregation, batch norm, skip-cat,
# PReLU, dropout 0) beats R-GCN (val 116 0.8043 +- 0.0075) by more than D_TOL = 0.01 AUROC on fresh seeds and passes
# the 115 check. Caveat stated up front: a single-seed t2 AUROC has an sd of about 0.005-0.0075, as large as most
# design effects, so the screening ranks are descriptive and the decision rests on confirmation and the 115 check.
#
# **Protocol.** Fold 117, Task 2 "plain" (information at introduction, policy area hidden, baseline x_b unchanged),
# headline AUROC (also AP, AP lift, Recall@20/100/500). Screening: seed 100, fit 109-115, early stopping on 116
# (patience 4), validation only. Confirmation: seeds 0, 1, 2, full TrainConfig (30 epochs, patience 6). 115 check:
# the pick and R-GCN, seeds 0-2, fit 109-114, early stopping on 115. Final: refit 109-116 at the same-seed E*, test
# 117, reported only. Congress 118 is never built, 119 never loaded, 108 is history only.
#
# **Selection rule (identical to 07).** Gate: best screened > reference + D_TOL / 2 (0.8093), top-screened family
# always confirmed. C1 = best screened non-incumbent design; C2 = the consensus if it differs, else the second-best
# screened design. Pick = higher 3-seed validation-116 mean. Adopted iff pick - R-GCN > 0.01 on validation 116 AND
# passed_115 (mean gain > 0 and at least 2 of 3 seeds above R-GCN's 115 mean). No fallback; test never changes a label.
# Guards: no new screening after 55 minutes, C1 only if confirmation starts after 65 minutes, never skip the 115 check
# or the final refit. Note: the FROZEN G3 and R-GCN entries were chosen on 114-116, so the 115 guard is not fully
# independent for t2 (recorded in selection.json).

# %%
import dataclasses
import sys
import time
from pathlib import Path

import pandas as pd
import torch

T_START = time.time()
for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:     # make `import baselines` work from any folder
    if (_p / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p)); break
    if (_p / "notebooks" / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p / "notebooks")); break

from baselines import checks, config, data, features, models, report, train
import improvements.design_space as DS

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

# %%
THREADS = 8
QUICK = False                      # True = 2-epoch Senate-only smoke test (writes to results/design_search_t2/quick/)
TASK = "t2"
SCREEN_STOP_MIN = 55               # no new screening run after this
CONSENSUS_STOP_MIN = 58            # consensus screening (1 run per new family) only before this
C1_ONLY_AFTER_MIN = 65             # confirmation starting later confirms C1 only

cfg = config.RunConfig(mode="simple", tasks=(TASK,), seeds=DS.CONFIRM_SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
cfg = dataclasses.replace(cfg, mode="simple", tasks=(TASK,))
assert not cfg.locked_118, "Congress 118 is locked"
train.set_threads(cfg.threads)
corpus = data.load_corpus(cfg)
REG = DS.register(models, config)
SESS = DS.Session(TASK, corpus, cfg)
SESS.t_start = T_START             # guards count from the top of the notebook
print(f"fold {DS.FOLD} | task {TASK} (plain) | screening seed {DS.SCREEN_SEED} | confirmation seeds {DS.CONFIRM_SEEDS} | "
      f"threads {cfg.threads} | out {SESS.out}" + (" | QUICK" if cfg.quick else ""))
report.show(REG.set_index("name"))

# %% [markdown]
# ## 1. Pilot code check and the adoption reference
# The same check as 07: every code object on the GymHGNN model / training path is compared with the pilot-time
# bytecode; if anything changed, GH is dropped. The reference is computed now (expected: G2 R-GCN).

# %%
CHECK = DS.pilot_forward_check()
report.show(pd.DataFrame([dict(status=CHECK["status"], method=CHECK["method"], changed_code=len(CHECK["changed_code"]),
                               module_changes=", ".join(CHECK["module_changes"]) or "-",
                               deps_changed=", ".join(CHECK["deps_changed"]) or "-")]))
PILOT_VAL_ONLY = DS.verify_pilot_validation_only()
print("pilot runs are validation-only:", PILOT_VAL_ONLY)
SESS.ref = DS.reference(TASK)
report.show(DS.reference_table(SESS.ref), "\nAdoption reference (validation 116, 3 seeds; test is not used)")
print(f"reference {SESS.ref['model']} ({SESS.ref['slug']}): val116 {SESS.ref['val116'][0]:.4f} +- "
      f"{SESS.ref['val116'][1]:.4f} | gate threshold {SESS.ref['val116'][0] + DS.D_TOL[TASK] / 2:.4f}")

# %% [markdown]
# ## 2. Equivalence tests (blocking) and the Task 2 plain checks
# Synthetic unit checks, then on the real validation data: LightGym with the FROZEN G3 knobs vs G3, and GymRGCN with
# its defaults vs FROZEN R-GCN: identical parameters for the same seed, and the same first-epoch loss and validation
# AUROC (within 1e-6) on a 1-epoch fit. Then `checks.check_t2_plain` on the 116 and 117 graphs (no target-bill
# source, history from W_k only) and no policy column in x_b.

# %%
with SESS.phase("equivalence"):
    print("unit checks:", DS.unit_checks())
    EQ = DS.equivalence_tests(SESS, ("G3", "RG"))
report.show(EQ[["pair", "params_ref", "params_gym", "state_values", "loss_ref", "loss_gym", "d_loss", "val_ref",
                "val_gym", "d_val", "seconds"]])
features.assert_allowed(list(REG.name) + [f.name for f in dataclasses.fields(DS.LightGymConfig)]
                        + [f.name for f in dataclasses.fields(DS.GymRGCNConfig)])
with SESS.phase("t2_plain_checks"):
    PLAIN = DS.t2_plain_checks(SESS)
report.show(PLAIN)

# %% [markdown]
# ## 3. Screening plans and pilot reuse
# G3: 3 bases x 11 runs; RG: 2 bases x 15 runs (base-major order). GH: the pilot's base 0, 20 runs, reused only if
# the code path is unchanged and each stored `sig` equals `graphgym_design.run_sig` recomputed now.

# %%
with SESS.phase("plans"):
    for fam in DS.TASK_FAMILIES[TASK]:
        DS.screen_plan(SESS, fam)
    PROV = DS.ingest_pilot(SESS, CHECK)
report.show(DS.plan_table(SESS))
report.show(PROV.groupby("status").size().to_frame("GH pilot runs"))
if SESS.dropped:
    print("dropped:", SESS.dropped)

# %% [markdown]
# ## 4. Screening (seed 100, validation 116 only)
# G3 first (cheap), then RG. One line per run. No new run starts after 55 minutes; incomplete groups are left out of
# the ranks.

# %%
with SESS.phase("screen_G3"):
    G3_STATUS = DS.run_screening(SESS, "G3", SESS.plans["G3"]["specs"], stop_min=SCREEN_STOP_MIN)
with SESS.phase("screen_RG"):
    RG_STATUS = DS.run_screening(SESS, "RG", SESS.plans["RG"]["specs"], stop_min=SCREEN_STOP_MIN)
print("G3:", G3_STATUS.status.value_counts().to_dict(), "| RG:", RG_STATUS.status.value_counts().to_dict())

# %% [markdown]
# ## 5. Rank tables (descriptive)
# Ranks inside each complete (family, base, dimension) group by validation AUROC (1 = best); a value within 0.005 of
# its block leader shares the better rank. n = number of bases (G3 3, RG 2, GH one controlled sweep). A single-seed
# AUROC moves by 0.005-0.0075 between seeds, as much as most design effects, so these tables describe and do not
# decide. The pooled table covers norm, act and dropout only.

# %%
RANKS = DS.rank_table(SESS)
POOLED = DS.pooled_table(SESS)
report.show(RANKS.drop(columns=["n_bases"]), "Rank table per family (descriptive; n = bases)")
report.show(POOLED, "\nPooled over G3, RG and GH: norm, act, dropout only (dropout by level)")

# %% [markdown]
# ## 6. Consensus designs
# From the best-screened base, each dimension takes its best mean-rank value (ties keep the base value). An unscreened
# G3 / RG consensus is screened once (seed 100). The GH consensus is computed but not screened (no new GH runs).

# %%
CONS = {}
with SESS.phase("consensus"):
    for fam in SESS.families():
        CONS[fam] = DS.screen_consensus(SESS, fam, stop_min=CONSENSUS_STOP_MIN, screen=(fam != "GH"))
report.show(pd.DataFrame([dict(family=f, consensus=c["design_str"], from_base=c["best_base"], screened=c["screened"],
                               screen_val=c["screen_val"]) for f, c in CONS.items()]))
SCREEN = DS.screening_table(SESS)
report.show(SCREEN[["family", "base", "dim", "value", "config", "source", "val", "best_epoch", "epochs_run",
                    "hit_max_epochs", "wall_s", "param_ratio", "status"]].head(15),
            "\nTop screened runs (seed 100; screening values are not results)")

# %% [markdown]
# ## 7. Futility gate and candidates (frozen to candidates.json before the first confirmation fit)

# %%
DOC = DS.select_candidates(SESS, C1_ONLY_AFTER_MIN)
report.show(DS.candidates_table(DOC))
print(f"threshold {DOC['threshold']:.4f} | top-screened family {DOC['top_family']} | C1 only: {DOC['c1_only']}")

# %% [markdown]
# ## 8. Confirmation on validation 116 (seeds 0, 1, 2, full TrainConfig)
# The pick of each confirmed family is the candidate with the higher 3-seed mean; these fits are the reported
# validation rows (n_eval 11866 asserted). The expected max-of-two bias, sd_3seed / sqrt(pi), is recorded in
# `selection.json` next to every delta.

# %%
with SESS.phase("confirm116"):
    CONF = DS.run_confirmation(SESS, DOC)
report.show(CONF[CONF.stage == "confirm116"][["family", "cand", "config", "seed", "value", "best_epoch", "epochs_run",
                                              "wall_s", "n_params", "status"]])

# %% [markdown]
# ## 9. The 115 check (pass / fail only)
# Each pick and FROZEN R-GCN get seeds 0-2 fitted on 109-114 with early stopping on 115; the R-GCN fits are shared.

# %%
with SESS.phase("check115"):
    C115 = DS.run_check115(SESS, DOC)
report.show(C115[C115.stage.isin(["ref115", "check115"])][["stage", "family", "cand", "config", "seed", "value",
                                                            "best_epoch", "wall_s", "status"]])

# %% [markdown]
# ## 10. Final refit 109-116 and test 117 (reported only)

# %%
with SESS.phase("refit117"):
    FIN = DS.run_final(SESS, DOC)
report.show(FIN[FIN.stage == "refit117"][["family", "cand", "config", "seed", "value", "best_epoch", "wall_s", "n_eval",
                                          "status"]])

# %% [markdown]
# ## 11. Leak and consistency checks
# The perturbation test on the seed-0 refit model of every final pick (threads = 1, Congress 117): Congress-117 events
# after a cutoff day move 1000 days and the scores of the bills with that cutoff must not change (cut days and bills
# come from the Task 1 blocks of 117, as in the baseline test). Every FoldData stops at Congress 117.

# %%
with SESS.phase("checks"):
    PERT = DS.perturbation_checks(SESS, DOC)
    for kind, d in SESS._data.items():
        DS.guard_fold_data(d, d.fit_congresses, d.congresses[-1])
report.show(PERT)
print(f"FoldData max Congress {max(max(d.congresses) for d in SESS._data.values())} (<= 117)")

# %% [markdown]
# ## 12. Selection and save
# The decision uses validation rows only (116 and 115); test 117 is added afterwards as reported numbers.
# `results.csv`: fold 117 validation (109-115) and test (109-116) rows of the final picks, fold 116 validation rows
# (109-114) of every 115 fit, including `rgcn_ref115`. Secondary metrics come from `t2_result` on the baselines' bills.

# %%
SEL = DS.selection(SESS, DOC)
PATHS = DS.write_outputs(SESS, DOC, SEL, extra=dict(
    pilot_check=CHECK, pilot_validation_only=PILOT_VAL_ONLY, equivalence=EQ.to_dict("records"),
    t2_plain_checks=PLAIN.to_dict("records"), perturbation=PERT.to_dict("records"),
    consensus={f: {k: v for k, v in c.items() if k != "base"} for f, c in CONS.items()},
    guards=dict(screen_stop_min=SCREEN_STOP_MIN, consensus_stop_min=CONSENSUS_STOP_MIN, c1_only_after_min=C1_ONLY_AFTER_MIN)))
DF = pd.read_csv(PATHS["results"])
assert DF.empty or (DF.fold <= 117).all(), "a scored row uses a Congress above 117"
assert not DF.sup.astype(str).str.contains("118").any() and 118 not in set(DF.fold)
report.show(DS.selection_table(SEL), "Selection (validation decides)")
report.show(DS.results_summary(DF), "\nresults.csv, seed means (AUROC, AP, AP_lift, Recall@20/100/500)")
for line in DS.verdict_lines(SEL):
    print(line)
report.show(pd.DataFrame({"seconds": SESS.timings}).assign(minutes=lambda d: (d.seconds / 60).round(1)))
print(f"saved {PATHS['results']} and {PATHS['selection']} | session {SESS.elapsed_min():.1f} min")
