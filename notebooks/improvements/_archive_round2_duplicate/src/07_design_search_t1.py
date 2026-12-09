# %% [markdown]
# # 07 Design search for cosponsor prediction (t1): GraphGym controlled random search, confirmed on fresh seeds
#
# **Expected runtime: about 107 minutes at 8 threads (hard limit 120 minutes).** Equivalence tests and FoldData
# about 8 minutes, LineageGym screening 22 runs x about 85 s (31 min), GymHGNN base-0 completion 4 runs x about
# 250 s plus its consensus (about 18 min), confirmation on validation 116 (about 21 min), the 115 check (about 15 min)
# and the final refit + test (about 13 min). Run headless from the repo root, alone on the machine:
# `uv run --no-project --python 3.11 --with pandas==3.1.0 --with numpy==2.4.6 --with scipy==1.17.1 --with pyarrow==26.0.1 --with torch --with torch_geometric --with scikit-learn python tools/improvements/run_notebook.py notebooks/improvements/07_design_search_t1.ipynb --timeout-min 130`.
# Every fit is appended to a log under `results/design_search_t1/` and skipped on a re-run, so a timeout loses at
# most one fit. Follow progress with `tail -f notebooks/improvements/results/design_search_t1/progress.log` (the
# runner stores cell output only when a cell ends).
#
# **Idea (GraphGym, You, Ying & Leskovec, NeurIPS 2020; CS224W lecture 19).** A GNN is a point in a design space:
# intra-layer (normalisation, dropout, activation, aggregation), inter-layer (depth, pre / post-process layers,
# skip connections) and learning settings. GraphGym explores it with a *controlled random search*: draw random base
# designs, change one dimension at a time with the rest held at the base value, rank the values inside each
# (base, dimension) group, and look at the rank distribution per value. Its findings: batch norm helps, dropout 0 is
# often best because GNNs underfit, PReLU and sum aggregation win on average, skip connections help, and depth
# depends on the task. Our earlier tuning never tried batch norm, dropout 0, PReLU / swish, sum / max aggregation,
# pre / post layers or skip-cat.
#
# **Families.**
# - **LG = LineageGym**, new: the round-1 winner lineage_g3 (G3 LightGCN-feat + lineage memory) whose per-type
#   mix-MLP gets the GraphGym knobs conn {concat, mean, last} (how the diffused hops are combined), post {1, 2, 3}
#   (mix-MLP depth), norm {none, layer, batch}, act {relu, prelu, swish} and dropout {0, 0.2, 0.5}. K = 2, lr and the
#   TrainConfig stay at the incumbent's. Base 0 is the incumbent itself; base 1 is drawn with numpy seed 2701.
#   Parameter budgets are not matched (unlike GraphGym); every run records its parameter ratio to lineage_g3 and
#   runs above 1.5x are flagged.
# - **GH = the pilot GymHGNN** (G1 HeteroSAGE along 9 GraphGym dimensions, width matched to the FROZEN HeteroSAGE
#   budget, lr in the space, plus the a-priori lineage-count channel). Its 16 pilot runs around one random base are
#   reused after a code check, and the two missing groups (connectivity, lr) are completed here. Its rank table is one
#   controlled sweep around a single base and is labelled as such.
#
# **Hypothesis.** At least one design beats the reference lineage_g3 (val 116 0.4131 +- 0.0011) by more than
# D_TOL = 0.005 Recall@20 on fresh seeds and passes the 115 check. The pilot's best single screened run (GymHGNN
# with sum aggregation, 0.423) is the obvious lead.
#
# **Protocol.** Fold 117. Screening: seed 100 (outside the reported seeds), fit 109-115, early stopping on 116
# (patience 3), validation only. Confirmation: seeds 0, 1, 2, full TrainConfig, validation 116. 115 check: the pick
# and the reference, seeds 0-2, fit 109-114, early stopping on 115. Final: refit 109-116 at the same-seed E*, test 117,
# reported only. Congress 118 is never built, 119 never loaded, 108 is history only. Task 1 is cosponsor prediction at
# t0 = 0 under "+stream", headline Recall@20 (also Recall@10, NDCG@20).
#
# **Selection rule (fixed before any run).** Screening values only rank designs inside a family, form candidates and
# apply the futility gate; they are never results. Gate: a family is confirmed only if its best screened value is
# above reference + D_TOL / 2 (0.4156); the top-screened family is always confirmed. C1 = best screened
# non-incumbent design; C2 = the consensus (per dimension the best mean-rank value, starting from the best base) if it
# differs from C1, else the second-best screened design. Pick = the higher 3-seed validation-116 mean. Adopted iff
# pick - reference > D_TOL on validation 116 AND passed_115 (mean gain on 115 > 0 and at least 2 of 3 seeds above
# the reference's 115 mean). There is no fallback to the other candidate, so 115 never selects. Test 117 is reported
# and never changes a label. Guards: GH completion only if it starts before 45 min, no new screening after 55 min
# (consensus screening until 62 min), C1 only if confirmation starts after 70 min, never skip the 115 check or the
# final refit.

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
import improvements.lineage_memory as LM

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

# %%
THREADS = 8
QUICK = False                      # True = 2-epoch Senate-only smoke test (writes to results/design_search_t1/quick/)
TASK = "t1"
GH_COMPLETION_GATE_MIN = 45        # guard 1: GH base-0 completion only if it starts before this
SCREEN_STOP_MIN = 55               # guard 2: no new LG screening run after this
CONSENSUS_STOP_MIN = 62            # consensus screening (1 run per family) only before this
C1_ONLY_AFTER_MIN = 70             # guard 3: confirmation starting later confirms C1 only

cfg = config.RunConfig(mode="simple", tasks=(TASK,), seeds=DS.CONFIRM_SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
cfg = dataclasses.replace(cfg, mode="simple", tasks=(TASK,))
assert not cfg.locked_118, "Congress 118 is locked"
train.set_threads(cfg.threads)
corpus = data.load_corpus(cfg)
REG = DS.register(models, config)
SESS = DS.Session(TASK, corpus, cfg)
SESS.t_start = T_START             # guards count from the top of the notebook
print(f"fold {DS.FOLD} | task {TASK} (+stream, t0 = 0) | screening seed {DS.SCREEN_SEED} | confirmation seeds "
      f"{DS.CONFIRM_SEEDS} | threads {cfg.threads} | out {SESS.out}" + (" | QUICK" if cfg.quick else ""))
report.show(REG.set_index("name"))

# %% [markdown]
# ## 1. Pilot code check and the adoption reference
# `graphgym_design.py` was rewritten at 23:27, after the last pilot run. The pilot-time bytecode was saved before
# any later import could overwrite it, so every code object on the GymHGNN model and training path is compared with
# the current source here (plus the dependency files by sha1). If anything on that path changed, the pilot runs are
# stale and GH is dropped from this notebook. The pilot never scored a test Congress (checked). The reference is
# computed now: the best validation-116 mean among the learned baselines and the improvements adopted in round 1.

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
      f"{SESS.ref['val116'][1]:.4f} | best learned baseline {SESS.ref['best_baseline']['model']} "
      f"{SESS.ref['best_baseline']['val116'][0]:.4f} | gate threshold {SESS.ref['val116'][0] + DS.D_TOL[TASK] / 2:.4f}")

# %% [markdown]
# ## 2. Equivalence tests (blocking)
# Synthetic unit checks first (seconds): GymRGCN defaults equal R-GCN, LightGym / LineageGym with the incumbent knobs
# equal G3 / lineage_g3, every knob value runs forward and backward, a 1-row BatchNorm training batch does not crash,
# and eval-mode scores of a bill do not depend on other target bills. Then on the real validation data: with the same
# seed the gym class and its incumbent have identical parameters, and a 1-epoch fit gives the same first-epoch loss
# and validation Recall@20 (within 1e-6). Any mismatch raises before screening starts.

# %%
with SESS.phase("equivalence"):
    print("unit checks:", DS.unit_checks())
    EQ = DS.equivalence_tests(SESS, ("LG", "G3"))
report.show(EQ[["pair", "params_ref", "params_gym", "state_values", "loss_ref", "loss_gym", "d_loss", "val_ref",
                "val_gym", "d_val", "seconds"]])
features.assert_allowed(list(REG.name) + list(LM.LIN_PATH_NAMES) + list(LM.LIN_EDGE_ATTRS)
                        + [f.name for f in dataclasses.fields(DS.LineageGymConfig)])
print("allowlist ok | FoldData val:", DS.guard_fold_data(SESS.data("val"), DS.SUP_VAL, DS.VAL))

# %% [markdown]
# ## 3. Screening plans and pilot reuse
# LG: base 0 = the incumbent, base 1 drawn from numpy seed 2701 (duplicates redrawn); each base runs the base plus
# every other value of one dimension (11 runs per base, base-major order). GH: the pilot's base 0 with its 20 runs. A
# pilot run is reused only if the code path is unchanged and its stored `sig` equals `graphgym_design.run_sig`
# recomputed now. Reused runs are copied into this notebook's `screening_runs.jsonl` with source "pilot".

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
# ## 4. LG screening (seed 100, validation 116 only)
# One line per run: [i/N] family base dimension=value, validation Recall@20 of the restored best epoch, E* / epochs
# run, wall time, elapsed and ETA. No new run starts after 55 minutes; incomplete groups are left out of the ranks.

# %%
with SESS.phase("screen_LG"):
    LG_STATUS = DS.run_screening(SESS, "LG", SESS.plans["LG"]["specs"], stop_min=SCREEN_STOP_MIN)
print(LG_STATUS.status.value_counts().to_dict())

# %% [markdown]
# ## 5. GH: completing the pilot's base 0
# The pilot stopped before the connectivity group (stack, skip-cat) and the lr group (1e-3, 3e-3) of t1 base 0. These
# 4 runs (about 250 s each with max aggregation) use `graphgym_design.screen_run` unchanged, so they share the reused
# runs' TrainConfig (patience 4) and are comparable inside their groups. They start only before 45 minutes.

# %%
with SESS.phase("screen_GH"):
    GH_TODO = DS.gh_completion_specs(SESS)
    print(f"GH base-0 runs to complete: {[s['run_id'] for s in GH_TODO]}")
    GH_STATUS = DS.run_screening(SESS, "GH", GH_TODO, start_gate_min=GH_COMPLETION_GATE_MIN, label="base-0 completion")

# %% [markdown]
# ## 6. Rank tables (descriptive)
# Inside each complete (family, base, dimension) group the values are ranked by validation Recall@20 (1 = best); a
# value within 0.0025 (D_TOL / 2, about one single-seed sd) of its block leader shares the better rank. Per value:
# n = number of groups (= bases), mean rank, share of rank 1, rank histogram, mean change vs the base value, and the
# parameter ratio vs the incumbent (flag above 1.5x). LG rests on 2 bases and GH on one controlled sweep, so these
# tables describe, they do not decide. The pooled table covers only norm, act and dropout, which mean the same thing in
# both families (LG "mean" is a hop average and LG "post" the mix-MLP depth, so conn and post are not pooled).

# %%
RANKS = DS.rank_table(SESS)
POOLED = DS.pooled_table(SESS)
report.show(RANKS.drop(columns=["n_bases"]), "Rank table per family (descriptive; n = bases)")
report.show(POOLED, "\nPooled over LG and GH: norm, act, dropout only (dropout by level)")

# %% [markdown]
# ## 7. Consensus designs
# From the best-screened base, each dimension takes its best mean-rank value (ties keep the base value). A consensus
# design that was not screened is screened once (seed 100) and recorded as screening.

# %%
CONS = {}
with SESS.phase("consensus"):
    for fam in SESS.families():
        CONS[fam] = DS.screen_consensus(SESS, fam, stop_min=CONSENSUS_STOP_MIN)
report.show(pd.DataFrame([dict(family=f, consensus=c["design_str"], from_base=c["best_base"], screened=c["screened"],
                               screen_val=c["screen_val"]) for f, c in CONS.items()]))
SCREEN = DS.screening_table(SESS)
report.show(SCREEN[["family", "base", "dim", "value", "config", "source", "val", "best_epoch", "epochs_run",
                    "hit_max_epochs", "wall_s", "param_ratio", "status"]].head(15),
            "\nTop screened runs (seed 100; screening values are not results)")

# %% [markdown]
# ## 8. Futility gate and candidates
# The candidates and the list of designs to confirm are frozen to `candidates.json` before the first confirmation fit;
# a resumed session reuses that file.

# %%
DOC = DS.select_candidates(SESS, C1_ONLY_AFTER_MIN)
report.show(DS.candidates_table(DOC))
print(f"threshold {DOC['threshold']:.4f} | top-screened family {DOC['top_family']} | C1 only: {DOC['c1_only']}")

# %% [markdown]
# ## 9. Confirmation on validation 116 (seeds 0, 1, 2, full TrainConfig)
# The pick of each confirmed family is the candidate with the higher 3-seed mean. These fits are the reported
# validation rows. Fresh seeds remove the screening winner's curse; choosing the better of two candidates leaves an
# expected upward bias of about sd_3seed / sqrt(pi), which `selection.json` records next to every delta.

# %%
with SESS.phase("confirm116"):
    CONF = DS.run_confirmation(SESS, DOC)
report.show(CONF[CONF.stage == "confirm116"][["family", "cand", "config", "seed", "value", "best_epoch", "epochs_run",
                                              "wall_s", "n_params", "status"]])

# %% [markdown]
# ## 10. The 115 check (pass / fail only)
# The pick of each confirmed family and the reference (lineage_g3, a-priori config) each get seeds 0-2 fitted on
# 109-114 with early stopping on 115, scored the same way. The reference fits are shared across families.

# %%
with SESS.phase("check115"):
    C115 = DS.run_check115(SESS, DOC)
report.show(C115[C115.stage.isin(["ref115", "check115"])][["stage", "family", "cand", "config", "seed", "value",
                                                            "best_epoch", "wall_s", "status"]])

# %% [markdown]
# ## 11. Final refit 109-116 and test 117 (reported only)
# Each family pick is refit on 109-116 for exactly its same-seed confirmation E* epochs on the max_epochs schedule
# horizon (as `train.run_model` does) and scored once on 117.

# %%
with SESS.phase("refit117"):
    FIN = DS.run_final(SESS, DOC)
report.show(FIN[FIN.stage == "refit117"][["family", "cand", "config", "seed", "value", "best_epoch", "wall_s", "n_eval",
                                          "status"]])

# %% [markdown]
# ## 12. Leak and consistency checks
# The perturbation test runs on the seed-0 refit model of every final pick (threads = 1, Congress 117): every
# Congress-117 event after a cutoff day moves 1000 days, and the scores of the bills with that cutoff must not change.
# Every graph used passes `lineage_check`, every FoldData stops at Congress 117, and the evaluation populations match
# the cached baselines (asserted inside every fit).

# %%
with SESS.phase("checks"):
    PERT = DS.perturbation_checks(SESS, DOC)
    LIN = []
    for kind, d in SESS._data.items():
        DS.guard_fold_data(d, d.fit_congresses, d.congresses[-1])
        key = LM.lineage_context(corpus, max(d.fit_congresses))
        for k in sorted(d.graphs):
            LM.get_lineage(d.graphs[k], key)
            LIN.append(dict(fold_data=kind, **LM.lineage_check(d.graphs[k])))
report.show(PERT)
print(f"lineage_check passed on {len(LIN)} graphs | FoldData max Congress "
      f"{max(max(d.congresses) for d in SESS._data.values())} (<= 117)")

# %% [markdown]
# ## 13. Selection and save
# The decision uses validation rows only (116 and 115). Test 117 is added afterwards as reported numbers. `results.csv`
# has the baseline row format: fold 117 validation (109-115) and test (109-116) rows of the final picks, and fold 116
# validation rows (109-114) of every 115 fit, including `lineage_g3_ref115`.

# %%
SEL = DS.selection(SESS, DOC)
PATHS = DS.write_outputs(SESS, DOC, SEL, extra=dict(
    pilot_check=CHECK, pilot_validation_only=PILOT_VAL_ONLY, equivalence=EQ.to_dict("records"),
    perturbation=PERT.to_dict("records"), consensus={f: {k: v for k, v in c.items() if k != "base"} for f, c in CONS.items()},
    guards=dict(gh_completion_gate_min=GH_COMPLETION_GATE_MIN, screen_stop_min=SCREEN_STOP_MIN,
                consensus_stop_min=CONSENSUS_STOP_MIN, c1_only_after_min=C1_ONLY_AFTER_MIN)))
DF = pd.read_csv(PATHS["results"])
assert DF.empty or (DF.fold <= 117).all(), "a scored row uses a Congress above 117"
assert not DF.sup.astype(str).str.contains("118").any() and 118 not in set(DF.fold)
report.show(DS.selection_table(SEL), "Selection (validation decides)")
report.show(DS.results_summary(DF[DF.metric.isin(["Recall@20", "Recall@10", "NDCG@20"])]), "\nresults.csv, seed means")
for line in DS.verdict_lines(SEL):
    print(line)
report.show(pd.DataFrame({"seconds": SESS.timings}).assign(minutes=lambda d: (d.seconds / 60).round(1)))
print(f"saved {PATHS['results']} and {PATHS['selection']} | session {SESS.elapsed_min():.1f} min")
