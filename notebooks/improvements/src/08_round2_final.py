# %% [markdown]
# # 08 Round-2 confirmation, factorial combination, single test pass and leaderboard
#
# **Expected runtime: about 170-190 minutes with 8 threads (cap 200 minutes).** Phase 1 (validation only) takes
# about 95 minutes: the new t1 cells take about 75-120 s per seed, t2 cells about 40-75 s, plus the fold-116
# duplicates and t2 seeds 3-4. Phase 2 (refit and test) takes about 45-50 minutes. The six FoldData builds take
# about 20 minutes, the tables about 5 minutes, and the baseline test suite a few minutes. The notebook is
# resumable: every finished (cell, fold, role, seed) is appended to `results/round2_final/runs.jsonl` with its
# per-bill scores in `scores/`, and a re-run skips it. The validation runs of notebook 06 (fold 117, seeds 0-2)
# are copied in after their config hashes are checked, so they are not trained again. Run notebooks 06 and 07 to
# the end first.
#
# **What this notebook decides.** Round 2 tested two lecture ideas. Idea 1 is the GraphGym design space
# (lecture 19, notebook 07): a controlled random search over 9 design dimensions of a generalised heterogeneous
# GNN at HeteroSAGE's parameter budget. Idea 2 is the rank map (lecture 16, notebook 06): an empirical-CDF map of
# numeric node and pair features to a standard normal, fitted on the supervision Congresses only. Here each task
# gets exactly 5 pre-declared adoptable candidates, written to `candidates.json` before any run:
# - the rank map on the reference (t1 `lineage_g3__rm`, t2 `rgcn__rm`);
# - the GraphGym control `gym_ref`;
# - the consensus design F1 and the best screened design F2 (both chosen by 07's pre-registered rule);
# - the combination F1 + rank map, fixed in advance and not picked after seeing any number.
#
# PairMLP, G3 and TabLogReg on rank-mapped features are run as descriptive rows; they cannot be adopted. The
# references are rerun in this session: lineage_g3 for cosponsor prediction (t1, the round-1 winner) and R-GCN
# for bill advancement (t2, the best baseline by validation).
#
# **Protocol.**
# 1. Only validation decides. The screen is val 116 (fold 117: fit 109-115, early stop on 116). The
#    confirmation guard is val 115 (fold 116: fit 109-114, early stop on 115). Every transform (rank map,
#    z-scores, phi moments, title TF-IDF / SVD, committee 'unk') is refitted on 109-114 for the guard, and every
#    FoldData is asserted to fit on its supervision Congresses only.
# 2. Seeds 0, 1, 2 for every cell. The t2 candidates and R-GCN also get seeds 3 and 4 on val 116, because the t2
#    seed sd (about 0.0075 AUROC) makes 3 seeds marginal against a 0.01 tolerance. 07 screened on seed 100 only,
#    so no number reported here comes from a seed that took part in selection. 06's rank map is one
#    pre-registered change, not a search, so its seed 0-2 runs count as confirmation runs.
# 3. Phase 2 starts only after `SELECTION.json` is written and its hash of the validation results is checked.
#    It refits on 109-116 for exactly the seed's fold-117 E* and tests once on 117. Test numbers are printed for
#    every pre-declared cell and enter no rule.
# 4. Congress 118 is never loaded (locked_118 is False, and every FoldData is asserted to stop at 117); 119 is
#    excluded. train.run_search / train._val_score are never called (for t2 they average 114-116 and would leak
#    val 115 into the selection).
#
# **Why val 115 is a fair guard, and what it cannot catch.** Neither 06 nor 07 ever compared configurations on
# Congress 115: both selected on 116 only. So val 115 is outside the selection. But 115's bills were
# supervision data while 07 screened its designs (fit 109-115). The guard therefore catches gains that are
# specific to fold 117 / Congress 116. It does not catch every form of overfitting to the data used during
# screening.
#
# **Selection rule (pre-registered).** d116 is the mean over seeds 0-2 of (candidate - in-session reference) on
# val 116, paired by seed on identical bills. d115 is the same difference on val 115.
# - **ADOPT** iff d116 > `config.D_TOL` (0.005 Recall@20, 0.01 AUROC) and d115 > 0. For t2, the 5-seed d116
#   must also stay above D_TOL.
# - **PROMISING** if only the val-116 rule holds. **NOT BETTER** otherwise. **FAILED** if a required run failed.
# - The project "real" flag (|diff| >= MDE 0.01 and every seed's sponsor-clustered paired CI excludes 0) is
#   reported as a second label.
# - The round-2 winner of a task is the ADOPT cell with the largest d116. Among cells within D_TOL of it, the one
#   with fewer parameters wins. If no cell is ADOPT, the reference stays.

# %%
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:     # make `import baselines` work from any folder
    if (_p / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p)); break
    if (_p / "notebooks" / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p / "notebooks")); break

from baselines import checks, config, data, features, models, report, train
import improvements.round2_final as R2
from improvements import leaderboard as LB

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

# %%
THREADS = 8
QUICK = False                     # True = 2-epoch Senate-only smoke run on seed 0 (reads 06 / 07 quick outputs,
                                  # writes to results/round2_final/quick/)
T_START = time.time()

cfg = config.RunConfig(mode="simple", tasks=("t1", "t2"), seeds=R2.SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
assert not cfg.locked_118, "Congress 118 is locked"
SEEDS, EXTRA = (R2.SEEDS, R2.EXTRA_T2_SEEDS) if not cfg.quick else ((0,), ())
train.set_threads(cfg.threads)
D = R2.dirs(cfg.quick)
OUT = D["out"]
OUT.mkdir(parents=True, exist_ok=True)
corpus = data.load_corpus(cfg)
print(f"val 116 (fold {R2.FOLD}) + guard val 115 (fold {R2.GUARD_FOLD}) | seeds {SEEDS} (+{EXTRA} for t2 candidates "
      f"and R-GCN) | threads {cfg.threads}" + (" | QUICK" if cfg.quick else "") + f" | output {OUT}")

# %% [markdown]
# ## 1. Inputs, leak checks of 06 and 07, model registration
# 08 relies on the leak checks of the two earlier notebooks: rank-map refit invariance, monotonicity, the
# allowlist and the perturbation test of the rank-mapped PairMLP (06), and the perturbation tests of gym_ref and
# F1 (07). They must exist and have passed. The new combination F1 + rank map gets its own perturbation test in
# phase 1. lineage_g3 and the GraphGym finalists are registered at runtime, as notebook 02 did; nothing in
# `baselines/` is edited.

# %%
CHECKS_IN = R2.verify_inputs(D, cfg.quick)
print(f"{len(CHECKS_IN)} leak checks from 06 and 07 found and passed")
FIN = R2.load_finalists(D["gg"])
CELLS = R2.declared_cells(FIN)
REG = R2.register_all(models, config, CELLS, D["gg"])
report.show(REG.set_index(["task", "cell"]), "registered FROZEN configs of the trained cells:")

# %% [markdown]
# ## 2. Pre-declared candidates (`candidates.json`, frozen before any run)
# Five adoptable candidates per task, plus the in-session reference and the descriptive rows. The file is written
# once. A re-run asserts that the declared set has not changed, so nothing can be added after seeing a number. If
# 07's F2 turned out identical to F1, F2 is listed as dropped and not run (the multiplicity stays 5).

# %%
CAND = R2.write_candidates(OUT / "candidates.json", CELLS, FIN, D["gg"])
report.show(R2.candidates_table(CAND), f"candidates.json (written {CAND['written']}):")

# %% [markdown]
# ## 3. Phase 1: validation only (val 116 and the guard val 115)
# Four normaliser contexts in a fixed order: z on fold 117, rank map on fold 117, z on fold 116, rank map on
# fold 116. Each context builds one FoldData and asserts its Congresses. The references run first. As soon as
# they are done, the reproduction rule compares them with the cached runs: a warning above 0.002 and a stop
# above 0.005 on any seed. One line per run: metric, E*, parameters and wall time; `[06]` marks a run copied from
# notebook 06.

# %%
STORE = R2.Store(OUT)
CACHED = R2.cached_frame()
P1_JOBS = R2.run_phase1(CELLS, cfg, corpus, STORE, D, CACHED, seeds=SEEDS, extra=EXTRA)
print(f"phase 1: {sum(STORE.ok(j) for j in P1_JOBS)} of {len(P1_JOBS)} validation runs ok, "
      f"{sum((STORE.get(j) or {}).get('status') == 'failed' for j in P1_JOBS)} failed")

# %% [markdown]
# ## 4. Like-with-like checks
# Every result of a (task, fold, role) must score exactly the in-session reference's bills, checked element by
# element. On fold 117, n_eval must also equal the cached reference's (t1 val 5391). The in-session references
# are compared with the cached runs seed by seed. The perturbation test of the combination cells F1 + rank map
# (val 116, one thread) must leave every score unchanged when post-cutoff events move.

# %%
REFS = [c for c in CELLS if c.role == "reference"]
report.show(R2.population_check(STORE, P1_JOBS, CELLS, CACHED, cfg.quick), "evaluation populations (phase 1):")
REPRO = R2.reproduction_table(STORE, REFS, CACHED, SEEDS, cfg.quick)
report.show(REPRO.set_index(["task", "reference", "seed"]), "\nin-session references vs cached validation runs:")
R2.check_reproduction(REPRO, cfg.quick)
CHK08 = json.loads((OUT / "checks_08.json").read_text())
report.show(pd.DataFrame(list(CHK08.values())), "\nperturbation test of the combination cells (threads 1):")
assert all(v["ok"] for v in CHK08.values())

# %% [markdown]
# ## 5. Decision on validation, then `SELECTION.json`
# The decision code receives only the validation rows and asserts that no test row is present. The paired
# sponsor-clustered bootstrap on val 116 gives the "real" flag. `SELECTION.json` records the decisions, the
# statistics, the winner and the sha256 of `val_runs.csv`. Once written it is never rewritten: a re-run checks
# that the validation results still hash to the same value.

# %%
R2.assert_phase1_complete(STORE, P1_JOBS)
VAL = R2.val_frame(STORE, P1_JOBS)
assert len(VAL) and (VAL.role == "val").all() and "test" not in set(VAL.role)
if (VAL.status == "failed").any():
    report.show(VAL[VAL.status == "failed"], "failed validation runs:")
PAIRED_VAL, _ = R2.paired_table(STORE, CELLS, corpus, units=(("val", R2.FOLD),), seeds=SEEDS)
SEL = R2.freeze_selection(OUT, VAL, R2.decide(VAL[VAL.role == "val"], CELLS, PAIRED_VAL, SEEDS, EXTRA))
report.show(R2.selection_table(SEL), f"decisions (SELECTION.json written {SEL['written']}; val sha256 "
                                     f"{SEL['val_results_sha256'][:12]}...):")
for t in ("t1", "t2"):
    td = SEL["tasks"][t]
    print(f"{t}: {td['n_candidates_run']} of {td['n_candidates']} candidates ran | winner: {td['winner_note']}")

# %% [markdown]
# ## 6. Phase 2: one refit and one test on 117 for every pre-declared cell
# This phase starts only after the selection gate passes: `SELECTION.json` exists, and the validation results
# recomputed from the run store hash to the recorded value. Each seed refits on 109-116 for exactly its fold-117
# E*, on a max_epochs schedule horizon (identical to `train.run_model`'s refit), under the cell's normaliser, and
# scores Congress 117 once. TabGBDT / TabLogReg on rank-mapped x_b are refitted on 109-116 the same way.

# %%
P2_JOBS = R2.run_phase2(CELLS, cfg, corpus, STORE, D, seeds=SEEDS, extra=EXTRA)
report.show(R2.population_check(STORE, P2_JOBS, CELLS, CACHED, cfg.quick), "evaluation populations (test 117):")
REPRO_T = R2.reproduction_table(STORE, REFS, CACHED, SEEDS, cfg.quick, role="test")
report.show(REPRO_T.set_index(["task", "reference", "seed"]),
            "\nin-session references vs cached TEST runs (descriptive; the stop rule applies to validation only):")

# %% [markdown]
# ## 7. Results, paired differences and saved files
# `results.csv` uses the baseline row format with config_set 'round2': fold 117 for val 116 and test 117, and
# fold 116 for val 115. `paired.csv` holds the sponsor-clustered paired differences of every cell against the
# in-session reference (and F1 + rank map against F1), per role, aggregated over seeds with the 'real' flag.

# %%
ALL = R2.results_of(STORE, P1_JOBS + P2_JOBS)
DF = R2.results_table(ALL, corpus)
assert not cfg.locked_118 and DF.fold.max() <= 117
PAIRED, PAIRED_SEED = R2.paired_table(STORE, CELLS, corpus, seeds=SEEDS)
COMPACT = R2.compact_table(DF, CELLS, SEL)
report.show(COMPACT, f"headline metric per cell (t1 Recall@20 +stream, t2 AUROC; mean +- sd over seeds {list(SEEDS)}):")
if len(PAIRED):
    report.show(PAIRED[["task", "role", "fold", "model", "vs", "diff_mean", "diff_sd", "ci_low_min", "ci_high_max",
                        "seeds", "real"]].set_index(["task", "role", "model", "vs"]),
                "\npaired differences ('real' = |mean| >= MDE 0.01 and every seed's CI excludes 0):")
META = dict(idea="08 round-2 final", fold=R2.FOLD, guard_fold=R2.GUARD_FOLD, seeds=list(SEEDS), extra_t2_seeds=list(EXTRA),
            quick=cfg.quick, threads=cfg.threads, d_tol=config.D_TOL, rule=R2.RULE, selection_file="SELECTION.json",
            selection_sha256=SEL["val_results_sha256"], winners={t: SEL["tasks"][t]["winner"] for t in ("t1", "t2")},
            checks_in=CHECKS_IN.to_dict("records"), checks_08=CHK08, reproduction_val=REPRO.to_dict("records"),
            reproduction_test=REPRO_T.to_dict("records"), locked_118=cfg.locked_118,
            minutes=round((time.time() - T_START) / 60, 1))
path = report.save_results(DF, OUT, extra=META)
PAIRED.to_csv(OUT / "paired.csv", index=False)
PAIRED_SEED.to_csv(OUT / "paired_per_seed.csv", index=False)
print(f"saved {path} ({len(DF)} rows), paired.csv, SELECTION.json, candidates.json, val_runs.csv")

# %% [markdown]
# ## 8. Leaderboard
# One table per task, built only from the saved files (`improvements.leaderboard`). Rows in fixed order:
# - [A] cached baselines;
# - [B] the best improvement so far;
# - [C] the rank map;
# - [D] GraphGym;
# - [E] the combination.
#
# Each table has a headline sentence above it and a footer with the rules and the cached-vs-in-session
# reproduction gap. The supporting tables are the GraphGym rank distribution, the rank-map diagnostics and every
# idea so far. The full markdown is in `leaderboard.md`.

# %%
LBR = LB.build(D["out"], D["rm"], D["gg"])
for t in ("t1", "t2"):
    print("\n" + LBR["headlines"][t] + "\n")
    report.show(LBR["tables"][t].set_index(["section", "model"]))
print("\n" + LB.FOOTER)
for t in ("t1", "t2"):
    print("- " + LB.reproduction_gap(LB.load_sources(D["out"], D["rm"], D["gg"]), t, LBR["contexts"][t]))
if LBR["gg"] is not None:
    report.show(LBR["gg"].set_index(["dim", "value"]), "\nGraphGym rank distribution (07, seed 100, val 116):")
if LBR["rm_summary"] is not None:
    report.show(LBR["rm_summary"].set_index(["node_type", "cls"]), "\nrank-map column diagnostics (06):")

# %% [markdown]
# ## 9. README section and the baseline test suite
# The "Round 2" section of `notebooks/improvements/README.md` is generated from the saved files, so every number
# in it comes from a results file. It is replaced on a re-run. Finally the existing baseline test suite runs, to
# show that `baselines/` is untouched.

# %%
MINUTES = (time.time() - T_START) / 60
if not cfg.quick:
    R2.write_readme(R2.readme_section(LBR, SEL, COMPACT, D, MINUTES))
    print(f"README 'Round 2' section written to {R2.README}")
TS = R2.run_test_suite()
print(f"baseline test suite: return code {TS['returncode']} in {TS['seconds']}s\n{TS['tail']}")
meta = json.loads((OUT / "results_meta.json").read_text())
meta.update(test_suite=TS, minutes=round((time.time() - T_START) / 60, 1))
(OUT / "results_meta.json").write_text(json.dumps(meta, indent=1, default=str))
if TS["available"]:
    assert TS["returncode"] == 0, "the baseline test suite failed"
else:
    print("pytest is not installed in this kernel: install it and run `python -m pytest -q tools/baselines_notebook/tests`")
print(f"notebook 08 done in {meta['minutes']} min")
