# %% [markdown]
# # 09 Prefix supervision: train on every prefix of the cosponsor sequence
#
# **Idea (lecture 18, GraphRNN).** GraphRNN (You et al. 2018) generates a graph as a sequence of steps and trains on
# every prefix of the sequence with teacher forcing: at each step the model is given the true sequence so far and
# is scored on the next step. A bill's cosponsor list is also a sequence in time. Today each training bill gives
# one example (t0 = 0: given the day-0 cosponsors, who joins in days 1-30). Here every supervision bill also gives
# prefix examples at days t in {7, 14, 30}: given everything known at day t (graph, bill features and stream pair
# features at the cutoff intro + t), who joins in (t, t+30]. Members who joined by day t are the given prefix, so
# they are excluded from the pool, exactly like day-0 cosponsors at t0 = 0.
#
# **Hypotheses.** (1) More, and more varied, supervision for the pair-feature MLP and the encoder. (2) The model
# learns how support evolves. **Possible downside:** later prefixes are easier and shifted (more joined members,
# larger stream features). This is addressed a priori by a balanced weighting (day 0 keeps half of the loss), by
# the uniform-vs-balanced contrast, and by a day-7-only transfer ablation.
#
# **Schedule: step-matched.** Every epoch has exactly lineage_g3's number of steps (it consumes N_0 examples, the
# day-0 supervision count, in batches of 256), drawn from fresh permutations of the union of prefix examples. The
# horizon, warmup, validation cadence, patience, smoothing and the refit E* are identical to lineage_g3. Only the
# mix of examples changes. With prefixes {0} the training loop is identical to `train.fit` (check C0).
#
# **Protocol.** Fold 117: fit 109-115, early stop on val 116 at t0 = 0, refit 109-116 for E*, test 117. Guard fold
# 116: fit 109-114, validate on 115. Prefix examples come from the supervision Congresses only, each built by the
# audited baselines code at its own cutoff. Evaluation is t0 = 0 only, on the same bills and metrics as the
# baselines (Recall@20 headline; Recall@10, NDCG@20). Congress 118 is in the corpus but is never built into
# training or evaluation data and never scored (asserted).
#
# **Rule (tightened after round 2, written after seeing round 2's results and reported as such).** A candidate is
# adopted only if its 3-seed, seed-paired validation gain over lineage_g3 exceeds D_TOL = 0.005 Recall@20 on BOTH
# val 116 and val 115. Test 117 is reported, never used.
#
# **Reference.** lineage_g3 is retrained in this session through the audited `train.fit` (3 seeds x val 116, val 115,
# test 117, about 11.5 min). Reruns across sessions differ by up to 0.003 per seed (60% of D_TOL), so the decisions
# use in-session pairs. The round-2 cached runs are shown as a cross-check row (`REUSE_R2_REFERENCE = True`
# switches back to them).
#
# | variant | prefixes | weighting | role | a-priori reason |
# |---|---|---|---|---|
# | pfx_d4_bal | 0, 7, 14, 30 | balanced: day 0 = half the expected loss, the rest shared equally; mean weight 1 | **primary candidate** | 7 and 14 are weekly steps inside the first window, 30 is the next window (days 0-60 covered); the weighting protects the day-0 evaluation distribution |
# | pfx_d4 | 0, 7, 14, 30 | uniform | candidate (weighting ablation) | the GraphRNN analogue: an unweighted sum over teacher-forced steps |
# | pfx_d7 | 0, 7 | uniform | ablation (val 116, budget-gated) | minimal-shift prefix set |
# | pfx_only7 | 7 | uniform | ablation (val 116, budget-gated) | transfer gap from day-7 prefixes to day-0 evaluation |
# | pfx_d0 | 0 | - | check (seed 0, val 116) | must reproduce train.fit lineage_g3 |
#
# **Rejected before running.** Event-based prefixes ("after the m-th cosponsor joined") need a per-bill cutoff, but
# the graph, x_b, block and pair-feature code take one cutoff per block; re-implementing them carries leak risk that
# cannot be audited in this round. Full-pass epochs (one epoch = all prefix examples) would give about 3.3x the steps
# per epoch, change the schedule together with the data, and not fit the budget.
#
# **Expected runtime (8 threads):** about 80 min for the required runs, about 95 min with both optional ablations,
# worst case about 113 min (cap 120; a budget gate skips the ablations or stops cleanly). The notebook is
# resumable: every finished (variant, fold role, seed) is appended to `results/prefix_supervision/runs.jsonl` and a
# re-run skips it.

# %%
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:     # make `import baselines` work from any folder
    if (_p / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p)); break
    if (_p / "notebooks" / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p / "notebooks")); break

from baselines import checks, config, data, features, graphs, models, report, train
import improvements.prefix_supervision as PS

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*deterministic.*")
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)

# %% [markdown]
# ## Configuration
# The only cell to edit. `REUSE_R2_REFERENCE = True` uses the validated round-2 lineage_g3 runs instead of
# retraining the reference (saves about 11.5 min, but the pairs then cross sessions).

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                  # True = 2-epoch smoke test (Senate blocks only), written to results/.../quick/
REUSE_R2_REFERENCE = False
RUN_ABLATIONS = True           # pfx_d7 and pfx_only7 on val 116 (budget-gated)
RUN_TRUNCATION = True          # truncation tests at prefix days 7, 14, 30 (about 3 min)
BUDGET_MIN = 120

cfg = config.RunConfig(mode="simple", tasks=("t1",), t0_list=(0,), seeds=SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
assert cfg.tasks == ("t1",) and cfg.t0_list == (0,) and cfg.mode == "simple" and not cfg.locked_118
assert cfg.quick or tuple(cfg.seeds) == (0, 1, 2), "the decision rule needs seeds 0, 1, 2"
train.set_threads(cfg.threads)
T_START = time.time()
timer = report.Timer()
with timer("load corpus"):
    corpus = data.load_corpus(cfg)
PS.assert_no_118(cfg)
store = PS.RunStore(PS.OUT_DIR if not cfg.quick else PS.OUT_DIR / "quick")
CHECKS = PS.ChecksLog(store.dir / "checks_09.json")
BUDGET = PS.Budget(BUDGET_MIN, T_START)
print(f"fold {PS.FOLD} (+ guard fold {PS.GUARD_FOLD}) | seeds {tuple(cfg.seeds)} | threads {cfg.threads} | "
      f"store {store.dir.relative_to(PS.REPO)}" + (" | QUICK" if cfg.quick else ""))

# %% [markdown]
# ## Registration and the pre-declared variants
# lineage_g3 and the five round-3 variants are registered at runtime (nothing in `baselines/` is edited). Every
# variant is lineage_g3's model and train config plus a prefix set and a weighting. `declared.json` is written on
# the first run and asserted unchanged afterwards.

# %%
REG = PS.register(models, config)
report.show(REG)
DECL = PS.declare(store.dir, cfg)
SOURCE = PS.reference_source(cfg, REUSE_R2_REFERENCE)
print(f"declared.json sha256 {DECL['sha256'][:12]} | reference: "
      + ("lineage_g3 retrained in this session" if SOURCE == "session" else "round-2 cached lineage_g3 runs"))

# %% [markdown]
# ## Leak checks I: the runtime prefix columns and the names
# Days 14 and 30 need the roster / pool month columns and censoring flags that data.py computes only for days 0
# and 7. They are added at runtime with the same code, which is checked bit-for-bit against data.py at days 0 and 7.

# %%
CHECKS.put("prefix_port", PS.check_prefix_port(corpus))
print("prefix column port reproduces data.py's sm / pm / censoring at days 0 and 7")
features.assert_allowed(PS.PFX_NAMES)
assert not any(p in v.name for v in PS.VARIANTS for p in features.FORBIDDEN_PATTERNS)
print(f"allowlist: {len(PS.PFX_NAMES)} bookkeeping names and {len(PS.VARIANTS)} variant names pass")
PS.assert_no_118(cfg)
print("no FoldData, PrefixData or result holds Congress 118")

# %% [markdown]
# ## Prefix examples of the fold-117 validation fit (109-115)
# Each prefix graph, block and phi is built at its own cutoff and asserted: target edges dated <= intro + t,
# cosponsor edges with lag <= t, no censored example, label window inside its Congress, sponsor and every member who
# joined by day t excluded, positives exactly the in-pool joiners in (t, t+30], an independent pandas recount of the
# bill features, stream pair features exact to the cutoff day, and no new feature name. The table is descriptive
# (training labels of the supervision Congresses only).

# %%
with timer("day-0 FoldData (117 val)"):
    D0 = train.fold_data(corpus, PS.FOLD, "val", 0, cfg)
    PS.guard_data(D0, PS.FOLD, "val")
with timer("prefix data (117 val)"):
    PD = {t: PS.ensure_checked_prefix(D0, t, CHECKS) for t in (7, 14, 30)}
PS.assert_no_118(cfg, datas=[D0], pdatas=list(PD.values()))
STATS = PS.prefix_stats(D0, PD)
report.show(STATS, "Prefix examples per day (supervision Congresses 109-115)")
STATS.to_csv(store.dir / "prefix_stats.csv")
if RUN_TRUNCATION and not CHECKS.ok("truncation"):
    with timer("truncation tests"):
        CHECKS.put("truncation", PS.run_truncation(corpus, D0))
n_pairs = sum(len(PD[t].checks) for t in PD if PD[t].checked) or len(PD) * len(D0.fit_congresses)
print(f"prefix leak checks passed on {n_pairs} (Congress, prefix) pairs"
      + ("; truncation tests passed at days 7, 14, 30" if CHECKS.ok("truncation") else ""))
del PD

# %% [markdown]
# ## Phase 0: reference on val 116 and the identity check C0
# lineage_g3 seeds 0-2 through `train.fit`, then C0: `fit_prefix` with prefixes {0} must reproduce the seed-0 run
# (expected bit-identical; the notebook stops if Recall@20 differs by more than 0.002 or E* by more than 1).

# %%
with timer("phase 0"):
    REPRO = PS.phase0(cfg, corpus, store, BUDGET, CHECKS, SOURCE)
report.show(REPRO)

# %% [markdown]
# ## Phase 1: candidates on val 116, and the perturbation tests
# Both candidates on seeds 0-2. Then two leak checks on the pfx_d4_bal seed-0 model (threads 1): the scores on
# val 116 do not change when post-cutoff events move (evaluation path), and the scores of day-14 prefix examples of
# Congress 115 do not change either (training path).

# %%
with timer("phase 1 val 116"):
    PS.phase1_val116(cfg, corpus, store, BUDGET, CHECKS, SOURCE, keep_prefix=RUN_ABLATIONS)

# %% [markdown]
# ## Phase 1: the guard Congress (val 115)
# Fold 116 (fit 109-114, prefix examples of 109-114, early stop on 115): the reference and both candidates.

# %%
with timer("phase 1 val 115"):
    PS.phase1_val115(cfg, corpus, store, BUDGET, CHECKS, SOURCE)

# %% [markdown]
# ## Decision (validation only)
# d116 / d115 are seed-paired differences against lineage_g3 on identical bills. `SELECTION.json` is frozen here,
# before any refit. It is write-once: if the validation records change after a test run exists, the notebook stops.

# %%
REF = PS.reference_results(cfg, store, SOURCE)
VAL = PS.decide(store, REF, tuple(cfg.seeds), cfg)
SEL = PS.freeze_selection(store.dir, VAL, store, SOURCE, cfg)
VAL.to_csv(store.dir / "val_decisions.csv", index=False)
report.show(VAL.set_index("variant"), "Validation decisions (rule: d116 > 0.005 and d115 > 0.005)")

# %% [markdown]
# ## Phase 2: refit on 109-116 and test once on 117
# The reference and both candidates, each refitted for exactly its seed's fold-117 E*. Test enters no rule.

# %%
SEL_OK = False
if SEL is not None:
    PS.check_selection(store.dir, store, SOURCE, cfg)
    SEL_OK = True
with timer("phase 2 test 117"):
    PS.phase2_test(cfg, corpus, store, BUDGET, CHECKS, SOURCE, SEL_OK)

# %% [markdown]
# ## Phase 3: ablations (optional, budget-gated)
# pfx_d7 (prefixes {0, 7}) and pfx_only7 (day-7 prefixes only, early stop on day-0 val 116), seeds 0-2, val 116.

# %%
with timer("phase 3 ablations"):
    PS.phase3_ablations(cfg, corpus, store, BUDGET, CHECKS, RUN_ABLATIONS and not BUDGET.stopped)

# %% [markdown]
# ## Results
# One table: the best baseline, lineage_g3 (this session and the round-2 cache), round 2's GymHGNN F1 + rank map
# (not adopted under the tightened rule) and every round-3 variant. Validation decides; test is reported.

# %%
with timer("tables"):
    DF, RES = PS.results_frame(store, corpus, SOURCE, cfg)
    PS.assert_no_118(cfg, results=RES)
    REF = PS.reference_results(cfg, store, SOURCE)
    R2REF = PS.load_r2_reference(cfg)[0]
    XS = PS.xsession_table(REF, R2REF) if SOURCE == "session" else pd.DataFrame()
    path = report.save_results(DF, store.dir, timer, extra=dict(
        declared=DECL["sha256"], selection=SEL, reference_source=SOURCE, seeds=list(cfg.seeds), quick=cfg.quick,
        threads=cfg.threads, budget=dict(cap_min=BUDGET_MIN, skipped=BUDGET.skipped, stopped=BUDGET.stopped),
        schedule="step_matched", checks=CHECKS.d,
        weights={r["variant"] + f" {r['fold']} {r['role']} s{r['seed']}": r.get("weights") for r in store.recs.values()
                 if r.get("status") == "ok" and r.get("weights")},
        n_examples={r["variant"] + f" {r['fold']} {r['role']}": r.get("n_examples") for r in store.recs.values()
                    if r.get("status") == "ok" and r.get("n_examples")},
        xsession=XS.to_dict("records") if len(XS) else []))
    if len(XS):
        XS.to_csv(store.dir / "xsession.csv", index=False)
    CMP = PS.comparison_table(DF, store, REF, corpus, VAL, SOURCE, cfg)
    CMP.to_csv(store.dir / "comparison.csv")
if len(XS):
    report.show(XS, "Cross-check: in-session lineage_g3 vs the round-2 cache (Recall@20)")
report.show(CMP, "Task 1 Recall@20 (3 seeds): validation decides, test is reported")
print(CMP.attrs["footnote"])
print()
for line in PS.headline(CMP, VAL, DF, REPRO, XS, T_START):
    print(line)
print(f"\nresults: {path.relative_to(PS.REPO)}")
report.show(timer.table())
