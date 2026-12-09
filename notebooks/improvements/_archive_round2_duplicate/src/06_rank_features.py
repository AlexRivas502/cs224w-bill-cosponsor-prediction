# %% [markdown]
# # 06 Rank features: empirical-CDF to N(0, 1) map of the numeric node and pair features (full protocol)
#
# **Expected runtime:** about 27 minutes with 8 threads if the pilot validation rows can be reused, and about
# 40 minutes if they have to be re-run (hard limit 45; run headless with `--timeout-min 55`). The pilot gate
# below decides which case applies, and the reason is printed. Breakdown: four rank-mapped FoldData builds
# (t2 val, t1 val, t2 refit, t1 refit) of about 1.5 minutes each; lightgcn t1 validation, 3 x about 70 s; 18
# refits, about 13.5 minutes; checks about 3-5 minutes. If the pilot rows are discarded, the 15 pilot validation
# fits add about 13 minutes. Everything is resumable. Every finished fit is appended to
# `results/rank_features/runs.jsonl` and skipped on a re-run, and progress is visible with
# `tail -f results/rank_features/progress.log`.
#
# **Idea (PluRel, lecture 16 on real-table imperfections).** Real table columns are skewed, zero-inflated and
# have outliers. Gradient-boosted trees are invariant to monotone transforms; neural nets are not. We replace the
# z-score of every numeric node feature (leg, hbill, comm, tbill, so also x_b) and of the 22 pair features phi
# with an empirical-CDF (quantile) map to a standard normal. The map is fitted only on the supervision Congresses
# of each fit. Binary, one-hot and title-SVD columns stay z-scored. Every rank-mapped node column with at least
# 25% zeros gets a centred zero indicator, appended at the end of x. The transform is `improvements.rank_map`
# (pilot mode `rm`), used unchanged; here it is called `rf`.
#
# **Hypothesis.** The map closes part of the neural-vs-GBDT gap on bill advancement and helps the pair MLP on
# cosponsor prediction, whose pair features are heavy-tailed log counts. The pilot (validation only) found every
# paired gain below D_TOL. This notebook completes the protocol (refit and test) and computes the verdict rather
# than assuming it.
#
# **Protocol.** Fold 117: supervision 109-115, early stopping on validation 116, refit on 109-116 stopped at the
# same seed's validation E* (horizon max_epochs, as `train.run_model`), test 117. Seeds 0, 1, 2, FROZEN configs,
# Task 1 at t0 = 0 under "+stream", Task 2 "plain". Six models: Task 2 PairMLP, G3 LightGCN-feat and G2 R-GCN;
# Task 1 PairMLP, G3 and lineage_g3 (idea 02, the Task-1 reference). Each model's z-scored counterpart is its
# cached row (baselines, or round-1 lineage_memory for lineage_g3); the pilot showed in-session z reruns match
# them to 1e-15. Congress 118 is never built and 119 is never loaded.
#
# **Pilot reuse.** The pilot already holds rf validation fits (same transform, same seeds) for five of the six
# models. They are reused only if every gate check passes: rank_map.py older than the first pilot rm run, the
# same run signatures, every secondary metric present, the rebuilt column classes and indicator lists equal
# the pilot's, and a pair_mlp seed-0 rf validation fit that reproduces the pilot within 1e-6 with the same E*,
# on each task. If any check fails, every rf validation fit is re-run here and the reason is recorded.
#
# **Selection rule (validation only).** For each model, `transform_helps` = mean paired validation gain over its
# own z run > `config.D_TOL` (0.005 Recall@20, 0.01 AUROC) with at least 2 of 3 seeds positive.
# `rf_helps[task]` = any model helps. Only then does notebook 09 combine rf with the design pick, and that
# combination must pass the adoption rule itself, including its 115 check. The rf models alone are never labelled
# adopted, because they have no 115 check. `passes_vs_reference` (rf validation mean minus the run-time reference
# mean > D_TOL) is reported for information only. Test numbers are reported and never read by the decision code.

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
import improvements.rank_features as RF

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                     # True = 2-epoch Senate-only smoke test (writes to results/rank_features/quick/)

cfg = config.RunConfig(mode="simple", tasks=("t1", "t2"), seeds=SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
assert not cfg.locked_118, "Congress 118 is locked"
train.set_threads(cfg.threads)
corpus = data.load_corpus(cfg)
timer = report.Timer()
OUT = RF._out(cfg)
report.show(RF.register(), "lineage_g3 registered (APRIORI = FROZEN, copied from G3, as notebook 02):")
print(f"fold {RF.FOLD} | seeds {cfg.seeds} | threads {cfg.threads}" + (" | QUICK" if cfg.quick else "")
      + f" | rank_map.py sha1 {RF.rank_map_sha1()[:12]} (mtime {RF._mtime_str(RF.RANK_MAP_PY)}) | output {OUT}")

# %% [markdown]
# ## 1. Ingest the pilot and check that mode `z` changes nothing
# The pilot validation rows (rf and z, seeds 0-2) are read from `results/rank_map`. The static part of the gate
# is computed here, and the session part (column classes, reproducibility fit) is added in section 2.
# Check 9: the pilot z validation values must equal the cached baseline and lineage values within 1e-6.
# Check 1: mode `z` must reproduce unpatched code bit for bit. The pilot's file is reused only if it was
# written by the current rank_map.py; otherwise the quick PairMLP check (one thread) is re-run.

# %%
with timer("ingest and z bitwise"):
    ING = RF.ingest_pilot(cfg)
    ZB = RF.z_bitwise_check(cfg, corpus)
report.show(RF.ingest_table(ING), "pilot rf validation runs (renamed <base>__rf):")
for name, comp in ING["static"].items():
    print(f"gate (static) {name}: {'ok' if comp['ok'] else 'FAILS'}" + ("" if comp["ok"] else f" -> {comp['detail']}"))
zi = pd.DataFrame(ING["z_ingest"]["rows"])
print(f"check 9, pilot z == cached (|diff| <= 1e-6): {int(zi.ok.sum())}/{len(zi)} ok, max |diff| {zi['diff'].abs().max():.1e}")
print(f"check 1, {ZB['check']}: ok ({ZB['source']})")
print("missing values: features.py fills missing values with 0 and the flags cand_new, hist_depth_* and adv_censored "
      "already carry missingness, so no miss__ columns are added; every raw x and phi array is asserted finite.")

# %% [markdown]
# ## 2. Fits: validation where needed, then refit at E* and test (resumable)
# Order: T2 validation (FoldData build, column checks, the pair_mlp seed-0 reproducibility fit, then any
# validation fit the gate requires), T1 validation (the same, plus lightgcn t1, which the pilot never ran),
# T2 refits, and T1 refits. Each phase holds one task-restricted FoldData, so the z and rf Task-1 FoldData are
# never held together. Leak checks run inside: fitted_on, monotonicity, allowlist and max Congress on every
# FoldData; refit invariance on the t1 refit FoldData; and the perturbation test (threads 1) on the rf refit
# PairMLP of each task, scored on 117. One line is printed per fit.

# %%
RUN = RF.run_fits(cfg, corpus, ING, timer=timer)
g = RUN["gate"]
print(f"\npilot gate: {'VALID, pilot validation rows reused' if g['valid'] else 'INVALID, every rf validation fit re-run here'}"
      + ("" if g["valid"] else f" (failed: {', '.join(g['reasons'])})"))
for name in ("repro_t2", "repro_t1", "columns_t2", "columns_t1"):
    c = g["components"].get(name)
    if c is not None:
        print(f"  {name}: {'ok' if c['ok'] else 'FAILS'} -> {c['detail']}")

# %% [markdown]
# ## 3. Leak and protocol checks
# Every check raises if it fails: z bitwise (1), fitted_on == fit_congresses for the validation and refit
# FoldData (2), refit invariance (3), monotonicity (4), perturbation on 117 (5), allowlist on the appended
# `zero__` names (6), TabGBDT invariance under the map (7), max Congress <= 117 for every FoldData (8), and pilot
# z == cached (9). The refit FoldData must reuse the indicator list frozen on 109-115.

# %%
CHK = RF.finalize_checks(RUN, ING, ZB, cfg)
report.show(CHK.set_index("check"), "checks (checks.json):")
NEW_NAMES = sorted({n for rec in RUN["rm_columns"].values() for t in rec["record"]["node"].values()
                    for n in t["indicators"]})
features.assert_allowed(["zero__" + n for n in NEW_NAMES])
print(f"appended indicator columns (allowlist ok): {['zero__' + n for n in NEW_NAMES]}")
AUDIT = RUN["checks"]["fd:val_t1"]["missing_audit"]
print(f"zero-indicator shares (109-115): {AUDIT['indicator_shares']}; outside [0.25, 0.95]: {AUDIT['outside_range'] or 'none'}")

# %% [markdown]
# ## 4. Results: rank features vs the same model's z-scored run
# `paired gain` is the per-seed validation difference rf - z, averaged over seeds, with the number of seeds where
# it is positive. The decision column uses validation only. The test columns are the refit-on-109-116 scores on
# 117, reported and never used. The reference is read at run time: the best validation mean among the learned
# baselines and the improvements adopted in earlier rounds.

# %%
OUTS = RF.save_outputs(RUN, ING, ZB, cfg, corpus, timer=timer)
DF, V = OUTS["df"], OUTS["verdict"]
assert not ((DF.role == "test") & (DF.fold > 117)).any() and not ((DF.role == "val") & (DF.fold - 1 > 117)).any(), \
    "a scored row uses Congress 118"
assert DF.seed.dtype.kind == "i", "seeds must be ints"
for t in ("t1", "t2"):
    ref = V["reference"][t]
    print(f"{t} reference (run time): {models.DISPLAY.get(ref['model'], ref['model'])} val {ref['mean']:.4f} +- {ref['sd']:.4f} "
          f"({ref['source']}); best baseline {V['best_baseline'][t]['model']} {V['best_baseline'][t]['mean']:.4f}")
report.show(OUTS["table"], "\nrank features (rf) vs z-score, fold 117, 3 seeds (val 116 decides; test 117 reported):")

# %% [markdown]
# ## 5. Verdict
# `rf_helps[task]` is computed from validation only. It tells notebook 09 whether to combine rf with the design
# pick. The rf models themselves are not adoption candidates, because they have no 115 check.

# %%
for t in ("t1", "t2"):
    h = V["rf_helps"][t]
    print(f"rf_helps[{t}] = {h['value']}" + (f" (source: {', '.join(h['source_models'])})" if h["value"] else
                                             " (no model gains more than D_TOL over its own z run on validation)"))
report.show(timer.table(), "\ntiming:")
print(f"saved {OUT / 'results.csv'}, paired_vs_z.csv, verdict.json, checks.json, rm_columns.json, runs.jsonl")
