# %% [markdown]
# # 06 Rank map: quantile-normal transform of numeric node and pair features
#
# **Expected runtime:** about 50-60 minutes with 8 threads (budget 75 minutes): four FoldData builds (z, rm,
# rm_noind, rm_title) of about 3-4 minutes each, about 9 minutes of validation fits per normaliser for the primary
# cells, 2 minutes for the PairMLP ablations, and about 10 minutes of checks (bitwise z check, perturbation tests,
# refit invariance, diagnostics, TabGBDT / TabLogReg). The quick smoke run (`QUICK = True`) takes about 10 minutes.
# Everything is resumable: every finished (task, model, normaliser, seed) is appended to `runs.jsonl` and
# skipped on a re-run.
#
# **Idea (PluRel, lecture 16 on real-table imperfections).** Real table columns are skewed, zero-inflated and have
# outliers. Gradient-boosted trees do not care, because they are invariant to monotone transforms. Neural nets
# do care: the baselines z-score every numeric feature, so a log-count with a point mass at zero and a long tail
# reaches the first linear layer squeezed into a narrow range. We replace the z-score of the numeric node
# features (leg, hbill, comm, tbill, so also x_b) and of the 22 pair features phi by an empirical-CDF map to a
# standard normal. The map is fitted only on the supervision Congresses of each fit (109-115 here), on exactly
# the rows the baseline standardisers and phi moments use. Binary and one-hot columns stay z-scored, and so do
# the 64 title-SVD dimensions. Every rank-mapped node column with at least 25% zeros also gets a centred
# zero-indicator column, appended at the end of x. features.py fills missing values with 0 and already carries
# missingness in flags, so no missing-value indicators are added.
#
# **Hypothesis.** The map helps the neural models most where the inputs are most skewed. It should help PairMLP
# on cosponsor prediction (phi is a block of heavy-tailed log counts) and narrow the neural-vs-GBDT gap on bill
# advancement. One caveat comes first: that gap exists only on TEST (TabGBDT 0.8201 vs R-GCN 0.8095). On
# validation TabGBDT (0.7923) is below R-GCN (0.8043), so the Task-2 part of the hypothesis cannot be targeted
# through validation, and a test-only gain would not count.
#
# **Protocol.** This is one pre-registered change, not a search. Fold 117, validation only: fit on 109-115 with
# early stopping on 116, no refit, no test. Seeds 0, 1, 2, FROZEN configs unchanged, Task 1 at t0 = 0 under
# "+stream", Task 2 "plain". Primary variant `rm` (rank map plus zero indicators, title z-scored):
# Task 1 lineage_g3 (the reference) and PairMLP (the hypothesis); Task 2 R-GCN (the reference), G3 and PairMLP.
# Every rm cell has a paired z-scored control rerun in this session on the same seeds. Two descriptive ablations
# run on PairMLP only: `rm_noind` (no indicators) and `rm_title` (title block rank-mapped too). Two zero-training
# checks: TabGBDT on raw vs rank-mapped x_b must agree within 0.002 AUROC, which tests that the map is monotone,
# and TabLogReg on rank-mapped x_b probes the claim that linear models gain the most.
#
# **Selection rule.** Validation decides; nothing here touches test. A cell **passes the screen** if its 3-seed
# validation mean beats the in-session reference rerun (Task 1 lineage_g3, Task 2 R-GCN) by more than
# `config.D_TOL` (0.005 Recall@20, 0.01 AUROC). The screen is informational only. Final adoption happens in
# notebook 08, which adds the val-115 guard, 5 seeds for Task 2 and the single test-117 run.

# %%
import json
import pickle
import sys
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
import improvements.rank_map as RM

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                     # True = 2-epoch Senate-only smoke test (writes to results/rank_map/quick/)
FOLD = 117

cfg = config.RunConfig(mode="simple", tasks=("t1", "t2"), seeds=SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
assert not cfg.locked_118, "Congress 118 is locked"
train.set_threads(cfg.threads)
corpus = data.load_corpus(cfg)
OUT = RM.IMPROVEMENT_DIR / "rank_map"          # absolute (notebook 08 reads it from the same place)
if cfg.quick:
    OUT = OUT / "quick"
OUT.mkdir(parents=True, exist_ok=True)
print(f"fold {FOLD} (fit 109-115, validate 116, no refit, no test) | seeds {cfg.seeds} | threads {cfg.threads}"
      + (" | QUICK" if cfg.quick else "") + f" | output {OUT}")

# %%
# lineage_g3 (idea 02) is the Task-1 reference: register it exactly as notebook 02 does
report.show(RM.register_lineage_g3(), "lineage_g3 registered (APRIORI = FROZEN, copied from G3):")
PRIMARY = {"t1": ("lineage_g3", "pair_mlp"), "t2": ("rgcn", "lightgcn", "pair_mlp")}
ABLATION = {"t1": ("pair_mlp",), "t2": ("pair_mlp",)}
JOBS = [(mode, task, m, s) for mode in ("z", "rm") for task in cfg.tasks for m in PRIMARY[task] for s in cfg.seeds]
JOBS += [(mode, task, m, s) for mode in ("rm_noind", "rm_title") for task in cfg.tasks for m in ABLATION[task]
         for s in cfg.seeds]
RM.register_display({RM.run_name(m, md) for md, _, m, _ in JOBS}
                    | {f"{n}__{v}" for n in ("TabGBDT", "TabLogReg") for v in ("raw", "rm", "rm_noind")})
print(f"{len(JOBS)} validation fits: z and rm on {PRIMARY}, rm_noind and rm_title on PairMLP; "
      f"{len(RM.load_done(OUT / 'runs.jsonl'))} already done")

# %% [markdown]
# ## 1. The transform, and the check that mode `z` changes nothing
# `RM.use_normalizer(mode)` swaps the baseline standardisers for rank mappers without editing `baselines/`, and
# it extends the FoldData cache key with the mode. Mode `z` must reproduce unpatched code bit for bit: a quick
# PairMLP Task-1 fit (seed 0, one thread) is run with and without the patch, and scores and weights must be
# identical.

# %%
print("missing values: none to flag. features.py fills missing values with 0 and the flags cand_new, hist_depth_* "
      "and adv_censored already encode missingness, so no missing indicators are added (every raw x and phi array "
      "is asserted finite).")
ZPATH = OUT / "z_bitwise.json"
if not ZPATH.exists():
    ZPATH.write_text(json.dumps(RM.check_z_bitwise(cfg, corpus, FOLD), indent=1))
ZCHK = json.loads(ZPATH.read_text())
assert ZCHK["ok"], ZCHK
print(f"{ZCHK['check']}: scores equal {ZCHK['scores_equal']}, weights equal {ZCHK['weights_equal']}")

# %% [markdown]
# ## 2. Validation fits (resumable), with the leak checks of the rank map inside the `rm` context
# One normaliser context and one FoldData build per mode, the z controls first. Inside the `rm` context the
# notebook also runs the refit-invariance test, the monotonicity test, the allowlist, the perturbation test of
# PairMLP (Task 1 "+stream" and Task 2, validation Congress 116, one thread), the diagnostics and the TabGBDT /
# TabLogReg checks. All of them save their output, so a restart skips them too.

# %%
CHECKS_PATH, DIAG_PATH = OUT / "checks_rm.json", OUT / "diagnostics.csv"
TAB_PATH, TAB_RUNS = OUT / "tabular_check.csv", OUT / "tabular_results.pkl"


def needs_after(mode):
    return mode == "rm" and not all(p.exists() for p in (CHECKS_PATH, DIAG_PATH, TAB_PATH, TAB_RUNS))


def after_mode(mode, fits):
    if mode != "rm":
        return
    dv = train.fold_data(corpus, FOLD, "val", 0, cfg)
    chk = dict(refit_invariance=RM.refit_invariance_check(dv, corpus), monotonicity=RM.monotonicity_check(dv),
               allowlist=RM.allowlist_check(dv), perturbation=RM.perturbation_checks(dv, corpus, cfg, FOLD, fits),
               fitted_on={t: list(dv.stds[t].fitted_on) for t in ("leg", "hbill", "comm", "tbill")},
               phi_fitted_on=list(dv.phi_mapper.fitted_on) if dv.phi_mapper is not None else None,
               fit_congresses=list(dv.fit_congresses), congresses=list(dv.congresses))
    assert all(v == chk["fit_congresses"] for v in chk["fitted_on"].values())
    RM.diagnostics(dv, corpus).to_csv(DIAG_PATH, index=False)
    tab_res, tab = RM.tabular_check(dv, corpus, FOLD, cfg.seeds)
    chk["tabular"] = dict(gbdt_max_abs_diff=tab.attrs["gbdt_max_abs_diff"], ok=tab.attrs["ok"], tol=RM.TAB_TOL)
    with open(TAB_RUNS, "wb") as fh:
        pickle.dump(tab_res, fh)
    tab.to_csv(TAB_PATH, index=False)
    CHECKS_PATH.write_text(json.dumps(chk, indent=1, default=str))


RESULTS = RM.run_grid(JOBS, cfg, corpus, OUT, FOLD, after_mode=after_mode, needs_after=needs_after)
FITS = RM.save_fit_records(OUT / "rm_columns.json")
print(f"{len(RESULTS)} validation results; {len(FITS)} rank-map fits recorded in rm_columns.json")

# %% [markdown]
# ## 3. Leak and protocol checks
# Every mapper was fitted on 109-115 only, the knot tables do not change when Congress 116 is added to or
# removed from the raw graphs, every mapped column is monotone, the new names pass the allowlist, and the
# scores of a trained rank-mapped PairMLP do not change when post-cutoff events move (bit-identical, one thread).
# No scored row uses Congress 118, and every result of a task scores exactly the same bills.

# %%
CHK = json.loads(CHECKS_PATH.read_text())
for name in ("refit_invariance", "monotonicity", "allowlist"):
    c = CHK[name]
    assert c["ok"], c
    print(f"{c['check']}: ok" + (f" ({c['columns']} columns)" if "columns" in c else "")
          + (f" new names {c['new_names']}" if "new_names" in c else ""))
report.show(pd.DataFrame(CHK["perturbation"]), "perturbation test (rank-mapped PairMLP, validation Congress 116):")
assert all(p["ok"] for p in CHK["perturbation"])
assert all(v == list(range(109, 116)) for v in CHK["fitted_on"].values()), CHK["fitted_on"]
assert CHK["phi_fitted_on"] in (None, list(range(109, 116)))
assert max(CHK["congresses"]) <= 117 and 118 not in CHK["congresses"]
with open(TAB_RUNS, "rb") as fh:          # written by after_mode above (local, trusted)
    TAB_RESULTS = pickle.load(fh)
ALL_RESULTS = RESULTS + TAB_RESULTS
assert all(r.role == "val" and r.fold == FOLD for r in ALL_RESULTS)
assert all(r.fold - 1 <= 117 for r in ALL_RESULTS), "a scored row uses Congress 118"
CACHED = RM.cached_frame()
POP = RM.assert_population(ALL_RESULTS, CACHED, quick=cfg.quick)
print(f"evaluation populations identical within each task: {POP}")

# %% [markdown]
# ## 4. What the map does to the columns (descriptive)
# Per node type and for phi: the column class, the skew and zero share in the supervision rows, the number of
# zero indicators, and the share of validation-116 rows outside the supervision range (these are clipped at the
# extremes; a high share means drift). Title columns are summarised in one line per node type.

# %%
DIAG = pd.read_csv(DIAG_PATH)
report.show(RM.diagnostics_summary(DIAG), "column classes per node type (supervision 109-115, drift on 116):")
show_cols = ["node_type", "column", "cls", "indicator", "sup_skew", "sup_zero_share", "val_zero_share",
             "val_clipped"]
report.show(DIAG[(DIAG.cls == "rank")][show_cols].set_index(["node_type", "column"]),
            "\nrank-mapped columns:")
RMCOLS = json.loads((OUT / "rm_columns.json").read_text())
IND = {k: {t: v["node"][t]["indicators"] for t in v["node"]} for k, v in RMCOLS.items() if v["mode"] == "rm"}
print("\nzero indicators per rm fit:", json.dumps(IND, indent=1))

# %% [markdown]
# ## 5. Validation results: rank map vs the paired z control and vs the reference
# Means over seeds 0, 1, 2 on validation Congress 116. `d vs own z` is the paired difference to the same model's
# z-scored rerun in this session. `d vs ref (session)` is the difference to the in-session rerun of the
# reference (Task 1 lineage_g3, Task 2 R-GCN), which is what the screen uses. The cached columns compare with the
# saved runs: the best plain baseline (Task 1 G1 HeteroSAGE, Task 2 R-GCN) and the best improvement so far (Task 1
# lineage_g3; Task 2 has none, so cascade_g3 is shown as "best round-1, not adopted"). The reproduction table
# flags any z seed that differs from its cached validation value by more than 0.002.

# %%
DF = report.results_frame(ALL_RESULTS, corpus)
assert (DF.role == "val").all() and not ((DF.fold - 1) >= 118).any()
VAL = RM.val_table(RESULTS, CACHED)
for task in cfg.tasks:
    report.show(VAL.loc[task], f"\n{task}: validation {RM.MAIN[task]} (fold {FOLD}, seeds {list(cfg.seeds)})")
REPRO = RM.reproduction_table(RESULTS, CACHED, quick=cfg.quick)
report.show(REPRO.set_index(["task", "model", "seed"]), "\nin-session z controls vs cached validation values:")
PAIRED = RM.paired_vs_controls(RESULTS, corpus)
if len(PAIRED):
    report.show(PAIRED[["task", "model", "vs", "metric", "diff_mean", "diff_sd", "ci_low_min", "ci_high_max", "seeds",
                        "real"]].set_index(["task", "model", "vs"]),
                "\nsponsor-clustered paired differences over seeds ('real' = |mean| >= MDE 0.01 and every seed's CI excludes 0):")

# %% [markdown]
# ## 6. Screen verdicts (informational; adoption happens in 08)

# %%
SCREEN = VAL.reset_index()
SCREEN = SCREEN[SCREEN.normaliser.isin(RM.ADOPTABLE_MODES)]
for _, r in SCREEN.iterrows():
    print(f"[{r.task} {r.metric}] {models.DISPLAY.get(r.model, r.model)} + rank map: val {r['val mean']:.4f} "
          f"+- {r['val sd']:.4f} | vs own z {r['d vs own z (paired)']:+.4f} ({r['seeds better than z']}/{r.seeds} seeds) "
          f"| vs reference (session) {r['d vs ref (session)']:+.4f} (tol {r.D_TOL}) -> {r.screen}")
path = report.save_results(DF, OUT, extra=dict(
    idea="06 rank map", fold=FOLD, role="val only (fit 109-115, early stop on 116, no refit, no test)",
    seeds=list(cfg.seeds), quick=cfg.quick, threads=cfg.threads, modes=list(RM.MODES),
    zero_share_min=RM.ZERO_SHARE_MIN, node_max_rows=RM.NODE_MAX_ROWS, phi_max_rows=RM.PHI_MAX_ROWS,
    z_clip=RM.Z_CLIP, reference=RM.REFERENCE, d_tol=config.D_TOL, z_bitwise=ZCHK, checks=CHK,
    screen=SCREEN[["task", "model", "normaliser", "val mean", "d vs ref (session)", "screen"]].to_dict("records"),
    reproduction_flags=REPRO[REPRO.flag != ""].to_dict("records")))
VAL.to_csv(OUT / "val_table.csv")
REPRO.to_csv(OUT / "reproduction.csv", index=False)
if len(PAIRED):
    PAIRED.to_csv(OUT / "paired_vs_controls.csv", index=False)
print(f"saved {path}")

# %% [markdown]
# ## 7. Zero-training checks: TabGBDT and TabLogReg on raw vs rank-mapped x_b
# Same settings as the baseline TabGBDT / TabLogReg, fitted on 109-115 and scored on 116. Boosted trees split on
# value order, so TabGBDT must agree within 0.002 AUROC between raw x_b and rank-mapped x_b without the indicator
# columns: this tests that the map is monotone. TabLogReg on rank-mapped x_b probes whether linear models gain
# the most. This check raises at the end, after every result has been saved.

# %%
TAB = pd.read_csv(TAB_PATH)
report.show(TAB.pivot_table(index=["model", "seed"], columns="x_b", values="AUROC"),
            "validation 116 AUROC by x_b version (raw / rank-mapped / rank-mapped without indicators):")
cg = RM.cached_stats(CACHED, "t2", "TabGBDT")
print(f"cached TabGBDT validation (raw x_b, baseline run): {cg['mean']:.4f} over {cg['n']} seeds")
print(f"TabGBDT |raw - rm_noind| max over seeds = {CHK['tabular']['gbdt_max_abs_diff']:.4f} (tolerance {RM.TAB_TOL})")
assert CHK["tabular"]["ok"], "TabGBDT changes by more than 0.002 AUROC under the rank map: the map is not monotone"
