# %% [markdown]
# # 07 GraphGym design space: controlled random search over a generalised heterogeneous GNN (validation only)
#
# **Expected runtime: about 140 minutes at 8 threads for 2 bases per task (about 190 s per run measured; the
# search was cut from 5-6 bases to 2 to fit the deadline, so the per-dimension rankings rest on 2 bases).** t2 is 120 runs at about 75 s, t1 is 100
# runs at about 120 s, and the probes, FoldData and perturbation fits take about 20 minutes. The search is
# resumable: every finished run is appended to `results/graphgym_design/search_runs.jsonl`, and a re-run skips
# it. Run headless with `tools/improvements/run_notebook.py ... --timeout-min 450`. To split the search across
# sessions, set `GG_TASKS=t2` or `GG_TASKS=t1`. `GG_TIME_CAP_MIN` (default 150) caps the search loop.
#
# **Idea (GraphGym, You, Ying & Leskovec, NeurIPS 2020; CS224W lecture 19).** A GNN is a point in a design space:
# intra-layer (batch norm, dropout, activation, aggregation), inter-layer (number of message-passing layers,
# pre- and post-process layers, skip connections) and learning (learning rate). GraphGym studies the space with a
# *controlled random search*. It samples random base designs, changes one dimension at a time with every other
# dimension held at the base value, ranks the values inside each (base, dimension) group, and reports the
# distribution of ranks per value. Its findings: batch norm helps, dropout 0 is often best (GNNs underfit), PReLU
# and sum aggregation win on average, skip connections help, and depth depends on the task. Our earlier tuning never
# tried sum / max aggregation, batch norm, dropout 0, PReLU / swish, pre / post layers or skip-cat.
#
# **Model.** `GymHGNN` generalises G1 HeteroSAGE along these 9 dimensions, with the width d solved per design so
# the parameter count matches FROZEN HeteroSAGE (never above 1.10x), as GraphGym does. For cosponsor prediction
# (t1) it carries the a-priori lineage-count channel of idea 02 (counts of "legislator l backed this bill's
# predecessor"). Without it no design could plausibly reach the lineage_g3 reference. For bill advancement (t2)
# there is no lineage, so the comparison with R-GCN changes one thing.
#
# **Hypothesis.** The structure-driven task (t1) and the feature-driven task (t2) prefer different designs, and
# at least one design (consensus F1 or best screened F2) beats the reference in notebook 08.
#
# **Protocol.** Validation only: fold 117, fit 109-115, early stopping and ranking on val 116, screening seed 100
# (never one of the reported seeds 0-4). Never refit, never 117, never 118, and never `train.run_search` or
# `train._val_score` (for t2 they average 114-116 and would use up val 115, the confirmation Congress of 08).
# Bases come from numpy seed 2026 (t2) and 2027 (t1). The plan is written to `search_plan.json` before any training.
#
# **Selection rule (pre-registered, `finalists.json`).** F1 = per dimension the value with the lowest mean rank
# (ties go to the gym_ref value). F2 = the best single screened run, dropped if it equals F1. Its screened value
# is biased upward (winner's curse) and is never quoted. gym_ref = (layer norm, dropout 0.2, relu, mean, L 2,
# pre 1, post 1, skip-sum, lr 3e-3) is the control. Nothing else from this notebook enters 08, and no number
# here is a result. Adoption is decided in 08 on seeds 0-2 (t2 also 3-4).

# %%
import dataclasses
import json
import os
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
import improvements.graphgym_design as GG
import improvements.lineage_memory as LM

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

# %%
THREADS = 8
QUICK = False                     # True = 2-epoch Senate-only smoke test (writes to results/graphgym_design/quick/)
FOLD = GG.FOLD                    # 117: fit 109-115, validate 116
SEARCH_TASKS = tuple(t for t in os.environ.get("GG_TASKS", "t2,t1").split(",") if t.strip())
TIME_CAP_MIN = float(os.environ.get("GG_TIME_CAP_MIN", "150"))   # search loop cap (session minutes)
RUN_DEPTH_PROBE = True            # descriptive L in {6, 8} on the consensus design (2 runs per task)
T_START = time.time()

cfg = config.RunConfig(mode="simple", tasks=("t1", "t2"), seeds=(GG.SCREEN_SEED,), threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
assert not cfg.locked_118, "Congress 118 is locked"
SEARCH_TASKS = tuple(t for t in SEARCH_TASKS if t in cfg.tasks)
train.set_threads(cfg.threads)
corpus = data.load_corpus(cfg)
OUT = GG.OUT_DIR                  # absolute (notebook 08 reads it from the same place)
if cfg.quick:
    OUT = OUT / "quick"
OUT.mkdir(parents=True, exist_ok=True)
print(f"fold {FOLD} (val {FOLD - 1}) | search tasks {SEARCH_TASKS} | screening seed {GG.SCREEN_SEED} | "
      f"threads {cfg.threads} | cap {TIME_CAP_MIN:.0f} min" + (" | QUICK" if cfg.quick else ""))

# %% [markdown]
# ## 1. Model registration and the design space
# `gym_hgnn` is registered at runtime with gym_ref as its APRIORI / FROZEN entry (`tuned_on = ()`). Every design
# uses FROZEN HeteroSAGE's TrainConfig with the design's learning rate: AdamW, weight decay 1e-4, warmup + cosine,
# clip 1.0. t1 uses batch 1024, 20 epochs, patience 4, val_smooth 3. t2 uses 2048 / 30 / 6 / 3. One Congress
# graph per step, so batch norm always sees whole node sets.

# %%
GG.register(models, config)
assert models.REGISTRY[GG.MODEL_NAME] == ("improvements.graphgym_design", "GymHGNN")
report.show(pd.DataFrame([dict(dimension=k, values=", ".join(GG._vstr(v) for v in vals), gym_ref=GG._vstr(GG.GYM_REF[k]))
                          for k, vals in GG.SPACE.items()]).set_index("dimension"))
print(f"{GG.RUNS_PER_BASE} runs per base | bases t1 {GG.N_BASE['t1']}, t2 {GG.N_BASE['t2']} (minimum {GG.N_BASE_MIN}) | "
      f"tie eps t1 {GG.TIE_EPS['t1']}, t2 {GG.TIE_EPS['t2']} | d grid {GG.D_GRID[0]}..{GG.D_GRID[-1]} step 16")

# %% [markdown]
# ## 2. Validation FoldData and the parameter budget
# One FoldData for both tasks. Standardisers, phi moments and the committee mapping are fitted on 109-115, and the
# title SVD on Congresses up to 115. The budget is FROZEN HeteroSAGE's parameter count for each task. gym_ref
# has the same parameter count as HeteroSAGE at d = 128 (unit-checked below), plus 41 lineage-gate weights on t1.

# %%
D = train.fold_data(corpus, FOLD, "val", 0, cfg)
P = config.fold_plan(FOLD)
assert tuple(D.fit_congresses) == tuple(P["sup_val"]) and max(D.congresses) == P["val"] == 116
assert max(D.congresses) <= 117 and 118 not in D.congresses and 119 not in D.congresses
METAS = {t: GG.task_meta(D, t) for t in cfg.tasks}
REFS = {t: GG.reference_params(METAS[t], t) for t in cfg.tasks}
rows = []
for t in cfg.tasks:
    for name, des in (("gym_ref", GG.GYM_REF), ("heaviest", GG.HEAVIEST)):
        dd, pp = GG.solve_d(des, METAS[t], REFS[t], t)
        rows.append(dict(task=t, design=name, budget_hetero_sage=REFS[t], d=dd, params=pp, ratio=round(pp / REFS[t], 3)))
report.show(pd.DataFrame(rows).set_index(["task", "design"]))
print(f"FoldData built in {D.seconds:.0f}s")

# %% [markdown]
# ## 3. Memory probe
# One forward + backward step of the heaviest cell (L 4, skip-cat, sum, batch norm, pre 3, post 3, PReLU, d at
# budget) on the largest supervision graph. The measured RSS increase per unit of an activation proxy
# (gathered messages plus per-type tensors) extrapolates every other configuration, with a 1.25 safety factor. A
# configuration whose estimate exceeds the guard (16 GB, or 92% of RAM if that is smaller) is recorded as
# infeasible. Every run also samples its RSS each epoch and stops at the guard.

# %%
PROBE = GG.load_or_run_memory_probe(D, METAS["t1"], REFS["t1"], OUT)
report.show(pd.DataFrame([{k: PROBE[k] for k in ("congress", "d", "params", "rss_before_gb", "peak_gb", "delta_gb",
                                                 "step_seconds", "est_peak_gb_heaviest", "limit_gb", "total_ram_gb")}]))
DEPTH_OK = all(GG.feasibility(dict(GG.HEAVIEST, layers=L), METAS["t1"], REFS["t1"], "t1", PROBE)["status"] == "ok"
               for L in GG.DEPTH_PROBE_L)
print(f"memory guard {GG.guard_gb(PROBE):.1f} GB | heaviest cell estimate {PROBE['est_peak_gb_heaviest']:.1f} GB | "
      f"depth probe L {GG.DEPTH_PROBE_L} {'allowed' if DEPTH_OK else 'NOT allowed'} by the probe")

# %% [markdown]
# ## 4. Pre-registered plan
# Bases are sampled uniformly from the full grid (no duplicates). A base that is infeasible under the budget or
# the memory guard is redrawn and listed in the plan. Each base has 20 runs: the base, plus every other value of
# every dimension with the rest held fixed. The plan is written before any training and never redrawn.

# %%
PLANS = {t: GG.make_plan(t, METAS[t], REFS[t], PROBE, OUT) for t in SEARCH_TASKS}
for t, plan in PLANS.items():
    report.show(GG.plan_table(plan), f"\n{t}: {plan['n_base']} bases (numpy seed {plan['seed']}), "
                                     f"{len({r['key'] for r in plan['runs']})} distinct runs, "
                                     f"{len(plan['rejected_bases'])} infeasible draws redrawn")

# %% [markdown]
# ## 5. Controlled random search (screening seed 100, validation 116 only)
# The tasks are interleaved base by base (t2 b0, t1 b0, t2 b1, ...). Bases 0-3 always run. A later base starts
# only if its projected end is inside the time cap, so a cut falls on a complete-base boundary. Each run prints
# one line: the run id, d, parameters, the validation metric of the restored best-epoch model, E* / epochs run,
# wall time and peak RSS.

# %%
SEARCH_SUMMARY = GG.run_search(PLANS, D, corpus, METAS, REFS, PROBE, SEARCH_TASKS, OUT, TIME_CAP_MIN, T_START)
report.show(SEARCH_SUMMARY)
# report every task that has a plan (a task searched in an earlier session is reported too)
_plan_file = OUT / "search_plan.json"
REPORT_TASKS = tuple(t for t in cfg.tasks if _plan_file.exists() and t in json.loads(_plan_file.read_text())["tasks"])
PLANS = {t: GG.make_plan(t, METAS[t], REFS[t], PROBE, OUT) for t in REPORT_TASKS}
RUNS = GG.fresh_runs(GG.load_runs(OUT), PLANS, METAS, REFS, PROBE)     # stale records (changed code / budget) dropped
assert all(r["val_congress"] == 116 and r["fold"] == 117 for r in RUNS.values()), "a run scored a Congress other than 116"

# %% [markdown]
# ## 6. Rank distributions: which design choices win (t1 structure-driven, t2 feature-driven)
# Ranks are computed inside each (base, dimension) group over the complete bases: 1 = best, and differences below
# eps (t1 0.0025, t2 0.005, i.e. D_TOL / 2) share the average rank. A failed run (NaN loss, OOM, memory guard)
# gets the worst rank. An infeasible run is left out of its group. `share_rank1` is the share of groups where the
# value is in the top tie block. `mean_gap_to_best` is the mean distance to the group's best run in the metric.

# %%
GROUP_RANKS = {t: GG.group_ranks(PLANS[t], RUNS) for t in REPORT_TASKS}
DISTS = {t: GG.rank_distribution(GROUP_RANKS[t]) for t in REPORT_TASKS}
for t in REPORT_TASKS:
    GROUP_RANKS[t].to_csv(OUT / f"group_ranks_{t}.csv", index=False)
    DISTS[t].to_csv(OUT / f"rank_distribution_{t}.csv", index=False)
report.show(GG.side_by_side(DISTS), "\nMean rank (lower is better) and share of rank 1 per value, per task")
EPOCH_FLAGS = [GG.epochs_flag(PLANS[t], RUNS) for t in REPORT_TASKS]
report.show(pd.DataFrame(EPOCH_FLAGS).set_index("task"))
for f in EPOCH_FLAGS:
    if f["flag"]:
        print(f"{f['task']}: {f['share_E_star_eq_max']:.0%} of runs peaked at the last epoch (> 25%): GraphGym's "
              f"'more epochs help' applies here; it does not change the finalists")
FAIL = GG.failures_table(PLANS, RUNS)
if len(FAIL):
    report.show(FAIL, "\nFailed and infeasible runs")
else:
    print("no failed or infeasible runs")

# %%
backend = GG.rank_plot(GROUP_RANKS, OUT / "rank_plot.png")
print(f"rank plot written to {OUT / 'rank_plot.png'} ({backend})")
try:
    from IPython.display import Image, display
    if "ipykernel" in sys.modules:
        display(Image(filename=str(OUT / "rank_plot.png")))
except ImportError:
    pass

# %% [markdown]
# ## 7. Finalists (pre-declared rule)
# F1 is the consensus of the rank distributions. F2 is the best single screened run (its screened value is not a
# result). gym_ref is the control. Each finalist's d is re-solved under the parameter budget. These designs and
# `finalists.json` are the only things notebook 08 takes from here.

# %%
FINALISTS = {}
for t in REPORT_TASKS:
    nb = len(GG.complete_bases(PLANS[t], RUNS))
    if nb < GG.N_BASE_MIN and not cfg.quick:
        print(f"{t}: only {nb} complete bases; finalists not selected (re-run to finish the search)")
        continue
    FINALISTS[t] = GG.select_finalists(PLANS[t], RUNS, METAS[t], REFS[t], PROBE)
if FINALISTS:
    GG.write_finalists(FINALISTS, OUT)
    report.show(GG.finalists_table(FINALISTS))
    for t, fin in FINALISTS.items():
        f1 = next(f for f in fin["finalists"] if f["name"] == "gym_f1")
        f2 = next(f for f in fin["finalists"] if f["name"] == "gym_f2")
        print(f"{t}: F1 {f1['design_str']} (d {f1['d']}); F2 {f2['design_str']} (d {f2['d']})"
              + ("  [F2 dropped: identical to F1]" if f2.get("dropped") else ""))
        if f1.get("ties"):
            print(f"    F1 ties broken toward gym_ref: {f1['ties']}")

# %% [markdown]
# ## 8. Leak checks
# The new names pass the allowlist. The unit checks cover: no EDGE_TYPES entry with a tbill source, consistent
# skip-cat widths, and eval-mode batch norm that does not pool across evaluation bills. Then the perturbation test
# runs (threads = 1, val 116) on gym_ref and F1 for both tasks: every Congress-116 event after a cutoff day moves
# 1000 days, and the scores of the bills with that cutoff must not change. Each model is a fresh validation fit on
# seed 100 (not logged as a screening run).

# %%
features.assert_allowed(list(LM.LIN_PATH_NAMES) + [f.name for f in dataclasses.fields(GG.GymConfig)])
print("unit checks:", GG.unit_checks())
PERT, CONTROL = [], []
for t in REPORT_TASKS:
    if t not in FINALISTS:
        continue
    for f in FINALISTS[t]["finalists"]:
        if f["name"] not in ("gym_ref", "gym_f1"):
            continue
        if f["name"] == "gym_f1" and f["design"] == GG.canon(GG.GYM_REF):
            continue
        spec = dict(design=f["design"], run_id=f"{t}.control.{f['name']}")
        rec, _, model = GG.screen_run(spec, t, D, corpus, METAS[t], REFS[t], PROBE, keep_model=True, phase="control")
        assert rec["status"] == "ok", rec
        CONTROL.append(dict(task=t, name=f["name"], d=rec["d"], params=rec["params"], val_seed100=rec["val_metric"],
                            best_epoch=rec["best_epoch"], wall_s=round(rec["wall_s"])))
        _old = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            out = checks.perturbation_test(model, D, corpus, P["val"], t, GG.PROTOCOL[t])
        finally:
            torch.set_num_threads(_old)
        PERT.append(dict(task=t, model=f["name"], congress=P["val"], days=[o["day"] for o in out],
                         bills=sum(o["bills"] for o in out), ok=all(o["ok"] for o in out)))
        del model
report.show(pd.DataFrame(PERT))
assert all(p["ok"] for p in PERT)
report.show(pd.DataFrame(CONTROL), "\nControl fits (seed 100, val 116; descriptive, not results)")

# %% [markdown]
# ## 9. Depth probe (descriptive only)
# GraphGym searched L in {2, 4, 6, 8}. We cut the search to {1, 2, 3, 4} because full-batch memory and time grow
# linearly with L, and leg-bill-leg-bill-leg is already 4 hops. Here the consensus design runs at L = 6 and 8
# (screening seed, 2 runs per task), only if the memory probe allows it and time remains. These runs never
# become finalists.

# %%
DEPTH = []
if RUN_DEPTH_PROBE and DEPTH_OK:
    jl = OUT / "search_runs.jsonl"
    for t in REPORT_TASKS:
        if t not in FINALISTS:
            continue
        f1 = next(f for f in FINALISTS[t]["finalists"] if f["name"] == "gym_f1")
        for spec in GG.depth_probe_specs(t, f1["design"]):
            rec = RUNS.get(spec["key"])
            if rec is None:
                left = TIME_CAP_MIN + 25 - (time.time() - T_START) / 60
                if left * 60 < 2 * GG.EST_RUN_S[t]:
                    print(f"{spec['run_id']}: skipped (not enough time left in this session)")
                    continue
                rec, rows_, _ = GG.screen_run(spec, t, D, corpus, METAS[t], REFS[t], PROBE, phase="depth_probe")
                GG._append_jsonl(jl, rec)
                if rows_ is not None:
                    GG._append_rows(OUT / "search_rows.csv", rec["key"], rows_)
                RUNS[rec["key"]] = rec
                print(GG.run_line(rec))
            DEPTH.append(dict(task=t, L=rec["design"]["layers"], d=rec["d"], params=rec["params"], status=rec["status"],
                              val_seed100=rec.get("val_metric"), best_epoch=rec.get("best_epoch")))
    if DEPTH:
        report.show(pd.DataFrame(DEPTH), "\nDepth probe on F1 (descriptive; compare with the L rank distribution above)")
else:
    print("depth probe skipped" + ("" if RUN_DEPTH_PROBE else " (RUN_DEPTH_PROBE = False)"))

# %% [markdown]
# ## 10. Save
# `results.csv` uses the baseline row format: one row per screening run and metric on val 116, seed 100,
# `config_set` = run id, `selection` = screen / depth_probe. The evaluation population must equal the cached
# references' (element counts per task). No row scores Congress 117 or 118.

# %%
rows_path = OUT / "search_rows.csv"
ROWS = pd.read_csv(rows_path) if rows_path.exists() else pd.DataFrame(columns=["key"] + report.ROW_COLS)
ok_keys = {k for k, r in RUNS.items() if r.get("status") == "ok"}
ROWS = ROWS[ROWS.key.isin(ok_keys)].drop_duplicates(["key", "metric"], keep="last")
DF = ROWS[report.ROW_COLS].reset_index(drop=True)
assert DF.empty or ((DF.fold == 117) & (DF.role == "val")).all(), "only validation rows of fold 117 are written"
if not cfg.quick and len(DF):
    report.show(GG.population_check(DF))
META = dict(
    seeds=[GG.SCREEN_SEED], fold=FOLD, val=P["val"], quick=cfg.quick, threads=cfg.threads, search_tasks=list(SEARCH_TASKS),
    report_tasks=list(REPORT_TASKS),
    plan_seeds={t: PLANS[t]["seed"] for t in PLANS}, n_base={t: PLANS[t]["n_base"] for t in PLANS},
    complete_bases={t: len(GG.complete_bases(PLANS[t], RUNS)) for t in PLANS},
    search_summary=SEARCH_SUMMARY.reset_index().to_dict("records"), epochs_flag=EPOCH_FLAGS,
    failures=FAIL.to_dict("records") if len(FAIL) else [], memory_probe={k: v for k, v in PROBE.items() if k != "graph_stats"},
    reference_params=REFS, finalists_file=str(OUT / "finalists.json"), perturbation=PERT, control_fits=CONTROL,
    depth_probe=DEPTH, minutes=round((time.time() - T_START) / 60, 1),
    note="validation only (fit 109-115, val 116, seed 100); screened values are not results")
path = report.save_results(DF, OUT, extra=META)
print(f"saved {path} ({len(DF)} rows, {len(ok_keys)} successful runs) | session {META['minutes']} min")
