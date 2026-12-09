# %% [markdown]
# # Idea 04: independent-cascade GNN (coalition momentum)
#
# A two-tower score cannot condition a legislator on the coalition that has already formed around THIS bill.
# This model adds a source-conditioned cascade to G3 LightGCN-feat: from the day-0 seeds (the sponsor and the
# cosponsors on the introduction day), activation spreads in two noisy-OR waves (independent cascade of Kempe,
# Kleinberg and Tardos; Reed-Frost transmission from epidemiology; source-conditioned propagation as in DeepCas
# and NBFNet) over a learned legislator-to-legislator influence matrix P = sigmoid(<A h_m, B h_l> + e_ml w + b),
# built from the G3 legislator states and the history counts of the previous three Congresses.
# For cosponsor prediction the cascade adds gamma * logit(activation) to the G3 score (gamma = 0 is exactly G3).
# For bill advancement, the predicted size and make-up of the coming coalition (a bandwagon signal, Kessler and
# Krehbiel 1996, Fowler 2006) enter the node head as 4 features, and Task 2 is trained jointly with the Task-1
# listwise loss (weight 0.5), so the cascade is supervised by real cosponsorship.
#
# **Hypothesis:** validation Recall@20 > G3 + 0.005, and a Task-2 AUROC gain from the cross-task bridge.
#
# **A-priori settings:** the G3 APRIORI training configs (lr 1e-3, mixed batches, half-life 3); G3's model
# settings (Task 2 keeps G3's FROZEN dropout 0.5, chosen on validation 114-116); rank 32, 2 waves, gamma_0 = 0.1,
# cross_w = 0.5, P initialised at about 0.01 per pair (about 5-10 cosponsors among 440 House candidates in 30 days).
# Nothing here is chosen on a Congress score.
#
# **Ablations:** (b) Task 2 with cross_w = 0 (does the momentum gain come from the Task-1 supervision?), trained
# with 3 seeds. For Task 1 the cascade is isolated by the cached G3 (gamma = 0 is exactly G3). (a) Task 1 with a
# fixed, parameter-free P = row-normalised co-cosponsorship is available behind `RUN_FIXED_P` (off by default: the
# notebook rules allow one extra trained variant).

# %%
import copy
import os
import sys
from pathlib import Path

import pandas as pd
import torch

for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:     # make `import baselines` work from any folder
    if (_p / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p)); break
    if (_p / "notebooks" / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p / "notebooks")); break

from baselines import checks, config, data, features, models, report, train
import improvements.coalition_cascade as cc

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

# %% [markdown]
# ## Configuration

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                      # True = 2-epoch smoke test
TASKS = ("t1", "t2")               # both tasks; the Task-2 joint fit also reads the Task-1 blocks
RUN_FIXED_P = False                # Task-1 fixed-P ablation (~7.5 min). Off: the notebook rules allow one extra trained
                                   # variant (the Task-2 no-aux run); for Task 1, gamma = 0 is exactly the cached G3

cfg = config.RunConfig(mode="simple", tasks=TASKS, t0_list=(0,), t1_protocols=("stream",), seeds=SEEDS,
                       threads=THREADS, quick=QUICK, models=("cascade_g3",))
cfg = config.apply_env_overrides(cfg)
train.set_threads(cfg.threads)
timer = report.Timer()
print(f"fold 117 | tasks {cfg.tasks} | seeds {cfg.seeds}" + (" | QUICK" if cfg.quick else ""))

# %% [markdown]
# ## Model registration
# Three names: the full model, the fixed-P Task-1 ablation and the no-auxiliary-loss Task-2 ablation.

# %%
MAIN, FIXED_P, NO_AUX = "cascade_g3", "cascade_g3_fixedP", "cascade_g3_nox"
for _n, _lab in ((MAIN, "G3+Cascade (04)"), (FIXED_P, "G3+Cascade fixed P (04)"), (NO_AUX, "G3+Cascade no t1 aux (04)")):
    models.REGISTRY[_n] = ("improvements.coalition_cascade", "CascadeG3")
    models.DISPLAY[_n] = _lab
    config.MODEL_CFG_CLASS[_n] = cc.CascadeConfig
_T1_TRAIN = config.APRIORI[("lightgcn", "t1")]["train"]
_T2_TRAIN = config.APRIORI[("lightgcn", "t2")]["train"]
_G3_T2_TUNED = (114, 115, 116)     # dropout 0.5 is G3's FROZEN Task-2 value (validation only)
_NEW = {
    (MAIN, "t1"): dict(model=cc.CascadeConfig(), train=copy.deepcopy(_T1_TRAIN)),
    (MAIN, "t2"): dict(model=cc.CascadeConfig(dropout=0.5, tuned_on=_G3_T2_TUNED), train=copy.deepcopy(_T2_TRAIN)),
    (FIXED_P, "t1"): dict(model=cc.CascadeConfig(learned_P=False), train=copy.deepcopy(_T1_TRAIN)),
    (NO_AUX, "t2"): dict(model=cc.CascadeConfig(dropout=0.5, cross_w=0.0, tuned_on=_G3_T2_TUNED),
                         train=copy.deepcopy(_T2_TRAIN)),
}
for _k, _v in _NEW.items():
    config.APRIORI[_k] = _v
    config.FROZEN[_k] = copy.deepcopy(_v)
report.show(pd.DataFrame([dict(model=k[0], task=k[1], **{f: getattr(v["model"], f) for f in
                                                         ("rank", "waves", "cross_w", "learned_P", "use_momentum", "dropout")})
                          for k, v in _NEW.items()]), "Registered configs:")

# %%
with timer("data"):
    corpus = data.load_corpus(cfg)
print(f"corpus loaded: {corpus.NL} legislators")

# %% [markdown]
# ## Cosponsor prediction: G3 + cascade (3 seeds)
# Same protocol as the baselines (`train.run_model`): fit 109-115, early stopping on 116, refit 109-116, test 117.

# %%
with timer("t1 cascade"):
    T1 = cc.run_seeds(MAIN, "t1", cfg, corpus)

# %% [markdown]
# ## Bill advancement: joint fit with the Task-1 cascade loss (3 seeds)
# Same protocol, with `fit_mt`: each step is a Task-2 batch plus a Task-1 batch, loss = BCE + 0.5 x listwise.

# %%
with timer("t2 cascade joint"):
    T2 = cc.run_seeds(MAIN, "t2", cfg, corpus)

# %% [markdown]
# ## Ablations: no auxiliary Task-1 loss (Task 2, 3 seeds); fixed influence (Task 1) only if `RUN_FIXED_P`

# %%
A1 = dict(results=[], runs={})
if RUN_FIXED_P:
    with timer("t1 fixed P"):
        A1 = cc.run_seeds(FIXED_P, "t1", cfg, corpus)
with timer("t2 no aux"):
    A2 = cc.run_seeds(NO_AUX, "t2", cfg, corpus)

# %% [markdown]
# ## Leak checks
# New feature names pass the allowlist; the perturbation test moves every Congress-116 event dated after a cutoff
# day by +1000 days and asserts bit-identical scores for the bills with that cutoff (trained seed-0 models).

# %%
features.assert_allowed(cc.EDGE_ATTR_NAMES + cc.MOMENTUM_NAMES)
_dv = train.fold_data(corpus, 117, "val", 0, cfg)
for _task, _run in (("t1", T1), ("t2", T2)):
    _m = _run["runs"][cfg.seeds[0]]["fit_val"].model
    torch.set_num_threads(1)
    try:
        _out = checks.perturbation_test(_m, _dv, corpus, 116, _task, "stream" if _task == "t1" else "plain")
    finally:
        torch.set_num_threads(cfg.threads)
    assert all(r["ok"] for r in _out) and sum(r["bills"] for r in _out) > 0
    print(f"perturbation test {_task}: OK on {sum(r['bills'] for r in _out)} bills, cut days {[r['day'] for r in _out]}")
_sd = _dv.graphs[116]._casc[2]
print(f"seeds in Congress 116: {_sd['n_seeds']} kept, {_sd['n_dropped']} outside the chamber pool (dropped)")

# %% [markdown]
# ## What the cascade learned
# gamma (weight of the cascade in the Task-1 score), rho (second-wave damping), sponsor seed weight and the
# edge-attribute weights per seed; then the mean expected number of new cosponsors per Congress (seed 0).

# %%
for _lab, _run in (("Task 1 (cascade_g3)", T1), ("Task 2 joint (cascade_g3)", T2), ("Task 1 fixed P", A1),
                   ("Task 2 no aux", A2)):
    if not _run["runs"]:
        continue
    report.show(cc.learned_table(_run["runs"]), f"\n{_lab}: learned cascade parameters")
_dr = train.fold_data(corpus, 117, "refit", 0, cfg)
_s0 = cfg.seeds[0]
report.show(pd.concat([cc.cascade_summary(T1["runs"][_s0]["fit_val"].model, _dv, [114, 115, 116], "t1"),
                       cc.cascade_summary(T1["runs"][_s0]["fit_test"].model, _dr, [117], "t1")]),
            "\nTask 1: expected cascade size (eligible candidates) vs realised new cosponsors, seed 0")
report.show(pd.concat([cc.cascade_summary(T2["runs"][_s0]["fit_val"].model, _dv, [114, 115, 116], "t2"),
                       cc.cascade_summary(T2["runs"][_s0]["fit_test"].model, _dr, [117], "t2")]),
            "\nTask 2 (joint): mean momentum features per Congress, seed 0")

# %% [markdown]
# ## Results next to the cached baselines (fold 117, 3 seeds)

# %%
RESULTS = T1["results"] + T2["results"] + A1["results"] + A2["results"]
with timer("bootstrap"):
    DF = report.results_frame(RESULTS, corpus)
REF = pd.read_csv(corpus.root / "notebooks" / "baselines_results" / "reference_fold117_3seeds" / "results.csv")
DF_ALL = pd.concat([REF, DF], ignore_index=True)
report.show(report.comparison_table(DF_ALL, "t1", 117, 0), "\nCosponsor prediction, fold 117, t0 = 0: Recall@20")
report.show(report.comparison_table(DF_ALL, "t2", 117), "\nBill advancement, fold 117: AUROC")
for _role in ("val", "test"):
    _nl = report.new_legislator_table(T1["results"] + A1["results"], role=_role)
    report.show(_nl.groupby("model")[["new_hit20", "returning_hit20"]].agg(["mean", "std"]),
                f"\nHit@20 for new vs returning legislators ({_role})")

# %% [markdown]
# ## Ablation: what isolates the cascade
# Task 1: learned influence vs fixed co-cosponsorship influence vs G3 (gamma = 0) and PairMLP. Task 2: joint
# cascade momentum vs momentum without the Task-1 loss vs G3 and the strongest tabular reference.

# %%
report.show(cc.seed_table(DF_ALL, [MAIN] + ([FIXED_P] if RUN_FIXED_P else []) + ["lightgcn", "pair_mlp"], "t1"),
            "Task 1 (mean +- sd over seeds)")
report.show(cc.seed_table(DF_ALL, [MAIN, NO_AUX, "lightgcn", "pair_mlp", "TabGBDT"], "t2"), "\nTask 2 (mean +- sd over seeds)")

# %% [markdown]
# ## Verdict
# PROMISING only if the validation seed mean beats the best learned baseline's validation mean by more than
# config.D_TOL (0.005 Recall@20, 0.01 AUROC). Test numbers are reported, never used to decide.

# %%
VERDICT = {}
for _task in ("t1", "t2"):
    VERDICT[_task] = cc.verdict(DF_ALL, MAIN, _task)
    report.show(VERDICT[_task])
for _task in ("t1", "t2"):
    report.show(cc.verdict(DF_ALL, MAIN, _task, ref_models=["lightgcn"]), f"\n{_task}: vs G3 (gamma = 0, the model it extends)")
OUT_DIR = corpus.root / "notebooks" / "improvements" / "results" / "coalition_cascade"
report.save_results(DF, OUT_DIR, timer, extra=dict(config=config.config_dict(cfg), idea="04_coalition_cascade",
                                                  verdict={t: v.decision.iloc[0] for t, v in VERDICT.items()}))
report.show(timer.table(), f"\nsaved {OUT_DIR / 'results.csv'}")
