# %% [markdown]
# # Idea 03: discrete-time hazard, procedural funnel and cross-task multi-task training on G3
#
# **What.** G3 LightGCN-feat keeps its inputs and encoder, but its bill-advancement head becomes a discrete-time
# hazard model of the time to the first committee report (intervals [0,30], (30,90], (90,180], (180,365], (365, end]).
# The score is P(report <= 180 days), which is exactly the Task-2 label. Bills whose 180-day window runs past the
# Congress end, which Task 2 drops, now enter training with the intervals they were observed for (right-censoring).
# Auxiliary heads also predict the procedural funnel: hearing, markup and any committee report within 180 days, and
# the growth of new cosponsors at 30 and 180 days. The Task-2 model also trains on the Task-1 listwise loss, and
# the Task-1 model trains on the hazard loss, so both share one encoder.
#
# **Where it comes from.** Discrete-time survival / DeepHit (Lee et al., AAAI 2018), the ESMM conversion funnel
# (Ma et al., SIGIR 2018), multi-task recommenders (MMoE, Ma et al., KDD 2018), and the milestone's multi-task item.
#
# **Why it should help.** Task 2 has only about 2-3k positive events across the supervision Congresses, so the shared
# legislator and committee states get little signal beyond x_b. Censored bills, denser funnel targets and the
# other task's loss give the encoder roughly 3-5x more supervision.
#
# **Hypothesis.** Validation AUROC rises by more than 0.01 for Task 2. Task 1 gains less from the hazard auxiliary.
#
# **A-priori settings (not tuned).** Bins (30, 90, 180, 365) at typical committee milestones (DeepHit-style),
# aux_w = 0.3 per auxiliary term, cross_w = 0.25, Huber delta 1, hazard bias initialised at -3 (prior rate).
# Model widths and dropout come from G3's FROZEN entry for the primary task. The train configs are the lightgcn
# APRIORI ones (lr 1e-3, mixed-Congress batches, recency half-life 3).
#
# **Ablation.** Hazard-only (survival head plus censored bills, no funnel and no cross-task loss) against the full
# multi-task model, both on G3 with seeds 0, 1, 2. The cached G3 runs are the zero point.

# %%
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
import improvements.survival_multitask as sm

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# %% [markdown]
# ## Configuration

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                      # True = 2-epoch smoke test
TASKS = ("t1", "t2")               # both: each variant trains on both tasks' data (primary + cross term)

cfg = config.RunConfig(mode="simple", tasks=TASKS, models=(), seeds=SEEDS, threads=THREADS, quick=QUICK,
                       heuristics=False, tabular_refs=False)
cfg = config.apply_env_overrides(cfg)
train.set_threads(cfg.threads)
NB_DIR = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents] if (p / "baselines").is_dir())
REF_CSV = NB_DIR / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
OUT_DIR = NB_DIR / "improvements" / "results" / "survival_multitask"
corpus = data.load_corpus(cfg)
print(f"fold 117 | seeds {cfg.seeds} | threads {cfg.threads}" + (" | QUICK" if cfg.quick else ""))

# %% [markdown]
# ## Register the three variants
# `survival_mt` (Task-2 primary, full multi-task), `survival_hz` (Task-2 primary, hazard plus censored bills only) and
# `survival_t1` (Task-1 primary with the hazard loss as the cross-task term). FROZEN is a copy of APRIORI.

# %%
import copy

for name, (primary, ov, label) in sm.VARIANTS.items():
    models.REGISTRY[name] = ("improvements.survival_multitask", "HazardMTG3")
    models.DISPLAY[name] = label
    config.MODEL_CFG_CLASS[name] = sm.HazardConfig
    g3 = config.FROZEN[("lightgcn", primary)]["model"]
    base = {f: getattr(g3, f) for f in config.LightGCNConfig.__dataclass_fields__}
    for task in ("t1", "t2"):
        config.APRIORI[(name, task)] = dict(model=sm.HazardConfig(**base, **ov),
                                            train=copy.deepcopy(config.APRIORI[("lightgcn", task)]["train"]))
        config.FROZEN[(name, task)] = copy.deepcopy(config.APRIORI[(name, task)])
report.show(pd.DataFrame([dict(model=n, primary=p, **ov, dropout=config.FROZEN[(n, p)]["model"].dropout,
                               tuned_on=config.FROZEN[(n, p)]["model"].tuned_on) for n, (p, ov, _) in sm.VARIANTS.items()]))

# %% [markdown]
# ## Added supervision per Congress
# The targets of the refit (supervision 109-116). Censored bills and funnel positives are training targets only.

# %%
_mc, _ = config.model_config("survival_mt", "t2", "frozen")
_dr = train.fold_data(corpus, 117, "refit", 0, cfg)
TARGETS = sm.build_targets(corpus, _dr, config.fold_plan(117)["sup_refit"], _mc)
report.show(sm.target_summary(TARGETS))

# %% [markdown]
# ## Train
# Validation fit on 109-115 with early stopping on 116, E*, refit on 109-116 for E* epochs, test on 117.
# Three variants x three seeds.

# %%
RESULTS, KEEP = sm.run_all(cfg, corpus)
report.show(sm.fit_table(RESULTS))

# %% [markdown]
# ## Leak checks
# No new input feature. The targets are built from supervision Congresses only, and the model inputs are
# byte-identical to G3's (both asserted inside `fit_mt`). The perturbation test moves every post-cutoff event of
# Congress 116 and rescores with the trained models. Scores must not change.

# %%
for k in _dr.congresses:
    for t, names in _dr.graphs[k].feature_names.items():
        features.assert_allowed(names)
        assert not set(names) & set(sm.AUX_BCE + sm.AUX_REG), "a training target appears among the inputs"
assert set(TARGETS) <= set(config.fold_plan(117)["sup_refit"]) and max(TARGETS) <= 116
torch.set_num_threads(1)
try:
    _pt2 = checks.perturbation_test(KEEP["survival_mt"]["fit_val"].model, KEEP["survival_mt"]["data_val"], corpus, 116, "t2", "plain")
    _pt1 = checks.perturbation_test(KEEP["survival_t1"]["fit_val"].model, KEEP["survival_t1"]["data_val"], corpus, 116, "t1", "stream")
finally:
    torch.set_num_threads(cfg.threads)
print("perturbation test passed:", _pt2, _pt1)

# %% [markdown]
# ## Results next to the cached baselines (fold 117, seeds 0, 1, 2)

# %%
DF = report.results_frame(RESULTS, corpus)
REF = sm.ref_frame(REF_CSV)
ALL = pd.concat([REF, DF], ignore_index=True)
report.show(report.comparison_table(ALL, "t2", 117), "Bill advancement (AUROC; test AP, Recall@20/100/500)")
report.show(report.comparison_table(ALL, "t1", 117, 0), "Cosponsor prediction (Recall@20; test Recall@10, NDCG@20)")
_nl = pd.concat([report.new_legislator_table(RESULTS, r).assign(role=r) for r in ("val", "test")])
if len(_nl):
    report.show(_nl.groupby(["role", "model"])[["new_hit20", "returning_hit20"]].agg(["mean", "std"]),
                "New-legislator Hit@20 (Task-1 model)")

# %% [markdown]
# ## Ablation
# Seed-mean differences against the cached G3 (the zero point): full multi-task minus G3 and hazard-only minus G3
# (Task-2 val AUROC), full minus hazard-only (the funnel and cross-task terms), and the Task-1-primary model minus G3
# (val Recall@20). Decisions use the val columns. The test columns are for information only.

# %%
report.show(sm.ablation_table(ALL))

# %% [markdown]
# ## Verdict
# "PROMISING" only if the validation mean beats the best learned baseline's validation mean by more than D_TOL
# (0.01 AUROC, 0.005 Recall@20).

# %%
VERDICT = sm.verdict(ALL, {"t2": ["survival_mt", "survival_hz"], "t1": ["survival_t1"]})
report.show(VERDICT)
_p = report.save_results(DF, OUT_DIR, extra=dict(idea="03_survival_multitask", seeds=list(cfg.seeds), quick=cfg.quick))
VERDICT.to_csv(OUT_DIR / "verdict.csv", index=False)
sm.target_summary(TARGETS).to_csv(OUT_DIR / "targets_per_congress.csv")
print("saved", _p)
