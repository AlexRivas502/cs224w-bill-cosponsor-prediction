# %% [markdown]
# # 01 Boosted residual: GBDT-anchored residual GNN with Congress-cross-fitted offsets
#
# **Idea.** A gradient-boosted tree model gives a fixed logit offset for every scored item: a target bill for
# bill advancement (Task 2), an eligible (bill, legislator) pair for cosponsor prediction (Task 1). The GNN only
# learns the residual, `logit = offset + head(...)`. Its last head layer starts at zero, so training starts
# exactly at the GBDT. This comes from BGNN (Ivanov & Prokhorenkova, ICLR 2021) and from stacking with
# cross-fitting (double ML, Chernozhukov et al. 2018): each supervision Congress gets its offset from a GBDT
# that never saw its labels. Trees model sharp interactions in `x_b` and `phi` that the 128-unit NodeHead and the
# 32-unit pair MLP have to relearn from scratch. With the trees as the anchor, every gradient goes to what they
# miss, and that is a clean test of whether message passing adds anything beyond the tabular bar.
#
# **Hypothesis.** The G3 residual beats G3 LightGCN-feat (and the best learned baseline) by more than `D_TOL`
# on the validation Congress 116: AUROC +0.01 for advancement, Recall@20 +0.005 for cosponsorship.
#
# **A-priori settings.** Task 2 GBDT: exactly TabGBDT (`heuristics.t2_tabular`: 300 iterations, lr 0.05,
# 31 leaves, early stopping on 10%, seed 0), offsets leave-one-Congress-out. Task 1 GBDT: 300 iterations,
# lr 0.1, 31 leaves, l2 1.0, no early stopping, seed 0. It is trained on all positives plus 5% of eligible
# negatives weighted 20, and cross-fitted by Congress parity. Residual models: the G3 / PairMLP
# APRIORI configs with the G3 training config (t1 lr 1e-3, batch 256; t2 lr 1e-3, batch 1024; mixed Congresses,
# recency half-life 3), `offset_scale = 1`. Nothing is tuned (`tuned_on = ()`).
#
# **Ablation.** The same offsets with a PairMLP residual (0 message-passing layers, `boosted_pair`) against the G3
# residual (`boosted_g3`), 3 seeds, on validation. The GBDT offset alone is the zero point.

# %%
import sys
import time
from pathlib import Path

import pandas as pd
import torch

for _p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:     # make `import baselines` work from any folder
    if (_p / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p)); break
    if (_p / "notebooks" / "baselines" / "__init__.py").exists():
        sys.path.insert(0, str(_p / "notebooks")); break

import baselines
from baselines import checks, config, data, features, models, report, train
import improvements.boosted_residual as br

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)
ROOT = Path(baselines.__file__).resolve().parents[2]
REF_DIR = ROOT / "notebooks" / "baselines_results" / "reference_fold117_3seeds"
OUT_DIR = ROOT / "notebooks" / "improvements" / "results" / "boosted_residual"

# %% [markdown]
# ## Configuration

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                      # True = 2-epoch smoke test (Senate-only Task-1 blocks)
TASKS = ("t2", "t1")
MODELS = ("boosted_g3", "boosted_pair")
FOLD = config.SIMPLE_FOLD          # 117: supervise 109-115, validate 116, refit 109-116, test 117

cfg = config.RunConfig(mode="simple", tasks=TASKS, models=MODELS, seeds=SEEDS, threads=THREADS, heuristics=False,
                       tabular_refs=False, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
train.set_threads(cfg.threads)
assert not cfg.locked_118 and cfg.folds() == [FOLD]
timer = report.Timer()
print(f"fold {FOLD} | tasks {cfg.tasks} | models {cfg.models} | seeds {cfg.seeds}" + (" | QUICK" if cfg.quick else ""))

# %% [markdown]
# ## Register the two residual models
# Both use the G3 training config so that the ablation changes only the encoder (diffusion vs none).

# %%
models.REGISTRY["boosted_g3"] = ("improvements.boosted_residual", "BoostedResidualG3")
models.REGISTRY["boosted_pair"] = ("improvements.boosted_residual", "BoostedResidualPair")
models.DISPLAY["boosted_g3"] = "B1 GBDT + G3 residual"
models.DISPLAY["boosted_pair"] = "B0 GBDT + PairMLP residual"
models.DISPLAY[br.OFFSET_NAME] = "GBDT offset alone"
config.MODEL_CFG_CLASS["boosted_g3"] = br.BoostedG3Config
config.MODEL_CFG_CLASS["boosted_pair"] = br.BoostedPairConfig
_TRAIN = {"t1": config.APRIORI[("lightgcn", "t1")]["train"], "t2": config.APRIORI[("lightgcn", "t2")]["train"]}
for _t in ("t1", "t2"):
    config.APRIORI[("boosted_g3", _t)] = dict(model=br.BoostedG3Config(), train=_TRAIN[_t])
    config.APRIORI[("boosted_pair", _t)] = dict(model=br.BoostedPairConfig(), train=_TRAIN[_t])
    for _m in ("boosted_g3", "boosted_pair"):
        config.FROZEN[(_m, _t)] = dict(model=config.APRIORI[(_m, _t)]["model"], train=config.APRIORI[(_m, _t)]["train"])
        assert config.FROZEN[(_m, _t)]["model"].tuned_on == ()
print(pd.DataFrame([dict(model=m, task=t, **{k: v for k, v in config.config_dict(config.APRIORI[(m, t)]["train"]).items()
                                            if k in ("lr", "batch_bills", "max_epochs", "mix_congresses", "sup_half_life")})
                    for m in MODELS for t in ("t1", "t2")]).to_string(index=False))

# %% [markdown]
# ## Data and GBDT offsets (the zero point)
# Builds the fold data (cached), then the cross-fitted offsets for the validation fit (supervision 109-115,
# Congress 116 scored by a GBDT on 109-115) and the refit (109-116, Congress 117 scored by a GBDT on 109-116).
# The offsets are cached under `data/cache/baselines/improvements/` and reused by every seed. For advancement the
# validation and test offsets are the same model as TabGBDT, so their AUROC should match the reference row.

# %%
with timer("corpus"):
    corpus = data.load_corpus(cfg)
with timer("fold data + GBDT offsets"):
    OFF_RES, OFF_TIME = br.offset_results(corpus, cfg, FOLD)
report.show(OFF_TIME, "Offset build time (s)")
OFF_DF = report.results_frame(OFF_RES, corpus)
report.show(br.offset_table(OFF_DF), "GBDT offset alone (zero point)")
REF = pd.read_csv(REF_DIR / "results.csv")
if "t2" in cfg.tasks:
    _tab = pd.DataFrame({role: {"GBDT offset": br.seed_stats(OFF_DF, "t2", br.OFFSET_NAME, role)[0],
                                "TabGBDT (reference, 3 seeds)": br.seed_stats(REF, "t2", "TabGBDT", role)[0]}
                         for role in ("val", "test")})
    report.show(_tab.round(4), "Task 2 AUROC: offset vs TabGBDT (same GBDT, should agree)")

# %% [markdown]
# ## Train the residual models (3 seeds, both tasks)
# Same protocol as `train.run_models`: fit on 109-115 with early stopping on 116, refit on 109-116 for E* epochs,
# test on 117.

# %%
with timer("train residual models"):
    RESULTS, TRAINED = br.run_all(cfg.models, cfg, corpus, FOLD)
RESULTS = OFF_RES + RESULTS
report.show(report.fit_table([r for r in RESULTS if r.model != br.OFFSET_NAME]), "Fits (validation and test)")

# %% [markdown]
# ## Leak checks
# The GBDT feature names must pass the allowlist, the offsets must be out-of-fold (asserted when they are built),
# and scores of a trained model must not move when every post-cutoff event moves by +1000 days. The model-level
# test reads the stored offsets, so a second test re-derives the evaluation offsets from the perturbed corpus.

# %%
with timer("leak checks"):
    DV = train.fold_data(corpus, FOLD, "val", 0, cfg)
    DR = train.fold_data(corpus, FOLD, "refit", 0, cfg)
    if "t1" in cfg.tasks:
        features.assert_allowed(br.t1_feature_names(DV))
    features.assert_allowed(DV.graphs[DV.congresses[0]].feature_names["tbill"])
    prov = [br.assert_provenance(br.get_offsets(d, t, "stream" if t == "t1" else "plain")) for d in (DV, DR) for t in cfg.tasks]
    br.assert_no_locked(RESULTS, (DV, DR))
    pert = []
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for t in cfg.tasks:
            prot = "stream" if t == "t1" else "plain"
            pert += [dict(check="model scores", task=t, **x)
                     for x in checks.perturbation_test(TRAINED[("boosted_g3", t)], DV, corpus, FOLD - 1, t, prot)]
    finally:
        torch.set_num_threads(old)
    for t in cfg.tasks:
        pert += [dict(check="GBDT offsets", **x) for x in br.offset_perturbation_check(DV, corpus, FOLD - 1, t)]
report.show(pd.DataFrame(prov), "Offset provenance (out-of-fold, no 118)")
report.show(pd.DataFrame(pert), "Perturbation tests on validation Congress 116 (all passed)")

# %% [markdown]
# ## Results next to the baselines
# The cached reference (3 seeds) plus the new rows. Validation is the `val` column; the test column is for
# reporting only.

# %%
DF = report.results_frame(RESULTS, corpus)
ALL = pd.concat([REF, DF], ignore_index=True)
for t in cfg.tasks:
    report.show(report.comparison_table(ALL, t, FOLD, 0), f"\n{'Task 1 cosponsor prediction' if t == 't1' else 'Task 2 bill advancement'}, fold {FOLD}")

# %% [markdown]
# ## Ablation: does message passing add anything beyond the trees?
# `B1 - B0` isolates message passing (same offsets, same training, G3 diffusion vs none); both are compared to
# the GBDT offset alone and to the plain G3 / PairMLP. New-legislator Hit@20 is shown for the new models.

# %%
for t in cfg.tasks:
    names = [br.OFFSET_NAME, "boosted_pair", "boosted_g3", "pair_mlp", "lightgcn"] + (["TabGBDT"] if t == "t2" else [])
    report.show(br.ablation_table(ALL, t, names), f"\n{t}: headline metric, mean +- sd over seeds")
    g3v, pv = br.seed_stats(DF, t, "boosted_g3", "val")[0], br.seed_stats(DF, t, "boosted_pair", "val")[0]
    print(f"{t}: message passing beyond the GBDT (B1 - B0) on validation: {g3v - pv:+.4f} (tolerance {config.D_TOL[t]})")
if "t1" in cfg.tasks:
    NL = report.new_legislator_table(RESULTS, "test")
    report.show(NL.groupby("model")[["new_hit20", "returning_hit20", "new_positives"]].mean().round(4),
                "\nTask 1 test: Hit@20 on positives from new vs returning legislators (mean over seeds)")

# %% [markdown]
# ## Verdict
# Validation only: PROMISING if the validation seed mean beats the best learned baseline's validation mean by
# more than `config.D_TOL[task]` (0.01 AUROC, 0.005 Recall@20). The gain over G3 is shown as well.

# %%
VERDICT = pd.DataFrame([br.verdict(DF, REF, t, m) for t in cfg.tasks for m in cfg.models])
report.show(VERDICT.set_index(["task", "model"]), "Verdict")
for _, v in VERDICT.iterrows():
    print(f"{v.task} {models.DISPLAY[v.model]}: val {v.val} vs {v.best_baseline} {v.best_val} "
          f"(diff {v.val_diff:+.4f}, test diff {v.test_diff:+.4f}) -> {v.decision}")
path = report.save_results(DF, OUT_DIR, timer, extra=dict(verdict=VERDICT.to_dict("records"), seeds=list(cfg.seeds),
                                                          quick=cfg.quick, offsets=OFF_TIME.to_dict("records")))
print(f"saved {path}")
report.show(timer.table(), "Timing")
