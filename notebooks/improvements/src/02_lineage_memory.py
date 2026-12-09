# %% [markdown]
# # 02 Lineage memory: target bills read their own earlier versions
#
# **Idea.** Many bills are reintroductions of a bill from one of the three previous Congresses (Krutz 2005;
# Wilkerson, Smith & Stramp 2015 on text-reuse lineage). In the baseline graph a target bill has no edge to any
# history bill, so its predecessor reaches it only through the sponsor, averaged with about 60 other bills.
# We add one incoming relation `precedes` (hbill -> tbill): the top 3 same-chamber history bills by title TF-IDF
# cosine (>= 0.5) plus up to 5 exact title matches. The target bill attends over these predecessors plus a
# learned "no predecessor" sentinel, and each message carries the predecessor's own outcome and cosponsor count
# (the TabR / UniMP idea of a retrieved neighbour's label as message content; RETRO-style memory edges).
# Task 2 reads the updated bill state. Task 1 also gets a path channel "legislator l backed THIS bill before".
#
# **Hypothesis.** 31% of 116 and 38% of 117 law-capable bills exactly match an earlier title, 46% of window
# cosponsors backed the predecessor, and the reported-again rate is 36.5% vs 6.7%. Neither phi nor x_b holds
# this, so `lineage_g3` should beat G3 on validation by more than D_TOL on both tasks.
#
# **A-priori settings.** Everything is copied from G3 LightGCN-feat (TrainConfig and model config of
# `config.FROZEN`, so Task 2 keeps G3's validation-chosen dropout 0.5). The lineage settings K_lin = 3,
# tau = 0.5, max_exact = 5 and d_lin = 64 are fixed before any run, and the TF-IDF uses the TitleSVD settings
# fitted on Congresses <= max(fit_congresses). Nothing is tuned here.
#
# **Ablations.** (a) Degree-preserving shuffle: every target bill keeps its number of lineage edges and their
# attributes, but the sources are random same-chamber history bills. This shows whether the gain comes from true
# lineage. (b) No message passing: PairMLP plus the 3 uniform-alpha lineage counts (Task 1) and the lineage-mean
# adv_label (Task 2). This shows whether attention over learned predecessor states beats plain counts.
# The zero point is the cached G3. Only (b) is trained by default (`RUN_COUNTS_ABLATION`): the notebook rules allow
# one extra trained variant, and (a) costs about 12 minutes; switch on `RUN_SHUFFLE_ABLATION` to add it.

# %%
import copy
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
import improvements.lineage_memory as LM

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                     # True = 2-epoch smoke test
TASKS = ("t1", "t2")
RUN_SHUFFLE_ABLATION = False      # ablation (a), 3 seeds, both tasks (~12 min); off: the notebook rules allow one
                                  # extra trained variant, and (b) is the one that answers "does message passing matter"
RUN_COUNTS_ABLATION = True        # ablation (b), 3 seeds, both tasks (~3 min)
FOLD = 117

cfg = config.RunConfig(mode="simple", tasks=TASKS, seeds=SEEDS, threads=THREADS, quick=QUICK)
cfg = config.apply_env_overrides(cfg)
train.set_threads(cfg.threads)
corpus = data.load_corpus(cfg)
OUT = Path.cwd().resolve() / "results" / "lineage_memory"
print(f"fold {FOLD} | tasks {cfg.tasks} | seeds {cfg.seeds} | threads {cfg.threads}" + (" | QUICK" if cfg.quick else ""))

# %%
NEW = {"lineage_g3": ("LineageG3", "G3+lineage"),
       "lineage_g3_shuffle": ("LineageG3", "G3+lineage (shuffled)"),
       "lineage_pairmlp": ("LineageCountsMLP", "PairMLP+lineage counts")}
ENTRIES = LM.apriori_entries()
for name, (cls, label) in NEW.items():
    models.REGISTRY[name] = ("improvements.lineage_memory", cls)
    models.DISPLAY[name] = label
    config.MODEL_CFG_CLASS[name] = type(ENTRIES[(name, "t1")]["model"])
    for task in ("t1", "t2"):
        config.APRIORI[(name, task)] = ENTRIES[(name, task)]
        config.FROZEN[(name, task)] = copy.deepcopy(ENTRIES[(name, task)])      # FROZEN = APRIORI copy
print(pd.DataFrame([dict(model=n, task=t, model_cfg=type(config.FROZEN[(n, t)]["model"]).__name__,
                         dropout=config.FROZEN[(n, t)]["model"].dropout, lr=config.FROZEN[(n, t)]["train"].lr,
                         batch=config.FROZEN[(n, t)]["train"].batch_bills, tuned_on=config.FROZEN[(n, t)]["model"].tuned_on)
                    for n in NEW for t in ("t1", "t2")]).to_string(index=False))

# %% [markdown]
# ## 1. Lineage edges per Congress (descriptive only)
# Share of target bills with at least one lineage edge, with an exact title match, edges per bill, mean cosine.
# Built on the refit graphs (TF-IDF fitted on Congresses <= 116); no labels are read.

# %%
DR = train.fold_data(corpus, FOLD, "refit", 0, cfg)
DV = train.fold_data(corpus, FOLD, "val", 0, cfg)
LIN_STATS = LM.describe_lineage(DR, sorted(DR.graphs))
report.show(LIN_STATS)

# %% [markdown]
# ## 2. Train G3+lineage (3 seeds, Task 1 +stream and Task 2)
# Same protocol as every baseline: fit on 109-115 with early stopping on 116, refit on 109-116 for E* epochs,
# test on 117.

# %%
RESULTS, RUNS = [], {}
for task in cfg.tasks:
    res, runs = LM.run_seeds("lineage_g3", task, cfg, corpus, cfg.seeds, FOLD, "stream" if task == "t1" else "plain")
    RESULTS += res
    RUNS[("lineage_g3", task)] = runs

# %% [markdown]
# ## 3. Leak checks
# Names pass the allowlist; every graph (supervision, validation and test) passes `lineage_check`; the scores of a
# trained model do not change when post-cutoff Congress-k events move (perturbation test, validation Congress 116
# with the validation-fit model and test Congress 117 with the refit model, threads = 1).

# %%
features.assert_allowed(list(LM.LIN_EDGE_ATTRS) + list(LM.LIN_PATH_NAMES) + list(LM.LIN_XB_NAMES) + [LM.LIN_REL_NAME[1]])
for d in (DV, DR):
    key = LM.lineage_context(corpus, max(d.fit_congresses))
    for k in sorted(d.graphs):
        LM.get_lineage(d.graphs[k], key)
        LM.lineage_check(d.graphs[k])
print(f"lineage_check passed on {len(DV.graphs) + len(DR.graphs)} graphs (val fit 109-116, refit 109-117)")
_old = torch.get_num_threads()
torch.set_num_threads(1)
try:
    PERT = []
    for task in cfg.tasks:
        prot = "stream" if task == "t1" else "plain"
        run = RUNS[("lineage_g3", task)][cfg.seeds[0]]
        for k, model, d in ((FOLD - 1, run["fit_val"].model, DV), (FOLD, run["fit_test"].model, DR)):
            out = checks.perturbation_test(model, d, corpus, k, task, prot)
            PERT.append(dict(task=task, congress=k, days=[o["day"] for o in out], bills=sum(o["bills"] for o in out),
                             ok=all(o["ok"] for o in out)))
finally:
    torch.set_num_threads(_old)
report.show(pd.DataFrame(PERT))
assert all(p["ok"] for p in PERT)

# %% [markdown]
# ## 4. Ablations
# (a) shuffled lineage sources (same edge counts and attributes); (b) PairMLP with plain lineage counts.

# %%
ABL = []
if RUN_SHUFFLE_ABLATION:
    for task in cfg.tasks:
        ABL += LM.run_seeds("lineage_g3_shuffle", task, cfg, corpus, cfg.seeds, FOLD, "stream" if task == "t1" else "plain")[0]
if RUN_COUNTS_ABLATION:
    for task in cfg.tasks:
        ABL += LM.run_seeds("lineage_pairmlp", task, cfg, corpus, cfg.seeds, FOLD, "stream" if task == "t1" else "plain")[0]

# %% [markdown]
# ## 5. Results next to the cached baselines (fold 117, 3 seeds)

# %%
DF = report.results_frame(RESULTS + ABL, corpus)
REF = pd.read_csv(LM.REFERENCE_DIR / "results.csv")
ALL = pd.concat([REF, DF], ignore_index=True)
for task in cfg.tasks:
    report.show(report.comparison_table(ALL, task, FOLD, 0), f"\n{task}: validation 116 / test 117")
report.show(LM.new_hits_table(RESULTS + ABL, models.DISPLAY), "\nTask 1 test 117 Hit@20, new vs returning legislators")
report.show(LM.has_pred_split(RESULTS + ABL, DR, FOLD), "\nTest 117 split by has-predecessor (descriptive)")

# %% [markdown]
# ## 6. Ablation: what isolates the lineage read
# G3 (cached, zero point) vs G3+lineage vs the shuffled sources vs PairMLP (cached) vs PairMLP+lineage counts.

# %%
MAIN = {"t1": "Recall@20", "t2": "AUROC"}
rows = []
for task in cfg.tasks:
    d = ALL[(ALL.task == task) & (ALL.fold == FOLD) & (ALL.t0 == 0) & (ALL.metric == MAIN[task])]
    d = d[d.protocol == ("stream" if task == "t1" else "plain")]
    for name in ("lightgcn", "lineage_g3", "lineage_g3_shuffle", "pair_mlp", "lineage_pairmlp"):
        g = d[d.model == name]
        if g.empty:
            continue
        r = dict(task=task, metric=MAIN[task], model=models.DISPLAY.get(name, name), seeds=g.seed.nunique())
        for role in ("val", "test"):
            x = g[g.role == role].value
            r[f"{role} mean"], r[f"{role} sd"] = x.mean(), x.std()
        rows.append(r)
ABL_TABLE = pd.DataFrame(rows).set_index(["task", "metric", "model"])
report.show(ABL_TABLE)

# %% [markdown]
# ## 7. Verdict (validation decides; test is reported, never used to choose)

# %%
VERDICTS = []
for task in cfg.tasks:
    v = LM.verdict(ALL, task, "lineage_g3", FOLD)
    LM.print_verdict(v)
    VERDICTS.append(v)
path = report.save_results(DF, OUT, extra=dict(verdicts=VERDICTS, perturbation=PERT, seeds=list(cfg.seeds),
                                               quick=cfg.quick, threads=cfg.threads))
LIN_STATS.to_csv(OUT / "lineage_stats.csv")
ABL_TABLE.to_csv(OUT / "ablation_table.csv")
print(f"saved {path}")
