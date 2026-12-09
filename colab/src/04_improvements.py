# %% [markdown]
# # 04 · Improvements
#
# The baselines (notebook 03) left one question: GNNs beat the same model without message passing (PairMLP) by
# less than 0.015. A better propagation rule was unlikely to help. So we asked instead: **what information is the
# graph not giving the model?**
#
# This notebook follows that question through three ideas:
# 1. **Lineage memory** (adopted): link each bill to its own earlier versions.
# 2. **Prefix training** (adopted): train on every prefix of a bill's cosponsor sequence, not only day 0.
# 3. Two ideas that did not help, and what they taught us: a **GraphGym design search** and **rank-transformed
#    features**.
#
# By default everything loads saved 3-seed results and the live demos take about a minute. Set
# `RUN_TRAINING = True` to retrain (about 40 minutes per seed on a free Colab CPU).

# %% include _setup

# %%
# @title Options { display-mode: "form" }
RUN_TRAINING = False  # @param {type:"boolean"}
SEEDS = "0"  # @param ["0", "0,1,2"]
QUICK = False  # @param {type:"boolean"}

os.environ["BASELINES_QUICK"] = "1" if QUICK else "0"
os.environ["BASELINES_SEEDS"] = SEEDS
import improvements.colab_tour as T
from baselines import config, data, train

T.setup_display()
CFG = config.apply_env_overrides(config.RunConfig(mode="simple", tasks=("t1",)))   # Task 1 training config
train.set_threads(CFG.threads)
print(f"RUN_TRAINING {RUN_TRAINING} | seeds {CFG.seeds} | quick {CFG.quick} | threads {CFG.threads}")
T.show(T.training_runtime(), "\nMeasured training time of the RUN_TRAINING steps (laptop, 8 threads, from the saved runs)")

# %% [markdown]
# ## 1. The diagnosis
#
# The saved baselines (3 seeds). The best baseline on validation is HeteroSAGE for cosponsor prediction and R-GCN
# for advancement.

# %%
T.show(T.baseline_table("t1"), "Task 1, cosponsor prediction: Recall@20 (+stream)")
T.show(T.baseline_table("t2"), "\nTask 2, bill advancement: AUROC")

# %% [markdown]
# PairMLP is the same model with zero message-passing layers. Every GNN beats it by less than 0.015: the signal is
# in the pair features and the bill features, not in the propagation.

# %%
T.show(T.message_passing_gap(), "GNN minus PairMLP (3-seed means)")

# %% [markdown]
# ## 2. Lineage memory
#
# **What was missing.** Many bills are reintroductions of an earlier bill, often with the same title and sponsor.
# In the baseline graph a new bill has no edge to any earlier bill.
#
# **What we added** (`lineage_memory.py`): a new edge type, *earlier bill → new bill*. Candidates are same-chamber
# bills of the three previous Congresses; edges go to the 3 most similar titles (TF-IDF cosine ≥ 0.5) plus exact
# title matches. Each edge has 8 features (similarity, exact match, same sponsor, ...).
#
# **How the model uses it.** The new bill attends over its predecessors, whose features include whether they
# advanced. For cosponsor prediction it also counts, for each candidate, how often they backed a predecessor.
#
# The cell below builds these edges for Congresses 116 and 117.

# %%
with T.quiet():
    corpus = data.load_corpus(CFG)
    DEMO = T.lineage_demo(corpus, ks=(116, 117), fit_max=116)
T.show_lineage_stats(DEMO)

# %% [markdown]
# About half of new bills have at least one predecessor. Three examples from Congress 117 (the last column uses
# the new bill's eventual cosponsors, so it is descriptive only; the model never sees it):

# %%
T.show_examples(DEMO, k=117)

# %% [markdown]
# Over all of Congress 117: the share of a new bill's eventual cosponsorships that come from a predecessor's
# backer, against random predecessors (a shuffled control).

# %%
T.show(T.backing_share(DEMO, k=117), "Congress 117: eventual cosponsorships by a backer of a predecessor")

# %% [markdown]
# ### Results

# %%
T.show(T.lineage_results(), "Task 1, fold 117 (+stream), 3 seeds")
T.show(T.lineage_t2(), "\nTask 2, fold 117, 3 seeds (not adopted: validation decides)")

# %% [markdown]
# **The ablation.** PairMLP + lineage counts adds only the plain "backed the earlier version" counts, with no
# message passing and no attention.

# %%
T.show(T.ablation_2x2(), "Validation 116 Recall@20, 3 seeds")

# %% [markdown]
# Lineage adds about +0.04 with or without message passing; message passing adds about +0.005 either way. The gain
# comes from the new information, and a cheap test (raw counts in PairMLP) predicted it.
#
# ### Retrain (only with `RUN_TRAINING = True`)

# %%
# @title Retrain G3 + lineage { display-mode: "form" }
ALSO_COUNTS_ABLATION = True  # @param {type:"boolean"}
LIN_FRESH = None
if RUN_TRAINING:
    LIN_FRESH, LIN_TABLE = T.retrain_lineage(CFG, corpus, ALSO_COUNTS_ABLATION)
    T.show(LIN_TABLE, "\nFresh vs cached, Task 1 Recall@20" + (" (QUICK: not comparable)" if CFG.quick else ""))
else:
    print("RUN_TRAINING is False: showing the cached results only.")

# %% [markdown]
# ## 3. Prefix training
#
# **Idea** (GraphRNN, lecture 18): train on every prefix of a sequence. A bill's cosponsor list is a sequence in
# time, but the baseline uses each training bill once, at day 0.
#
# **What changes.** Each training bill gives one example per prefix day t ∈ {0, 7, 14, 30}: given everything known
# at day t, who joins in the next 30 days? Members who already joined are removed from the pool. Day-0 examples
# keep half of the loss, and evaluation is still at day 0 only.

# %%
PS_STATS = T.prefix_stats()
T.show(PS_STATS, "Prefix examples of the supervision Congresses 109-115 (per example = per bill at that prefix)")
print(f"\nAll prefixes together: {PS_STATS.attrs['total_ratio']:.1f}x the day-0 training examples; "
      f"day 0 carries {PS_STATS.attrs['day0_share']:.0%} of the weighted loss.")

# %% [markdown]
# Later prefixes have fewer positives, so day 0 keeps half of the loss.
#
# **Results.** A change is adopted only if it beats lineage by more than 0.005 on **both** validation Congresses
# (116 and 115); section 4 explains why.

# %%
T.show(T.prefix_comparison(), "Task 1 Recall@20, 3 seeds (d = seed-paired difference vs G3 + lineage)")

# %% [markdown]
# The adopted variant gains +0.006 (val 116), +0.011 (val 115) and +0.006 (test). Adding only day 7 barely helps
# and training on day 7 alone hurts, so the gain comes from the longer prefixes: support keeps growing after the
# first week. The gain is small (below our 0.01 detectable effect), but all 9 seed-paired differences are positive:

# %%
PAIRS = T.prefix_seed_pairs("pfx_d4_bal")
T.show(PAIRS, "Seed-paired Recall@20 differences, prefix training minus G3 + lineage")
n_pos = int((PAIRS.drop(columns="mean") > 0).sum().sum())
print(f"\n{n_pos} of {PAIRS.drop(columns='mean').size} paired differences are positive; "
      f"paired bootstrap on val 116: {T.prefix_ci()}")

# %% [markdown]
# ### Retrain (only with `RUN_TRAINING = True`)
#
# The heaviest step of the notebook: several times the laptop times below on a 2-core Colab runtime.

# %%
T.show(T.prefix_runtime(), "Measured seconds per run (laptop, 8 threads)")
PFX_TABLE = None
if RUN_TRAINING:
    PFX_FRESH, PFX_TABLE = T.retrain_prefix(CFG, corpus, LIN_FRESH)
    T.show(PFX_TABLE, "\nFresh vs cached, Task 1 Recall@20" + (" (QUICK: not comparable)" if CFG.quick else ""))
else:
    print("RUN_TRAINING is False: showing the cached results only.")

# %% [markdown]
# ## 4. What did not help (1): GraphGym design search
#
# Our first tuning (one setting at a time, about 85 runs) found a flat validation surface. To check whether we had
# searched the wrong space, we ran GraphGym's controlled random search (lecture 19) over 9 design choices
# (aggregation, normalisation, dropout, activation, depth, pre/post layers, skip connections, learning rate). All
# designs were held to HeteroSAGE's parameter budget, and screening used a separate seed (100).

# %%
T.show(T.gym_search_summary(), "Screening search")
T.show(T.gym_rank_table(), "\nBest and worst value per dimension (mean rank inside its groups; 1 = best)")

# %%
T.gym_rank_plot()

# %% [markdown]
# Skip connections ranked first on both tasks, as in the lecture. Dropout 0 and batch norm ranked last on
# cosponsor prediction: our models were not under-fitting.
#
# **Confirmation** of the best designs on seeds 0-2 and both validation Congresses:

# %%
T.show(T.gym_confirmation("t1"), "Task 1 Recall@20, seeds 0-2")
T.show(T.gym_confirmation("t2"), "\nTask 2 AUROC, seeds 0-2 (tolerance 0.01)")
WC = T.winners_curse()
print(f"\nTask 1, GymHGNN F1 + rank map vs G3 + lineage: val 116 {WC['val 116']:+.4f}, "
      f"val 115 {WC['val 115']:+.4f}, test 117 {WC['test 117']:+.4f}")

# %% [markdown]
# The best cosponsor design beat lineage by +0.006 on validation 116, just above the tolerance, but only +0.003 on
# validation 115 and **0.011 lower on test**: the winner's curse of picking the best of several candidates on one
# validation set. From then on, a change had to pass on **both** validation Congresses. Nothing passed on
# advancement.
#
# The search took about 5 hours on a laptop, so this notebook only shows its saved results.

# %% [markdown]
# ## 5. What did not help (2): rank-transformed features
#
# Tree models only use the order of feature values; neural networks are sensitive to skew and outliers. That
# could explain why trees match our GNNs on advancement. So we replaced z-scoring with a rank map (lecture 16):
# each feature goes through its empirical distribution, fitted on training Congresses only, to a standard normal.

# %%
T.show(T.rank_map_demo(corpus), "Most skewed rank-mapped features, Congress 116 (fit on 109-115)")
T.rank_map_hist(corpus, "sp_eb_rate", "tbill")

# %% [markdown]
# The rank map removes the skew, but every model moved by a few thousandths at most. The trees are bit-identical,
# as they must be, which confirms the transform is correct: **input scaling was not the bottleneck.**

# %%
T.show(T.rank_map_results(), "Validation 116: z-score vs rank map (paired over seeds 0-2)")
T.show(T.gbdt_invariance(), "\nInvariance check: TabGBDT validation AUROC per seed")

# %% [markdown]
# ### Retrain (only with `RUN_TRAINING = True`)

# %%
if RUN_TRAINING:
    print(f"measured: {T.rank_map_runtime():.0f} s per seed on a laptop (8 threads)")
    T.show(T.retrain_rank_map(corpus, CFG.seeds, CFG.quick, CFG.threads),
           "R-GCN + rank map, validation 116 AUROC" + (" (QUICK: not comparable)" if CFG.quick else ""))
else:
    print("RUN_TRAINING is False: showing the cached results only.")

# %% [markdown]
# ## 6. Final leaderboard
#
# Validation decides; test is reported.

# %%
T.show(T.leaderboard("t1"), "Task 1, cosponsor prediction: Recall@20 (+stream)")
T.show(T.leaderboard("t2"), "\nTask 2, bill advancement: AUROC")

# %% [markdown]
# On cosponsor prediction the final model (lineage + prefix training) reaches Recall@20 0.459 on test, against
# 0.393 for the best baseline: its top 20 holds almost half of a bill's future cosponsors. On advancement nothing
# beat R-GCN on validation.
#
# **Takeaways**
# - Look for a missing signal in the data first. Lineage worked because half of new bills have a predecessor whose
#   backers come back.
# - New information beat new machinery: ideas that re-encoded what the features already carried added almost
#   nothing.
# - A cheap test (raw counts in PairMLP) predicted the gain in minutes.
# - One validation Congress is not enough: require a gain on two.

