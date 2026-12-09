# %% [markdown]
# # 03 · Improvements: what was the graph not telling the model?
#
# CS224W final project: *Predicting Bill Advancement and Cosponsorship with Graph Deep Learning* (Andrew Lawlor,
# Alex Rivas).
#
# This notebook is a guided tour of the improvements in the report (sections 4, 5.3, 6.4, 7.4 and 8). It starts
# where the baselines (notebook 02) ended: graph neural networks beat the same model **without** message passing
# (PairMLP) by less than 0.01 on both tasks. So the useful question was not "which GNN is best?" but **"what
# information is the graph not giving the model?"**
#
# **What you will see.**
# 1. **The diagnosis**: the baseline tables and the small PairMLP-vs-GNN gap.
# 2. **The winner, step A: lineage memory.** Many bills are reintroductions of an earlier bill. We add a new
#    relation from each earlier version to the new bill. A live demo builds these edges for Congress 117 and shows
#    real examples.
# 3. **The winner, step B: prefix supervision.** Train on every prefix of a bill's cosponsor sequence (the
#    GraphRNN idea), not only on day 0.
# 4. **Instructive non-win 1: the GraphGym design-space search.** A careful architecture search found a design that
#    looked better on one validation Congress and was worse on test: the winner's curse. It is the reason we
#    tightened our adoption rule.
# 5. **Instructive non-win 2: rank-transformed features.** A feature-augmentation idea that changed nothing,
#    with a built-in correctness check (gradient-boosted trees must not move).
# 6. **The final leaderboard** for both tasks, and 7. **the lessons.**
#
# **Why these three ideas.** Lineage plus prefix training is the final model. The two non-wins are the clearest
# examples of the report's two methodological points: how we tuned hyperparameters (and why one validation
# Congress is not enough), and which feature augmentations help (new information) and which do not (re-encoding
# information the model already has). The other ideas we tried are listed in `notebooks/improvements/README.md`.
#
# **The protocol (same as the baselines).** Fold 117: fit on Congresses 109-115, validate on 116, refit on 109-116,
# test once on 117. From round 3 on, a second validation Congress, 115 (fit on 109-114), guards every decision.
# Task 1 (cosponsor prediction) is scored by Recall@20 over the full eligible pool at day 0, with the same-Congress
# pair features ("+stream"). Task 2 (bill advancement) is scored by AUROC. **Validation decides; test is reported.**
#
# **How to use it.** Run the setup, then *Runtime > Run all*. With `RUN_TRAINING = False` (the default) every table
# comes from the saved 3-seed results in the repository and the two live demos take a few minutes at most (under
# a minute on a laptop with warm caches). With `RUN_TRAINING = True` the notebook also retrains the key models
# with the experiment modules' own functions and shows the fresh numbers next to the saved ones. That takes about
# 12 minutes per seed on an 8-core laptop and several times longer on the 2 cores of a free Colab runtime (the
# options cell prints the measured times).
# `QUICK = True` trains for 2 epochs on Senate bills only: a smoke test whose numbers mean nothing.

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
# ## 1. The diagnosis: message passing adds little
#
# These are the cached baselines of notebook 02 (3 seeds, mean +- sd). The best baseline is chosen on validation:
# HeteroSAGE for cosponsor prediction, R-GCN for advancement. Every improvement below is compared with it.

# %%
T.show(T.baseline_table("t1"), "Task 1, cosponsor prediction: Recall@20 (+stream)")
T.show(T.baseline_table("t2"), "\nTask 2, bill advancement: AUROC")

# %% [markdown]
# The table below isolates message passing. **PairMLP is the same model as the GNNs, with the same encoders, heads
# and 22 pair features, but with zero message-passing layers.** Every GNN beats it by less than 0.015 on validation.
# On cosponsor prediction most of the signal already sits in the hand-built pair features (who usually backs this
# sponsor, who backed the bill on day 0); on advancement it sits in the bill's own features (TabGBDT, a tree model
# with no graph, is within 0.012 AUROC of R-GCN).
#
# So a better propagation rule was unlikely to help. The question became: **is there a strong signal that the
# graph does not contain at all?**

# %%
T.show(T.message_passing_gap(), "GNN minus PairMLP (3-seed means)")

# %% [markdown]
# ## 2. The winner, step A: lineage memory (report section 4.3)
#
# **The missing signal.** Many bills are reintroductions: the same idea, often with the same title and the same
# sponsor, introduced again in a later Congress. In our baseline graph a new bill has **no edge to any earlier
# bill**. Its predecessor can only reach it indirectly, through the sponsor, averaged with the sponsor's other
# bills. Political scientists know reintroduction well; our graph was hiding it.
#
# **How the edges are built** (`notebooks/improvements/lineage_memory.py`, `build_lineage`):
# - a new relation *history bill -> target bill* ("precedes");
# - candidates: bills of the **same chamber** from the **three previous Congresses** only;
# - edges: the **top 3 by title cosine similarity** (TF-IDF over words and word pairs, cosine >= 0.5) plus up to 5
#   **exact title matches**;
# - **8 edge features**: cosine, exact match, same sponsor, same sponsor party, how many Congresses back (one-hot,
#   3 columns), same bill type.
#
# **How the model reads them** (`LineageG3`, on top of G3 LightGCN-feat):
# 1. **Attention over predecessors.** Each predecessor is encoded from its own node features, which include
#    **whether it was reported** and how many cosponsors it ended with, plus the edge features. The new bill attends
#    over its predecessors and a learned **"no predecessor" slot**, and adds the result to its embedding. The
#    predecessor's outcome travels *inside the message*.
# 2. **"Backed the earlier version" counts.** For each candidate legislator: the attention-weighted number of times
#    they sponsored, originally cosponsored or later cosponsored a predecessor. A tiny MLP, initialised at zero (so
#    training starts exactly from the baseline), adds them to the cosponsor score.
#
# **Why it is leak-free.** Sources are history bills only (Congresses k-3..k-1), which were finished before
# Congress k began, so their outcomes are known facts. Matching reads only the title *as introduced*, with a TF-IDF
# fitted on training Congresses. The relation points only into the new bill (a target bill never sends a message),
# and `lineage_check` asserts all of this on every graph.
#
# ### Live demo: build the lineage edges for Congresses 116 and 117
# The next cell loads the corpus and builds the leak-free graphs of target Congresses 116 and 117 with the title
# TF-IDF fitted on Congresses up to 116 (exactly what the fold-117 refit uses), then calls the module's own
# `lineage_context`, `get_lineage`, `lineage_check` and `describe_lineage`. No model is involved and no label is read.

# %%
with T.quiet():
    corpus = data.load_corpus(CFG)
    DEMO = T.lineage_demo(corpus, ks=(116, 117), fit_max=116)
T.show_lineage_stats(DEMO)

# %% [markdown]
# About half of all new bills (51-59% in 116-117) have at least one predecessor, and about a third reuse an earlier
# title word for word. Half of the edges come from the previous Congress, and half share the sponsor.
#
# **Three concrete examples** from Congress 117, chosen by fixed rules (not by model score): a same-title
# reintroduction by the same sponsor, a match by a similar title only, and a bill with many predecessors. For each
# earlier bill you see what the model sees on its edge (cosine, exact title, same sponsor) and in its node (was it
# reported?). The last column is **descriptive only**: how many of the earlier bill's backers (sponsor and
# cosponsors) are among the new bill's *eventual* cosponsors. The model never sees the new bill's future
# cosponsors; this column only shows why the relation is worth having.

# %%
T.show_examples(DEMO, k=117)

# %% [markdown]
# The same check over every law-capable bill of Congress 117 with a predecessor: what share of its eventual
# cosponsorships come from someone who backed one of its predecessors? The control replaces each bill's
# predecessors by random same-chamber history bills (the module's degree-preserving shuffle). The gap between the
# two rows is the signal that the baseline graph could not see. Again descriptive: it uses future cosponsors.

# %%
T.show(T.backing_share(DEMO, k=117), "Congress 117: eventual cosponsorships by a backer of a predecessor")

# %% [markdown]
# ### Results (cached, 3 seeds)
# Lineage is the largest gain of the project: about +0.04 Recall@20 on validation over the best baseline, and
# Recall@10 and NDCG@20 rise with it. (On advancement the predecessor's outcome did not help on validation, so it
# was not adopted for Task 2; the second table shows why test alone would have misled us.)

# %%
T.show(T.lineage_results(), "Task 1, fold 117 (+stream), 3 seeds")
T.show(T.lineage_t2(), "\nTask 2, fold 117, 3 seeds (not adopted: validation decides)")

# %% [markdown]
# **The 2x2 ablation is the most informative result of the project.** PairMLP + lineage counts has no message
# passing and no attention: it only adds the plain "backed the earlier version" counts to the pair score.

# %%
T.show(T.ablation_2x2(), "Validation 116 Recall@20, 3 seeds")

# %% [markdown]
# Read it row by row and column by column:
# - The lineage information adds about **+0.04 whether or not** the model passes messages.
# - Message passing adds about **+0.004 to +0.005 whether or not** lineage is present.
#
# The win came from **exposing a relation the data always had** ("this bill is a new version of that one"), not
# from a more powerful propagation rule. The cheap test (raw counts in PairMLP, minutes of compute) already
# predicted almost the whole gain.
#
# ### Retrain (only with `RUN_TRAINING = True`)
# Calls `lineage_memory.run_seeds("lineage_g3", "t1", ...)`, which runs `baselines.train.run_model`: fit on
# 109-115 with early stopping on 116, refit on 109-116 for the chosen number of epochs, test on 117. Optionally the
# PairMLP + lineage counts ablation too. Fresh numbers are shown next to the cached runs of the same seeds (expect
# differences of a few thousandths across machines and thread counts).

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
# ## 3. The winner, step B: prefix supervision (report section 4.4)
#
# **The idea (GraphRNN, lecture 18).** GraphRNN generates a graph step by step and trains on **every prefix** of the
# sequence with teacher forcing: given the true steps so far, predict the next ones. A bill's cosponsor list is a
# sequence in time too. The baseline uses each training bill once, at day 0: given the day-0 cosponsors, who joins
# in days 1-30?
#
# **What changes.** Each training bill now gives one example per prefix day t in {0, 7, 14, 30}: given everything
# known at day t, who joins in (t, t+30]? Each example is built by the same audited leak-free code at its own
# cutoff: target edges dated on or before t, stream pair features exact to day t, members who already joined
# removed from the pool (they are the given prefix), prefixes whose window runs past the end of the Congress
# dropped. The model is unchanged (lineage_g3, no new parameter). Only the training examples change.
#
# **Two safeguards keep training aimed at the real task.**
# - **Weighting:** day-0 examples keep half of the expected loss, so the model still optimises for the evaluation
#   distribution.
# - **Step-matched schedule:** the same number of optimizer steps per epoch as lineage_g3, so the comparison is
#   about data, not training length.
#
# Early stopping, refit and evaluation are unchanged: always day 0, on exactly the same bills as every model.

# %%
PS_STATS = T.prefix_stats()
T.show(PS_STATS, "Prefix examples of the supervision Congresses 109-115 (per example = per bill at that prefix)")
print(f"\nAll prefixes together: {PS_STATS.attrs['total_ratio']:.1f}x the day-0 training examples; "
      f"day 0 carries {PS_STATS.attrs['day0_share']:.0%} of the weighted loss.")

# %% [markdown]
# Later prefixes have fewer positives and more already-joined members: they are related to the day-0 problem but
# not the same. That is why day 0 keeps half of the loss.
#
# **Results.** The decision rule had been tightened after round 2 (section 4 explains why): adopt only if the
# 3-seed, seed-paired gain over lineage_g3 exceeds 0.005 on **both** validation Congresses, 116 and 115. Deltas
# are seed-paired differences against lineage_g3 on identical bills.

# %%
T.show(T.prefix_comparison(), "Task 1 Recall@20, 3 seeds (d = seed-paired difference vs G3 + lineage)")

# %% [markdown]
# The adopted variant gains +0.006 on validation 116 and +0.011 on validation 115, and the test gain (+0.006)
# confirms it. The ablations show where the gain comes from:
# - **prefixes {0, 7}** gain only about +0.002: one extra week adds little;
# - **day 7 alone loses** about 0.005: a day-7 problem is not a day-0 problem (a distribution shift);
# - so the gain needs the **longer prefixes (14 and 30 days)**, which teach how support keeps growing after the
#   first week;
# - **uniform weights** gain as much on val 116 but less on val 115 and test, and vary more across seeds.
#
# **The honest caveat.** The gain is below our minimum detectable effect (0.01), and the paired bootstrap interval
# on validation 116 includes zero. The evidence is consistency: every one of the 9 seed-by-evaluation differences
# below is positive.

# %%
PAIRS = T.prefix_seed_pairs("pfx_d4_bal")
T.show(PAIRS, "Seed-paired Recall@20 differences, prefix training minus G3 + lineage")
n_pos = int((PAIRS.drop(columns="mean") > 0).sum().sum())
print(f"\n{n_pos} of {PAIRS.drop(columns='mean').size} paired differences are positive; "
      f"paired bootstrap on val 116: {T.prefix_ci()}")

# %% [markdown]
# ### Retrain (only with `RUN_TRAINING = True`)
# Calls `prefix_supervision.val_run("pfx_d4_bal", 117, seed, ...)` (fit on 109-115 with the prefix examples,
# early stopping on day-0 validation 116), then `prefix_supervision.test_run("pfx_d4_bal", seed, E*, ...)` (refit on
# 109-116 for E* epochs, test on 117). The validation-115 guard is not rerun here. If section 2 retrained
# lineage_g3 on the same seeds, the seed-paired differences against it are shown too.
#
# **Runtime warning.** Building the prefix examples and training on them is the heaviest step of this notebook.
# The measured times below are per run on a laptop with 8 threads; a free Colab runtime has 2 cores, so expect
# several times longer (and close to the memory limit).

# %%
T.show(T.prefix_runtime(), "Measured seconds per run (notebook 09, laptop)")
PFX_TABLE = None
if RUN_TRAINING:
    PFX_FRESH, PFX_TABLE = T.retrain_prefix(CFG, corpus, LIN_FRESH)
    T.show(PFX_TABLE, "\nFresh vs cached, Task 1 Recall@20" + (" (QUICK: not comparable)" if CFG.quick else ""))
else:
    print("RUN_TRAINING is False: showing the cached results only.")

# %% [markdown]
# ## 4. Instructive non-win 1: the GraphGym design space (lecture 19; report section 5.3)
#
# **Why we tried it.** Our first hyperparameter search (one setting at a time around a-priori defaults, about 85
# runs) found a flat validation surface: no change beat the defaults by more than the seed noise. A flat surface can
# mean the models are saturated, or that we searched the wrong space. GraphGym's **controlled random search** tells
# the two apart by exploring design choices the first search never touched.
#
# **How it worked** (`graphgym_design.py`, notebook 07):
# - a generalised heterogeneous GNN (`GymHGNN`) with 9 design dimensions: aggregation, normalisation, dropout,
#   activation, message-passing layers, pre- and post-processing layers, connectivity and learning rate;
# - **2 random base designs per task**, each varied **one dimension at a time** with the others held fixed;
#   values are ranked inside each (base, dimension) group;
# - every design held to **HeteroSAGE's parameter budget**, so a better design cannot simply be a bigger one;
# - screening used **seed 100**, a seed that never appears in reported results, and validation 116 only;
# - then **5 candidates declared in advance** per task were confirmed on seeds 0-2 and on validation 115, and only
#   then refitted and tested once on 117 (notebook 08).

# %%
T.show(T.gym_search_summary(), "Screening search (notebook 07)")
T.show(T.gym_rank_table(), "\nBest and worst value per dimension (mean rank inside its groups; 1 = best)")

# %%
T.gym_rank_plot()

# %% [markdown]
# **What the search found.** Skip-sum connectivity and 4 layers ranked first on both tasks, matching GraphGym's
# general finding that skip connections help. On cosponsor prediction, dropout 0 and batch norm ranked last, the
# opposite of the lecture's average finding: our tasks are not under-fitting. With only 2 base designs per task,
# these rankings are indicative, not conclusive.
#
# **The confirmation (notebook 08).** The table shows each declared candidate against the in-session reference
# (lineage_g3 for Task 1, R-GCN for Task 2), with seed-paired deltas.

# %%
T.show(T.gym_confirmation("t1"), "Task 1 Recall@20, seeds 0-2")
T.show(T.gym_confirmation("t2"), "\nTask 2 AUROC, seeds 0-2 (tolerance 0.01)")
WC = T.winners_curse()
print(f"\nTask 1, GymHGNN F1 + rank map vs G3 + lineage: val 116 {WC['val 116']:+.4f}, "
      f"val 115 {WC['val 115']:+.4f}, test 117 {WC['test 117']:+.4f}")

# %% [markdown]
# **The winner's curse.** Under the round-2 rule (gain above 0.005 on validation 116, no loss on 115), the Task-1
# design "GymHGNN F1 + rank map" was adopted: +0.006 on validation 116, just above the tolerance. But it gained only
# +0.003 on validation 115, and it was **0.011 lower on test**. Picking the best of several candidates on one
# validation set inflates that candidate's validation score; a margin of the same size as that inflation is not
# evidence. On Task 2 nothing passed the 0.01 tolerance.
#
# **The rule we tightened.** From round 3 on, a change is adopted only if it beats the reference by more than the
# tolerance on **both** validation Congresses. We made this change after seeing the GraphGym result and report it
# as such (column "tightened rule"). Under it, the GraphGym design is not adopted. Prefix training, tested
# afterwards, passed it.
#
# **No training here by default.** The search alone is 80 screening runs plus about 3 hours of confirmation on a
# laptop. To reproduce it, run `notebooks/improvements/07_graphgym_design.ipynb` and then `08_round2_final.ipynb`
# (both resumable).

# %% [markdown]
# ## 5. Instructive non-win 2: rank-transformed features (lecture 16; report section 4.5)
#
# **Why we tried it.** Real tables are skewed, zero-inflated and full of outliers. Tree models ignore this (they
# only use the order of the values), neural networks do not. That could explain why gradient-boosted trees match
# our GNNs on advancement. Following the synthetic-data work on relational foundation models (the PluRel rank
# map), we replaced z-scoring with a **rank map**: each numeric feature goes through its empirical distribution,
# fitted on the training Congresses only, to a standard normal, with zero indicators for zero-inflated columns
# (`rank_map.py`, `RankMapper`).
#
# ### Live demo: what the rank map does to skewed features
# The cell fits the module's `RankMapper` on the raw target-bill and legislator features of Congresses 109-115 and
# transforms Congress 116. Z-scoring only shifts and scales, so it keeps the skew and the outliers; the rank map
# removes most of both. A point mass at zero stays one value (hence the zero indicators).

# %%
T.show(T.rank_map_demo(corpus), "Most skewed rank-mapped features, Congress 116 (fit on 109-115)")
T.rank_map_hist(corpus, "sp_eb_rate", "tbill")

# %% [markdown]
# **Results (cached, notebook 06, validation 116, 3 seeds).** Every model moved by a few thousandths at most,
# within seed noise. The gradient-boosted trees are bit-identical with and without the map, as they must be,
# because the map keeps the order of the values. That check confirms the transform is implemented correctly, so
# the null result is real: **input scaling was not the bottleneck.**

# %%
T.show(T.rank_map_results(), "Validation 116: z-score vs rank map (paired over seeds 0-2)")
T.show(T.gbdt_invariance(), "\nInvariance check: TabGBDT validation AUROC per seed")

# %% [markdown]
# ### Retrain (only with `RUN_TRAINING = True`)
# Calls `rank_map.run_val("rgcn", "t2", 117, "rm", seed, ...)`: R-GCN on Task 2 with rank-mapped features,
# validation fit only (fit 109-115, early stopping on 116), exactly as notebook 06 screened it.

# %%
if RUN_TRAINING:
    print(f"measured in notebook 06: {T.rank_map_runtime():.0f} s per seed (8 threads)")
    T.show(T.retrain_rank_map(corpus, CFG.seeds, CFG.quick, CFG.threads),
           "R-GCN + rank map, validation 116 AUROC" + (" (QUICK: not comparable)" if CFG.quick else ""))
else:
    print("RUN_TRAINING is False: showing the cached results only.")

# %% [markdown]
# ## 6. Final leaderboard
#
# One row per stage of the story. Seeds 0-2 (the heuristics are deterministic); val 115 is shown where it was run.
# The test delta is against the best baseline chosen on validation. "Adopted?" follows the rules above: validation
# decides, test is reported.

# %%
T.show(T.leaderboard("t1"), "Task 1, cosponsor prediction: Recall@20 (+stream)")
T.show(T.leaderboard("t2"), "\nTask 2, bill advancement: AUROC")

# %% [markdown]
# On cosponsor prediction the final model (lineage edges + prefix training) reaches Recall@20 0.459 on test 117,
# against 0.393 for the best baseline: its top 20 holds almost half of a bill's future cosponsors. On advancement
# no idea beat R-GCN by the tolerance; several looked better on test than on validation, and choosing them would
# have meant choosing on test.
#
# ## 7. Takeaways (report section 8)
#
# - **Check the data for a missing signal first.** The change that worked best was the one where we first checked,
#   in the data, that the model was missing a strong signal: half of new bills have a predecessor, and its backers
#   account for about half of the new bill's cosponsorships.
# - **New information beats new machinery.** Lineage added about +0.04 with or without message passing; message
#   passing added about +0.005 with or without lineage. Ideas that re-encoded what the pair features already carry
#   (cascades, same-Congress snapshots, better scaling, better architectures) added at most a few thousandths.
# - **A cheap test predicts the gain.** Add the candidate signal as raw counts to PairMLP or a tree model. For
#   lineage that test alone (+0.041) predicted almost the whole gain, in minutes.
# - **More supervision of the same data can still help, a little.** Prefix training adds no information, but 3.3x
#   the training examples; its +0.006 is consistent across seeds and Congresses, and below the MDE.
# - **One validation Congress is not enough.** The GraphGym design passed the tolerance on 116 and failed on 115 and
#   test. Requiring the gain on both validation Congresses would have caught it.
# - **Advancement is feature-limited.** Committee gatekeeping depends on information the graph does not contain yet
#   (committee membership and chairs, leadership, introduced text).
#
# **Where the code lives.**
# | What | Where |
# |---|---|
# | Lineage memory | `notebooks/improvements/lineage_memory.py`, notebook `02_lineage_memory.ipynb` (source `src/02_lineage_memory.py`), results `results/lineage_memory/` |
# | Prefix supervision | `prefix_supervision.py`, `09_prefix_supervision.ipynb`, `results/prefix_supervision/` |
# | GraphGym design space | `graphgym_design.py`, `round2_final.py`, `07_graphgym_design.ipynb`, `08_round2_final.ipynb`, `results/graphgym_design/`, `results/round2_final/` |
# | Rank map | `rank_map.py`, `06_rank_map.ipynb`, `results/rank_map/` |
# | Every round and table | `notebooks/improvements/README.md` |
# | This tour | `colab/src/03_improvements.py` and `notebooks/improvements/colab_tour.py` |
