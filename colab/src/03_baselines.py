# %% [markdown]
# # 03 · Baselines
#
# Before building anything new, we need to know how far simple methods go. This notebook trains and evaluates
# every baseline on both tasks:
#
# - **Cosponsor prediction:** rank the eligible legislators by who will cosponsor a new bill in the next 30
#   days (Recall@20).
# - **Bill advancement:** will a bill be reported out of committee within 180 days (AUROC)?
#
# The models go from simple to complex:
# 1. heuristics;
# 2. tabular models on the bill's own features;
# 3. PairMLP (our model with the graph switched off);
# 4. three GNNs: HeteroSAGE, R-GCN, LightGCN-feat.
#
# Split: train on Congresses 109-115, validate on 116, test on 117.
#
# Section A shows the final 3-seed results right away. Section B re-runs everything: about 45-60 minutes on a
# free Colab CPU, or about 10 minutes with `RUN = "quick"`.

# %% include _setup

# %% [markdown]
# ## A. Results (saved 3-seed run)

# %%
import pandas as pd
from baselines import report

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
REF = pd.read_csv(REPO / "notebooks" / "baselines_results" / "reference_fold117_3seeds" / "results.csv")
report.show(report.comparison_table(REF, "t1", 117, 0), "Cosponsor prediction: Recall@20")
report.show(report.comparison_table(REF, "t2", 117, 0), "\nBill advancement: AUROC")

# %% [markdown]
# **What to take from this.**
# - The GNNs beat the best heuristic by about 30% on cosponsor prediction.
# - But PairMLP, with no message passing, is almost as good.
# - On advancement, gradient-boosted trees on the bill's own features match the GNNs.
#
# So most of the signal comes from features, not from the graph. Notebook 04 starts from this observation.
#
# ## B. Re-run everything

# %%
# @title Run options { display-mode: "form" }
RUN = "full"  # @param ["full", "quick"]
SEEDS = "0"  # @param ["0", "0,1,2"]
os.environ["BASELINES_QUICK"] = "1" if RUN == "quick" else "0"
os.environ["BASELINES_SEEDS"] = SEEDS

# %% include baseline_cells -90_rolling_locked -95_experiments
