# %% [markdown]
# # 02 · Baselines: bill advancement and cosponsor prediction
#
# CS224W final project: *Predicting Bill Advancement and Cosponsorship with Graph Deep Learning* (Andrew Lawlor,
# Alex Rivas).
#
# This notebook reproduces every baseline of the report:
# - **Heuristics:** popularity, same party, sponsor history, random walks, SVD embeddings, committee report rate.
# - **Tabular models:** logistic regression and gradient-boosted trees on the bill's own features.
# - **Three GNNs:** HeteroSAGE, R-GCN and LightGCN-feat.
# - **PairMLP:** the same model with message passing switched off.
#
# **The two tasks.**
# - **Bill advancement:** will a bill be reported out of committee within 180 days? Metric: AUROC (also AP and
#   Recall@k).
# - **Cosponsor prediction:** rank every eligible legislator by who will cosponsor a new bill in the next 30
#   days. Metric: Recall@20 over the full pool.
#
# **The split.** Train on Congresses 109-115, validate on 116, retrain on 109-116, test on 117.
#
# **How to use it.**
# 1. Run the setup (section 0).
# 2. Section A shows the final 3-seed results instantly, from the saved results in the repository.
# 3. Section B re-runs everything from scratch. All the logic lives in the `baselines` package
#    (`notebooks/baselines/`); each section below is a short explanation and a few calls.
#
# **Runtime.** On a free Colab CPU (2 cores) the full run takes roughly 45-60 minutes with one seed. The `quick`
# option (2 training epochs) checks that everything works in about 10 minutes. With more cores (Colab Pro, or a
# local machine with 8 cores) the full run takes about 12 minutes.

# %% include _setup

# %% [markdown]
# ## A. The final results (instant, from the saved 3-seed run)
#
# These are the numbers in the report: mean over seeds 0, 1 and 2, validation Congress 116 and test Congress
# 117, with 95% bootstrap confidence intervals clustered by sponsor.

# %%
import pandas as pd
from baselines import report

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
REF = pd.read_csv(REPO / "notebooks" / "baselines_results" / "reference_fold117_3seeds" / "results.csv")
report.show(report.comparison_table(REF, "t1", 117, 0), "Cosponsor prediction, fold 117: Recall@20 (3 seeds)")
report.show(report.comparison_table(REF, "t2", 117, 0), "\nBill advancement, fold 117: AUROC (3 seeds)")

# %% [markdown]
# ## B. Re-run everything
#
# Choose how much to run. `full` is the real run used in the report (with seed 0 only by default; the saved
# results above use seeds 0, 1 and 2). `quick` trains each model for 2 epochs on a subset, to check the
# pipeline end to end. The options are passed to the configuration cell below.

# %%
# @title Run options { display-mode: "form" }
RUN = "full"  # @param ["full", "quick"]
SEEDS = "0"  # @param ["0", "0,1,2"]
os.environ["BASELINES_QUICK"] = "1" if RUN == "quick" else "0"
os.environ["BASELINES_SEEDS"] = SEEDS
print(f"run: {RUN} | seeds: {SEEDS} | threads: {os.environ['BASELINES_THREADS']}")

# %% include baseline_cells
