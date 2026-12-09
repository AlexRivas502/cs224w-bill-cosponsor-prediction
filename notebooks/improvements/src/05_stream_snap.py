# %% [markdown]
# # Idea 05: StreamSnap, monthly snapshot memory of the current Congress
#
# **What.** The encoder graph of G3 holds only Congresses k-3..k-1, so message passing never sees who backed whom in
# the current Congress k. StreamSnap adds a monthly snapshot memory: for each month m of Congress k it diffuses the
# Congress-k events dated before the first day of that month (sponsorships, original and later cosponsorships,
# committee referrals) onto legislators and committees, with recency kernels exp(-age / tau). A GRU updates each
# legislator's state month by month, starting from its G3 history state. A target bill reads the month-m states of
# its sponsor, its day-0 cosponsors and its committees, plus a time encoding of how far its cutoff is from the
# snapshot day. The cosponsor candidate tower and the advancement head both read the month-m legislator states.
#
# **Where it comes from.** ROLAND live-update GRU over snapshot states (You, Du & Leskovec, KDD 2022), TGN memory
# (Rossi et al. 2020), the TGAT Bochner time encoding (Xu et al. 2020), and SIGN / SGC precomputed diffusion (G3).
#
# **Why it should help.** Same-Congress signal reaches cosponsor prediction only as 7 pair scalars and bill
# advancement not at all. Month-m states should help new legislators (they have no history edges) and give
# advancement the sponsor's momentum and each committee's current workload.
#
# **Hypothesis.** Validation Recall@20 > G3 + 0.005.
#
# **Protocol note (Task 1 only).** Task 1 runs under +stream, which allows a bill to use its own Congress's events
# dated on or before its cutoff; StreamSnap uses a subset of them (events dated before the cutoff month starts),
# but routes them through the encoder instead of only through phi. Bill advancement is not run: its "plain"
# protocol uses no other bill of the same Congress (docs/BASELINES.md, section 1), and the snapshot memory is built
# from exactly those bills, so a Task-2 score would not be comparable with any baseline.
#
# **A-priori settings (not tuned).** tau = (30, 180, inf) days, d_mem = 64 (the ROLAND / TGN range), 16 title-SVD
# dims per stream bill, 8 Bochner frequencies. Widths and dropout come from G3's FROZEN entry of each task. The
# train config is lightgcn APRIORI (lr 1e-3, batch 256 / 1024, recency half-life 3) with one change: one Congress
# per step (`mix_congresses = False`). The GRU costs about 45 ms per Congress forward, and a mixed step forwards all
# 7-8 supervision Congresses, which would put the runs about 3x over budget.
#
# **Ablation.** The same model with `zero_stream = True`: identical parameters and recipe, but the GRU input and
# the committee snapshot input are 0, so no Congress-k event enters. Three seeds, Task 1. This isolates the
# current-Congress channel. Both models are also compared with the cached G3 and PairMLP (Task 1 only).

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

from baselines import checks, config, data, features, models, report, train
import improvements.stream_snap as ss

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# %% [markdown]
# ## Configuration

# %%
SEEDS = (0, 1, 2)
THREADS = 8
QUICK = False                      # True = 2-epoch smoke test (Senate-only Task-1 blocks)
TASKS = ("t1",)                    # Task 1 only: see the protocol note above (Task 2 'plain' uses no other Congress-k bill)

cfg = config.RunConfig(mode="simple", tasks=TASKS, models=(), seeds=SEEDS, threads=THREADS, quick=QUICK,
                       heuristics=False, tabular_refs=False)
cfg = config.apply_env_overrides(cfg)
train.set_threads(cfg.threads)
NB_DIR = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents] if (p / "baselines").is_dir())
REF_CSV = NB_DIR / "baselines_results" / "reference_fold117_3seeds" / "results.csv"
OUT_DIR = NB_DIR / "improvements" / "results" / "stream_snap"
T_START = time.time()
corpus = data.load_corpus(cfg)
print(f"fold 117 | tasks {cfg.tasks} | seeds {cfg.seeds} | threads {cfg.threads}" + (" | QUICK" if cfg.quick else ""))

# %% [markdown]
# ## Register StreamSnap and the zero-stream ablation
# FROZEN is a copy of APRIORI with `tuned_on = ()`.

# %%
report.show(ss.register(models, cfg.tasks))

# %% [markdown]
# ## Snapshot precompute
# One row per graph and role (validation fit: title fit <= 115; refit: <= 116). `max_day_minus_d` is the latest
# event day used minus the snapshot day, maximised over snapshots; it must be negative. Features are float16 and
# cached under `data/cache/baselines/improvements/`.

# %%
_t = time.time()
PRE = ss.precompute_report(corpus, cfg)
report.show(PRE)
print(f"precompute {time.time() - _t:.0f}s (incl. fold data), {PRE.MB.sum():.0f} MB of snapshot features, "
      f"max_day_minus_d {PRE.max_day_minus_d.max()}")
assert PRE.max_day_minus_d.max() < 0

# %% [markdown]
# ## Train
# Validation fit on 109-115 with early stopping on 116, E*, refit on 109-116 for E* epochs, test on 117.
# Two variants x three seeds (Task 1 under +stream).

# %%
_t = time.time()
RESULTS, KEEP = ss.run_all(cfg, corpus)
report.show(report.fit_table(RESULTS))
print(f"training {(time.time() - _t) / 60:.1f} min")

# %% [markdown]
# ## Leak checks
# Every new feature name passes the allowlist. The perturbation test moves every Congress-k event dated after a
# cutoff day D by +1000 days and rescores the bills with cutoff D with the trained model (one thread); the perturbed
# graph's snapshots are rebuilt from the perturbed corpus. Scores must be bit-identical, on 116 (validation fit)
# and 117 (refit). The manual check moves or deletes every event dated on or after a snapshot day and asserts that
# the snapshot features of that month and all earlier months do not change, while the next month does.

# %%
for _n in ss.snapshot_names(config.FROZEN[("stream_snap", "t1")]["model"]).values():
    features.assert_allowed(_n)
_dv = train.fold_data(corpus, 117, "val", 0, cfg)
_dr = train.fold_data(corpus, 117, "refit", 0, cfg)
torch.set_num_threads(1)
try:
    PERT = []
    for task in cfg.tasks:
        for k, fit_key, d in ((116, "fit_val", _dv), (117, "fit_test", _dr)):
            for row in ss.perturbation_test(KEEP[task][fit_key].model, d, corpus, k, task):
                PERT.append(dict(task=task, congress=k, **row))
finally:
    torch.set_num_threads(cfg.threads)
SHIFT = pd.concat([ss.snapshot_shift_check(corpus, _dv, 116), ss.snapshot_shift_check(corpus, _dr, 117)], ignore_index=True)
report.show(pd.DataFrame(PERT), "perturbation test (bit-identical scores)")
report.show(SHIFT, "snapshot features under moved / deleted later events")
print("leak checks passed")

# %% [markdown]
# ## Results next to the cached baselines (fold 117, seeds 0, 1, 2)

# %%
DF = report.results_frame(RESULTS, corpus)
REF = ss.ref_frame(REF_CSV)
ALL = pd.concat([REF, DF], ignore_index=True)
if "t1" in cfg.tasks:
    report.show(report.comparison_table(ALL, "t1", 117, 0), "Cosponsor prediction (Recall@20; test Recall@10, NDCG@20)")
    report.show(ss.new_leg_summary(RESULTS), "New- vs returning-legislator Hit@20 (Task 1)")
if "t2" in cfg.tasks:
    report.show(report.comparison_table(ALL, "t2", 117), "Bill advancement (AUROC; test AP, Recall@20/100/500)")

# %% [markdown]
# ## Ablation: the current-Congress channel
# StreamSnap minus the zero-stream model (same parameters and recipe) isolates the Congress-k snapshot channel;
# zero-stream minus G3 shows the effect of the extra parameters and the one-Congress-per-step recipe. Decisions use
# the val rows; test is for information. The paired table is the per-seed cluster bootstrap of StreamSnap minus
# zero-stream, aggregated over seeds.

# %%
report.show(ss.ablation_table(ALL))
_pairs = report.show_paired(RESULTS, corpus, pairs=ss.ablation_pairs(RESULTS))
report.show(report.paired_seed_summary(_pairs), "StreamSnap minus zero-stream, paired over seeds")

# %% [markdown]
# ## Verdict
# "PROMISING" only if the validation mean beats the best learned baseline's validation mean by more than D_TOL
# (0.005 Recall@20, 0.01 AUROC).

# %%
VERDICT = ss.verdict(ALL, cfg.tasks)
report.show(VERDICT)
_p = report.save_results(DF, OUT_DIR, extra=dict(idea="05_stream_snap", seeds=list(cfg.seeds), quick=cfg.quick,
                                                 minutes=round((time.time() - T_START) / 60, 1)))
VERDICT.to_csv(OUT_DIR / "verdict.csv", index=False)
PRE.to_csv(OUT_DIR / "precompute.csv", index=False)
_pairs.to_csv(OUT_DIR / "paired_vs_zero_stream.csv", index=False)
print("saved", _p, f"| total {(time.time() - T_START) / 60:.1f} min")
