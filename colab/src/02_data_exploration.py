# %% [markdown]
# # 02 · Data exploration
#
# The charts in this notebook are the ones that changed a decision. Each is followed by one or two sentences: what
# we saw, and what we did about it.
#
# - **A.** The data at a glance.
# - **B.** What shaped the evaluation protocol: split by whole Congresses, drop censored bills, inductive models.
# - **C.** What shaped the baselines: party, sponsor history, timing, popularity, committees.
# - **D.** What led to the two improvements of the final model (lineage edges and prefix training). This section
#   uses only the training Congresses 109-115, to show that the signal was visible without looking at validation
#   or test.
#
# Everything is computed live from `data/parsed/` with the `baselines` package (same labels, censoring and
# point-in-time rules as the models). The whole notebook runs in about a minute on a Colab CPU.

# %% include _setup

# %%
from exploration import explore as ex

corpus = ex.load(REPO, threads=int(os.environ["BASELINES_THREADS"]))
print(f"{len(corpus.BL):,} law-capable bills in Congresses 108-118 | {len(corpus.cosp):,} active cosponsorships "
      f"| loaded in {corpus.timings['total']:.0f}s")

# %% [markdown]
# ## A. The data at a glance

# %%
vol = ex.volume(corpus)
ex.show(ex.plot_volume(vol))
print(vol[["bills", "cosponsorships"]].T.to_string())

# %% [markdown]
# **What we saw:** 9-11k law-capable bills per Congress until 115, then 14-17k in 116-118, with about 175k
# cosponsorships per Congress. **What we did:** train on 109-115, validate on 116, test on 117, lock 118; 108 only
# provides history. The three most recent Congresses are also the largest, so validation and test each have
# about 15k bills.

# %% [markdown]
# ## B. What shaped the evaluation protocol
#
# ### B1. The advancement rate drifts between Congresses

# %%
adv = ex.advancement_rate(corpus)
ex.show(ex.plot_advancement_rate(adv))
print("reported within 180 days: " + ", ".join(f"{k} {r:.1%}" for k, r in adv.rate.items()))

# %% [markdown]
# **What we saw:** the share of bills reported within 180 days moves from 2.8% (117) to 8.7% (115), far outside the
# 95% intervals, and the House and Senate do not move together. **What we did:** split by whole Congresses in time
# order, so that validation and test measure a forecast of a new Congress, drift included.

# %% [markdown]
# ### B2. A random split leaks the future

# %%
leak = ex.random_split_leakage(corpus)
ex.show(ex.plot_random_split_leakage(leak))
print(leak.round(3).T.to_string())

# %% [markdown]
# **What we saw:** in a random 70/15/15 split of bills, 40% of evaluation bills have a related or identically
# titled bill introduced *later* in the training set. Splitting by Congress removes this leak. **What we did:**
# never split at random.

# %% [markdown]
# ### B3. Late bills have no observable outcome

# %%
cens, cens_info = ex.censoring_by_month(corpus)
ex.show(ex.plot_censoring_by_month(cens, cens_info))
print({k: round(v, 3) for k, v in cens_info.items()})

# %% [markdown]
# **What we saw:** every bill introduced in the last ~6 months of a Congress has a 180-day window that runs past
# adjournment (14% of all bills), and the last 20% of introductions, the test slice of a within-Congress split, is
# 81% censored in 116-118. **What we did:** drop censored bills from labels in every Congress, and rejected the
# within-Congress split used by prior work.

# %% [markdown]
# ### B4. Every Congress brings new legislators

# %%
new = ex.new_legislators(corpus)
ex.show(ex.plot_new_legislators(new))
print(new.round(3).T.to_string())

# %% [markdown]
# **What we saw:** 10-19% of the legislators active in a Congress never appeared in an earlier one, and they make
# 8-18% of its cosponsorships (11.5% in test Congress 117). **What we did:** inductive models only. Legislators are
# described by point-in-time features (party, tenure, activity) and their neighbours, never by a learned ID
# embedding that a new member would not have.

# %% [markdown]
# ## C. What shaped the baselines
#
# ### C1. Party and repeat support

# %%
pr = ex.party_and_repeat(corpus)
ex.show(ex.plot_party_and_repeat(pr))
print({k: round(v, 3) for k, v in pr.attrs["pooled"].items()})

# %% [markdown]
# **What we saw:** 76.6% of cosponsorships come from the sponsor's party, and 54.7% from someone who already backed
# the same sponsor earlier in that Congress, and both hold in every Congress (70-83% and 47-61%). **What we did:** the party +
# popularity and sponsor-history heuristics, and pair features (sponsor history, reciprocity, same caucus) for the
# learned models, counted both from earlier Congresses and from the current one up to the bill's cutoff.

# %% [markdown]
# ### C2. When cosponsors sign on

# %%
cum, timing = ex.cosponsor_timing(corpus)
ex.show(ex.plot_cosponsor_timing(cum, timing))
print({k: round(v, 3) for k, v in timing.items()})

# %% [markdown]
# **What we saw:** 41.6% of cosponsorships are original (day 0), 49.3% are in by day 7 and 62.0% by day 30.
# **What we did:** predict at introduction (t0 = 0), with the original cosponsors as inputs and the next 30 days as
# the label window; t0 = 7 stays viable because half of the support is still to come.

# %% [markdown]
# ### C3. How uneven activity is

# %%
leg_n, bill_n, act = ex.activity_distribution(corpus)
ex.show(ex.plot_activity_distribution(leg_n, bill_n, act))
print({k: round(v, 3) for k, v in act.items()})

# %% [markdown]
# **What we saw:** a legislator at the 90th percentile cosponsors 4 times as many bills as one at the 10th (552 vs
# 139 per Congress), and bill degrees are heavy-tailed: a quarter of bills get no cosponsor while the top 10% hold
# 63% of all cosponsorships. **What we did:** a popularity baseline, and mean (degree-normalised) aggregation in the
# GNNs so that a few very active nodes do not dominate their neighbours' messages.

# %% [markdown]
# ### C4. Committees are the gatekeepers

# %%
comm = ex.committee_report_rates(corpus)
ex.show(ex.plot_committee_report_rates(comm))
print(f"{len(comm)} committees: report rate {comm.rate.min():.1%} to {comm.rate.max():.1%} "
      f"(all bills {comm.attrs['overall']:.1%})")

# %% [markdown]
# **What we saw:** in the training Congresses, the report rate ranges from under 1% (Senate Finance, Senate
# Agriculture) to 23% (House Science, House Homeland Security) depending on the first committee a bill is referred
# to. **What we did:** the committee report-rate heuristic for Task 2, and committee nodes with their historical
# report rate as features.

# %% [markdown]
# ## D. What led to the improvements
#
# ### D1. The diagnosis: message passing adds little
#
# Saved results of notebook 03 (validation Congress 116, 3 seeds for learned models).

# %%
diag = ex.diagnosis()
ex.show(ex.plot_diagnosis(diag))
print(diag[["kind", "mean"]].round(3).to_string())

# %% [markdown]
# **What we saw:** PairMLP, the same model with message passing switched off, already reaches 0.367; the three GNNs
# add only +0.004 to +0.007. **What we did:** stopped tuning propagation rules and asked what information the graph
# does not give the model. The rest of this section looks for it in the training Congresses only.

# %% [markdown]
# ### D2. Many bills are reintroductions
#
# For each new bill we look for earlier versions among the same chamber's bills of the previous 3 Congresses, by
# cosine similarity of the introduced titles (TF-IDF fitted on Congresses up to 115), exactly as the lineage edges of
# the final model do. The matches are cached under `data/cache/exploration/`.

# %%
lin = ex.lineage_matches(corpus)
reintro = ex.reintroduction(corpus, lin)
ex.show(ex.plot_reintroduction(reintro))
print(reintro.round(3).T.to_string())

# %% [markdown]
# **What we saw:** 46-62% of new bills have a close match (cosine >= 0.5) in the previous 3 Congresses, and 24-35%
# reuse an earlier title word for word. Yet the baseline graph has no edge from a bill to its earlier version.
# **What we did:** a new edge type, history bill -> new bill ("precedes"), with the top 3 matches plus exact title
# matches.

# %% [markdown]
# ### D3. The predecessor's backers come back

# %%
back = ex.backers_return(corpus, lin)
ex.show(ex.plot_backers_return(back))
print(back.round(3).T.to_string())

# %% [markdown]
# **What we saw:** 44-52% of a new bill's cosponsors had sponsored or cosponsored one of its predecessors, against
# 7-8% when the predecessors are replaced by random same-chamber history bills with the same number of edges.
# **What we did:** for each candidate legislator, count how often they backed the bill's predecessors (sponsor,
# original or later cosponsor), and feed these counts into the cosponsor score.

# %% [markdown]
# ### D4. The predecessor's outcome carries over

# %%
outcome = ex.predecessor_outcome(corpus, lin)
ex.show(ex.plot_predecessor_outcome(outcome))
print(outcome.round(4).to_string())

# %% [markdown]
# **What we saw:** new bills with a predecessor that was reported out of committee are reported 28.6% of the time,
# against 3.9% when no predecessor was reported and 6.6% without a predecessor. **What we did:** the new bill
# attends over its predecessors, whose node features include whether they advanced and how many cosponsors they
# ended with, so the earlier outcome travels inside the message.

# %% [markdown]
# ### D5. Support keeps growing after the first week

# %%
win, gain = ex.support_growth(corpus)
ex.show(ex.plot_support_growth(win, gain))
print(win.round(3).to_string())
print(gain.round(3).to_string())

# %% [markdown]
# **What we saw:** bills keep gaining cosponsors after the first week: 30% still gain someone in the 30 days
# after day 7, and 24% after day 30. Yet the baseline uses each bill once, at day 0. **What we did:** prefix
# training: each training bill also gives examples at days 7, 14 and 30, with day 0 kept at half of the loss.

# %% [markdown]
# ## Summary
#
# - **Split by whole Congresses in time order** (train 109-115, validate 116, test 117, lock 118): the label drifts
#   between Congresses (B1), and a random split leaks later related bills into training (B2).
# - **Drop censored bills, predict at introduction, inductive models:** late bills have no observable outcome (B3),
#   most support arrives on day 0 or within 30 days (C2), and every Congress brings new legislators (B4).
# - **Baselines from the data:** party, sponsor history, popularity and committee report rates (C1-C4) became the
#   heuristics and the pair and node features. Notebook **03** trains them and the GNNs.
# - **Improvements from the training data alone:** message passing added little (D1), while reintroductions, their
#   returning backers and their outcomes (D2-D4) were missing from the graph, and support keeps growing after day 0
#   (D5). These became the lineage edges and prefix training of notebook **04**.
