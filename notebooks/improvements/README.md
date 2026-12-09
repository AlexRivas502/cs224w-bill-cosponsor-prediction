# Improvements to the GNN baselines

The baselines left one question open: how do we make message passing matter? On both tasks the GNNs beat the 0-layer PairMLP by only a little (about +0.01 Recall@20 on cosponsor prediction and +0.004 to +0.024 AUROC on bill advancement), and on advancement most of the signal sits in the bill's own features. Each notebook here tests one idea for giving the graph something it does not already see. Every notebook uses the baseline protocol: fold 117, GNN supervision on 109-115, validation on 116, refit on 109-116, test on 117, seeds 0, 1 and 2, and no Congress 118. Validation decides. An idea counts as better only if its 3-seed validation mean beats the best baseline (chosen on validation) by more than `config.D_TOL`, which is 0.005 Recall@20 for Task 1 and 0.01 AUROC for Task 2. Test numbers are reported, but nothing was chosen from them.

## How to run

Open a notebook in Jupyter and run all cells, or run it headless from the repo root:

```
uv run --no-project --python 3.11 --with pandas==3.1.0 --with numpy==2.4.6 --with scipy==1.17.1 --with pyarrow==26.0.1 --with torch --with torch_geometric --with scikit-learn python tools/improvements/run_notebook.py notebooks/improvements/<NN>_<slug>.ipynb
```

Run one notebook at a time. Each one uses all 8 CPU threads. Each notebook writes `results/<slug>/results.csv` (one row per fold, role, task, protocol, model, seed and metric, in the same format as the baselines) and `results_meta.json`. The model code lives in `<slug>.py` and the notebook sources in `src/`.

## Results

All values are mean +- sd over 3 seeds. Task 1 (t1) reports Recall@20 under +stream. Task 2 (t2) reports AUROC. The best baseline is picked on validation: G1 HeteroSAGE for t1 (val 0.3746 +- 0.0024, test 0.3934 +- 0.0032) and G2 R-GCN for t2 (val 0.8043 +- 0.0075, test 0.8095 +- 0.0022). For reference, G3 LightGCN-feat scores 0.3708 / 0.3997 on t1 and 0.8013 / 0.8252 on t2. Runtime is the measured wall time of the full notebook.

| # | Idea | Inspiration | Tasks | Validation (idea vs best baseline) | Test (idea vs best baseline) | Verdict | Runtime |
|---|---|---|---|---|---|---|---|
| 01 | Boosted residual: GBDT offset (cross-fitted across Congresses) plus a GNN residual | BGNN; stacking with cross-fitting / double ML; LambdaMART prior | t2, t1 | t2 B1: 0.8072 +- 0.0086 vs 0.8043 (+0.0029)<br>t1 B1: 0.3644 +- 0.0011 vs 0.3746 (-0.0102) | t2: 0.7982 +- 0.0065 vs 0.8095<br>t1: 0.3891 +- 0.0036 vs 0.3934 | Not better (both tasks) | 15 min |
| 02 | Lineage memory: hbill -> tbill reintroduction edges with messages that carry the earlier bill's outcome | Bill reintroduction literature (Krutz; Wilkerson et al.); TabR; UniMP; RETRO | t1, t2 | t1: **0.4131 +- 0.0011** vs 0.3746 (**+0.0385**)<br>t2: 0.7998 +- 0.0048 vs 0.8043 (-0.0045) | t1: 0.4535 +- 0.0030 vs 0.3934<br>t2: 0.8291 +- 0.0064 vs 0.8095 | **Promising (t1)**; not better (t2) | 12.7 min |
| 03 | Survival multitask: discrete-time hazard with censored bills, funnel targets, cross-task loss | DeepHit; ESMM / MMoE funnel multitask | t2, t1 | t2 MT: 0.7990 +- 0.0037 vs 0.8043 (-0.0053)<br>t2 hazard only: 0.8024 +- 0.0052 (-0.0018)<br>t1: 0.3725 +- 0.0031 vs 0.3746 (-0.0022) | t2 MT: 0.8321 +- 0.0051; hazard only 0.8262 +- 0.0060<br>t1: 0.3972 +- 0.0012 | Not better (both tasks) | 14.3 min |
| 04 | Coalition cascade: two-wave noisy-OR independent cascade from the day-0 coalition; predicted momentum feeds t2 | Independent cascade (Kempe et al.); Reed-Frost; DeepCas; NBFNet; labeling trick | t1, t2 | t1: 0.3751 +- 0.0026 vs 0.3746 (+0.0004)<br>t2: 0.8083 +- 0.0062 vs 0.8043 (+0.0040) | t1: 0.4029 +- 0.0032 vs 0.3934<br>t2: 0.8293 +- 0.0066 vs 0.8095 | Not better (both tasks) | 21.6 min |
| 05 | StreamSnap: monthly snapshots of Congress k before the cutoff, with a GRU memory, enter message passing | ROLAND; TGN; TGAT time encoding; SIGN/SGC | t1 only | t1: 0.3774 +- 0.0004 vs 0.3746 (+0.0028) | t1: 0.4059 +- 0.0019 vs 0.3934 | Not better | 14 min |

Secondary Task 2 metrics on test 117 (mean over seeds; AP, then Recall@20/100/500 out of 364 positives): R-GCN 0.154, 0.017/0.082/0.289; G3 0.162, 0.017/0.092/0.295; 01 B1 0.150, 0.018/0.091/0.278; 02 0.172, 0.024/0.079/0.293; 03 MT 0.169, 0.017/0.101/0.287; 04 0.166, 0.015/0.091/0.300. Secondary Task 1 metrics on test (Recall@10, NDCG@20): HeteroSAGE 0.254, 0.245; 02 0.324, 0.303; 04 0.266, 0.253; 05 0.268, 0.255.

## What happened

**01 Boosted residual.** Fixing a cross-fitted GBDT logit as an offset did not beat the best baseline on either task. On t2 the stack reached 0.8072 on validation, +0.0029 over R-GCN, but its test AUROC (0.7982) fell below the GBDT offset alone (0.8211). On t1 the offset (0.3400 val) is weaker than PairMLP, and the residual models stayed below it. The most useful result is the controlled comparison: with the GBDT held fixed, a G3 residual beats a PairMLP residual by +0.0102 val AUROC on t2 and +0.0044 Recall@20 on t1. So message passing does add signal beyond the tabular bar, but not enough to pass the reference.

**02 Lineage memory.** This is the one clear win. A target bill reading its own earlier versions lifts t1 validation Recall@20 from 0.3746 to 0.4131 (+0.0385, about 8x D_TOL, sd 0.0011). Recall@10 and NDCG@20 rise too, and so does new-legislator Hit@20 (0.261 vs 0.220 for G3 on test). Most of the gain comes from the predecessor information itself: PairMLP with plain lineage counts and no message passing already reaches 0.4080. Attention and message passing add about +0.005 on top. On test, bills with a predecessor score R@20 0.496 and bills without one score 0.392, so the effect is where it should be. On t2 the outcome-carrying messages did not help on validation (0.7998 vs 0.8043), even though test went up (0.8291).

**03 Survival multitask.** Adding censored bills through a hazard likelihood, plus dense funnel targets, did not move validation AUROC (hazard only 0.8024, full multitask 0.7990, R-GCN 0.8043). The hazard auxiliary was neutral on t1 (0.3725). Test AUROC rose to 0.832 for the multitask model, but validation shows no gain, so this cannot be counted. More supervision on the same encoder does not seem to be the bottleneck.

**04 Coalition cascade.** On t1 the cascade on top of G3 gained +0.0043 over G3 and +0.0004 over HeteroSAGE on validation. That is within tolerance. On t2 the joint model reached 0.8083 (+0.0040 over R-GCN, +0.0070 over G3), the best t2 validation score in this round, but still below D_TOL. The no-auxiliary ablation (0.7984) shows the gain comes from the Task 1 loss: without it, the cascade parameters stay at their initial values. Training is unstable. In the t1 model, seed 1 learned a much weaker cascade (gamma 0.10) than seeds 0 and 2 (about 0.31).

**05 StreamSnap.** Putting Congress-k snapshots into message passing gave the most stable t1 model (val sd 0.0004), at 0.3774. That is +0.0028 over HeteroSAGE and +0.0047 over its own zero-stream ablation. The paired snapshot-minus-zero-stream difference (+0.0066 +- 0.0026) is below the 0.0100 minimum detectable effect, so it is not a confirmed effect. New-legislator Hit@20 rose slightly (test 0.247 vs 0.236). Task 2 was not run: the snapshot memory carries other same-Congress bills into the target bill, which the Task 2 "plain" protocol forbids.

## Recommendations

- **Keep lineage memory (02) for Task 1 and make it the new reference.** It is the only result that clears D_TOL, and by a wide margin. Before writing it up as final, check two things. First, re-run it on the rolling folds (validate 115 / test 116, and validate 114 / test 115) to confirm the gain is not specific to fold 117. Second, check where the title-match and reported-again statistics in the hypothesis came from, and recompute them on supervision Congresses only.
- **Combine on top of lineage for Task 1.** The cascade (04, the day-0 seed set) and StreamSnap (05, same-Congress co-backing) each target a different gap from lineage (the predecessor bill). Each one sat just under tolerance alone. Test lineage + StreamSnap first, because it is the more stable of the two, then add the cascade. Judge each addition against lineage_g3 on validation.
- **Task 2 has no winner yet.** The closest candidates are the cascade with the Task 1 auxiliary (+0.0040 vs R-GCN) and the GBDT + G3 stack (+0.0029). Both have validation sd 0.006-0.009, so 3 seeds cannot separate them from the reference. Run 5-10 seeds and the rolling folds before spending more on either. One cheap option: combine the predecessor outcome from 02 with the cascade momentum from 04 as features in a GBDT-anchored stack (01).
- **Next ideas.** Extend lineage beyond exact title matches (TF-IDF or embedding nearest neighbours over earlier titles, with a similarity edge weight), and add predecessors from older Congresses for the t1 pair signal. For Task 2, try a predecessor-outcome prior inside the hazard model (03), which links the two strongest priors in this round.
- **Results that need more evidence.** Several test gains are much larger than the matching validation gains (02 t2 +0.020 test vs -0.0045 val; 03 MT +0.023 vs -0.0053; 04 t2 +0.020 vs +0.0040). Test 117 seems easier for these models, so none of these test numbers is evidence by itself. 04 needs more seeds because of its unstable cascade strength. 05 needs a paired difference above its 0.0100 MDE. 02 Task 1 needs only the rolling-fold check.

<!-- round2:start -->
## Round 2

Two ideas from the lectures, tested with the round-1 protocol plus a stricter selection. Idea 1 (notebook 07, GraphGym design space, lecture 19) searched 9 design dimensions of a generalised heterogeneous GNN with a controlled random search on val 116, seed 100, at the parameter budget of HeteroSAGE. Idea 2 (notebook 06, rank map, lecture 16) replaced the z-scoring of numeric node and pair features with an empirical-CDF map to a normal, fitted on the supervision Congresses only. Notebook 08 confirmed 5 pre-declared candidates per task (the rank map on the reference, gym_ref, the consensus design F1, the best screened design F2, and F1 + rank map) on fresh seeds 0-2 (t2 also 3-4) against an in-session rerun of the reference (t1 lineage_g3, t2 R-GCN), added the val-115 guard (fold 116: fit 109-114), wrote SELECTION.json, and only then refitted and tested once on 117.

### Headlines

- t1 Recall@20: round-2 best = gym_t1_F1__rm val116 0.4194 +- 0.0021 (3 seeds), +0.0063 vs best improvement lineage_g3 (0.4131 in-session, 0.4131 cached), +0.0448 vs best baseline G1 HeteroSAGE (0.3746); val115 +0.0032 vs lineage_g3; test117 0.4427 +- 0.0013 vs lineage_g3 0.4535 (cached 0.4535) and G1 HeteroSAGE 0.3934 -> ADOPT.
- t2 AUROC: round-2 best = gym_t2_F1__rm val116 0.8099 +- 0.0074 (3 seeds; 5-seed d +0.0076), +0.0057 vs in-session R-GCN (0.8043), vs best baseline (= reference) G2 R-GCN 0.8043 / 0.8095 (cached); best round-1 (not adopted) cascade_g3 0.8083 / 0.8293; val115 +0.0102 vs R-GCN; test117 0.8145 +- 0.0044 vs in-session R-GCN 0.8095 -> NOT BETTER; reference unchanged.

### Decisions (validation only; test shown, never used)

| task | cell | role | val116 (3 seeds) | val115 | test117 | decision |
|---|---|---|---|---|---|---|
| t1 | G3+lineage (in-session reference) | reference | 0.4131 +- 0.0011 | 0.4304 +- 0.0040 | 0.4535 +- 0.0030 | reference |
| t1 | G3+lineage + rank map | candidate | 0.4105 +- 0.0015 | 0.4338 +- 0.0022 | 0.4541 +- 0.0029 | NOT BETTER |
| t1 | GymHGNN gym_ref | candidate | 0.4163 +- 0.0019 | 0.4333 +- 0.0012 | 0.4478 +- 0.0010 | NOT BETTER |
| t1 | GymHGNN F1 (consensus) | candidate | 0.4194 +- 0.0026 | 0.4282 +- 0.0020 | 0.4440 +- 0.0068 | PROMISING |
| t1 | GymHGNN F2 (best single) | candidate | 0.4159 +- 0.0020 | 0.4358 +- 0.0037 | 0.4459 +- 0.0051 | NOT BETTER |
| t1 | GymHGNN F1 + rank map | candidate | 0.4194 +- 0.0021 | 0.4336 +- 0.0024 | 0.4427 +- 0.0013 | ADOPT |
| t1 | PairMLP + rank map | descriptive | 0.3674 +- 0.0015 | - | 0.3875 +- 0.0057 | descriptive |
| t2 | G2 R-GCN (in-session reference) | reference | 0.8043 +- 0.0075 | 0.8064 +- 0.0055 | 0.8095 +- 0.0022 | reference |
| t2 | G2 R-GCN + rank map | candidate | 0.8043 +- 0.0006 | 0.8177 +- 0.0031 | 0.8159 +- 0.0018 | NOT BETTER |
| t2 | GymHGNN gym_ref | candidate | 0.8010 +- 0.0085 | 0.8117 +- 0.0019 | 0.8130 +- 0.0062 | NOT BETTER |
| t2 | GymHGNN F1 (consensus) | candidate | 0.8036 +- 0.0066 | 0.8129 +- 0.0016 | 0.8085 +- 0.0035 | NOT BETTER |
| t2 | GymHGNN F2 (best single) | candidate | 0.7910 +- 0.0019 | 0.8055 +- 0.0033 | 0.8014 +- 0.0071 | NOT BETTER |
| t2 | GymHGNN F1 + rank map | candidate | 0.8099 +- 0.0074 | 0.8166 +- 0.0025 | 0.8145 +- 0.0044 | NOT BETTER |
| t2 | PairMLP + rank map | descriptive | 0.7953 +- 0.0033 | - | 0.8090 +- 0.0083 | descriptive |
| t2 | G3 LightGCN-feat + rank map | descriptive | 0.8049 +- 0.0025 | - | 0.8330 +- 0.0035 | descriptive |
| t2 | TabLogReg on rank-mapped x_b | descriptive | 0.7774 | - | 0.8109 | descriptive |
| t2 | TabGBDT on rank-mapped x_b (invariance check) | descriptive | 0.7923 +- 0.0035 | - | 0.8201 +- 0.0036 | descriptive |

- t1: 5 of 5 declared candidates ran; winner: gym_t1_F1__rm.
- t2: 5 of 5 declared candidates ran; winner: none, the reference stays.

### GraphGym rank distributions (07, best value per dimension)

- t1: norm layer (mean rank 1.75, rank 1 in 50% of 2 groups); dropout 0.3 (mean rank 1.25, rank 1 in 100% of 2 groups); act swish (mean rank 1.25, rank 1 in 100% of 2 groups); aggr sum (mean rank 1.25, rank 1 in 100% of 2 groups); layers 4 (mean rank 1.75, rank 1 in 100% of 2 groups); pre 2 (mean rank 1.75, rank 1 in 50% of 2 groups); post 3 (mean rank 1.50, rank 1 in 100% of 2 groups); conn skip-sum (mean rank 1.50, rank 1 in 100% of 2 groups); lr 0.003 (mean rank 1.25, rank 1 in 100% of 2 groups).
- t2: norm layer (mean rank 1.50, rank 1 in 100% of 2 groups); dropout 0 (mean rank 1.75, rank 1 in 100% of 2 groups); act relu (mean rank 1.25, rank 1 in 100% of 2 groups); aggr mean (mean rank 1.75, rank 1 in 100% of 2 groups); layers 4 (mean rank 1.50, rank 1 in 100% of 2 groups); pre 1 (mean rank 1.75, rank 1 in 100% of 2 groups); post 1 (mean rank 1.50, rank 1 in 50% of 2 groups); conn skip-sum (mean rank 1.25, rank 1 in 100% of 2 groups); lr 0.001 (mean rank 1.75, rank 1 in 100% of 2 groups).

### Rank-map diagnostics (06)

- leg: 21 columns, 5 rank-mapped (mean |skew| 0.97, mean zero share 0.32), 3 zero indicators, mean share of val-116 rows clipped at the supervision range 0.01%.
- hbill: 82 columns, 2 rank-mapped (mean |skew| 1.04, mean zero share 0.44), 2 zero indicators, mean share of val-116 rows clipped at the supervision range 0.00%.
- comm: 4 columns, 2 rank-mapped (mean |skew| 1.33, mean zero share 0.02), 0 zero indicators, mean share of val-116 rows clipped at the supervision range 0.00%.
- tbill: 88 columns, 10 rank-mapped (mean |skew| 1.36, mean zero share 0.19), 3 zero indicators, mean share of val-116 rows clipped at the supervision range 0.00%.
- phi: 22 columns, 14 rank-mapped (mean |skew| 1.53, mean zero share 0.38), 0 zero indicators, mean share of val-116 rows clipped at the supervision range 0.02%.

Full tables: `results/round2_final/leaderboard.md` (both tasks, rules, reproduction gap, supporting tables). Notebook 08 wall time: 183 min.

<!-- round2:end -->

## Round 2: design space (lecture 19) and rank features (lecture 16)

Notebooks `06_rank_map`, `07_graphgym_design` and `08_round2_final` (run in that order; 07 and 08 are resumable).
06 maps every numeric feature through its empirical distribution to a normal (fitted on the supervision Congresses
only). 07 is a GraphGym controlled random search over a generalised heterogeneous GNN (`GymHGNN`, at HeteroSAGE's
parameter budget; for Task 1 it also reads the lineage counts of idea 02): 2 random base designs per task, each
varied one dimension at a time (40 screening runs per task, seed 100, validation 116 only). The search was cut from
5-6 bases to 2 to fit the deadline, so its per-dimension rankings are weak evidence. 08 confirms 5 pre-declared
candidates per task on seeds 0-2 (Task 2 also 3-4) on validation 116 and on a second validation Congress (115,
fit 109-114), then refits and tests once on 117. Adoption: 3-seed val-116 gain over the reference > D_TOL and no
loss on val 115.

**Task 1, Recall@20** (reference = lineage_g3, the round-1 winner)

| Model | Val 116 | Val 115 | Test 117 | d val vs lineage | d test vs lineage | Decision |
|---|---|---|---|---|---|---|
| G1 HeteroSAGE (best baseline) | 0.3746 +- 0.0024 | - | 0.3934 +- 0.0032 | -0.0385 | -0.0601 | baseline |
| G3 + lineage (round 1) | 0.4131 +- 0.0011 | 0.4304 | **0.4535 +- 0.0030** | 0 | 0 | reference |
| G3 + lineage + rank map | 0.4105 +- 0.0015 | 0.4338 | 0.4541 +- 0.0029 | -0.0026 | +0.0006 | not better |
| GymHGNN gym_ref (+ lineage counts) | 0.4163 +- 0.0019 | 0.4333 | 0.4478 +- 0.0010 | +0.0032 | -0.0057 | not better |
| GymHGNN F1 (consensus design) | 0.4194 +- 0.0026 | 0.4282 | 0.4440 +- 0.0068 | +0.0063 | -0.0095 | lost on val 115 |
| GymHGNN F2 (best screened) | 0.4159 +- 0.0020 | 0.4358 | 0.4459 +- 0.0051 | +0.0028 | -0.0076 | not better |
| **GymHGNN F1 + rank map** | **0.4194 +- 0.0021** | 0.4336 | 0.4427 +- 0.0013 | **+0.0063** | -0.0108 | adopted by the rule (see note) |

**Task 2, AUROC** (reference = R-GCN, the best baseline by validation)

| Model | Val 116 | Val 115 | Test 117 | d val vs R-GCN | d test vs R-GCN | Decision |
|---|---|---|---|---|---|---|
| G2 R-GCN (reference) | 0.8043 +- 0.0075 | 0.8064 | 0.8095 +- 0.0022 | 0 | 0 | reference |
| G3 LightGCN-feat (baseline) | 0.8013 +- 0.0074 | - | 0.8252 +- 0.0022 | -0.0030 | +0.0157 | baseline |
| R-GCN + rank map | 0.8043 +- 0.0006 | 0.8177 | 0.8159 +- 0.0018 | +0.0000 | +0.0064 | not better |
| G3 + rank map (descriptive) | 0.8049 +- 0.0025 | - | 0.8330 +- 0.0035 | +0.0006 | +0.0235 | not adoptable |
| GymHGNN gym_ref | 0.8010 +- 0.0085 | 0.8117 | 0.8130 +- 0.0062 | -0.0033 | +0.0035 | not better |
| GymHGNN F1 | 0.8036 +- 0.0066 | 0.8129 | 0.8085 +- 0.0035 | -0.0007 | -0.0010 | not better |
| GymHGNN F2 | 0.7910 +- 0.0019 | 0.8055 | 0.8014 +- 0.0071 | -0.0133 | -0.0081 | not better |
| GymHGNN F1 + rank map | 0.8099 +- 0.0074 | 0.8166 | 0.8145 +- 0.0044 | +0.0057 | +0.0050 | not better (tolerance 0.01) |

**What happened.**
- **Rank features (idea 2) did not help.** Validation moved by -0.003 to +0.004 for every model. Gradient-boosted
  trees were unchanged, as they must be (a sanity check that the transform is monotone). The neural models were
  not suffering from skewed inputs the way we assumed.
- **GraphGym (idea 1).** Task 1's adopted design (F1 + rank map: layer norm, dropout 0.3, swish, sum aggregation,
  4 message-passing layers, 2 pre- and 3 post-processing layers, skip-sum, width 80, lr 3e-3) beats lineage_g3 by +0.0063 on validation 116, just above the 0.005 tolerance. But
  the paired validation difference is not significant, its val-115 gain is only +0.0032, and it is 0.011 lower on
  test. Every GraphGym design scored below lineage_g3 on test. Task 2: nothing passed.
- **GraphGym's per-dimension findings for our tasks** (2 bases, so indicative only): on Task 1, sum aggregation,
  swish, dropout 0.3, skip-sum, lr 3e-3 and 4 layers ranked first. Dropout 0 and batch norm ranked last, the
  opposite of the lecture's average finding. On Task 2, layer norm, ReLU, mean/max aggregation, skip-sum and 4
  layers ranked first. Skip-sum is the only choice that wins on both tasks, which matches the lecture.

**Note on the Task-1 decision.** The pre-registered rule adopts GymHGNN F1 + rank map. The margin (+0.0063 vs
0.005) is within the size of the winner's-curse effect we expect from choosing among 5 candidates, and the second
validation Congress does not confirm it (+0.0032). A stricter rule that requires the tolerance on BOTH validation
Congresses would keep lineage_g3. Changing the rule after seeing the results would have to be reported as such.

**Decision after round 2 (2026-12-05).** The adoption rule is tightened from round 3 on: a change is adopted only if
its 3-seed validation gain over the reference exceeds D_TOL on BOTH validation Congresses (116, fit 109-115; and
115, fit 109-114). This change was made after seeing round 2's results, so it is reported here as such. Under it,
round 2's GymHGNN F1 + rank map is not adopted (+0.0032 on val 115), and lineage_g3 stays the Task-1 reference for
rounds 3 and 4.

## Round 3: prefix supervision (lecture 18)

Notebook `09_prefix_supervision` (module `prefix_supervision.py`; about 90 minutes, resumable). GraphRNN trains a
sequence model on every prefix of the sequence. Here, each training bill gives one example per prefix day
t in a pre-declared set: given everything known at day t (cosponsors so far, stream pair features exact to day t,
already-joined members removed from the pool), who joins in (t, t+30]? Days other than 0 and 7 needed the roster
and censoring columns, which are rebuilt in the module the same way `data.py` builds them (checked). Early
stopping, refit and evaluation are unchanged: always day 0, on the same bills as every baseline. The model is
lineage_g3, trained with a step-matched schedule (the same number of optimizer steps as the reference).
Adoption follows the tightened rule: 3-seed paired gain over lineage_g3 above 0.005 on both val 116 and val 115.

**Task 1, Recall@20** (3 seeds; deltas are seed-paired differences vs lineage_g3 on identical bills)

| Model | Val 116 | Val 115 | Test 117 | d val 116 | d val 115 | d test | Decision |
|---|---|---|---|---|---|---|---|
| G1 HeteroSAGE (best baseline) | 0.3746 +- 0.0024 | - | 0.3934 +- 0.0032 | -0.0385 | - | -0.0601 | baseline |
| lineage_g3 (reference) | 0.4131 +- 0.0011 | 0.4304 +- 0.0040 | 0.4535 +- 0.0030 | 0 | 0 | 0 | reference |
| GymHGNN F1 + rank map (round 2) | 0.4194 +- 0.0021 | 0.4336 +- 0.0024 | 0.4427 +- 0.0013 | +0.0063 | +0.0032 | -0.0108 | not adopted |
| **Prefixes {0, 7, 14, 30}, day 0 = half the loss** | **0.4192 +- 0.0014** | **0.4414 +- 0.0007** | **0.4593 +- 0.0017** | **+0.0061** | **+0.0111** | **+0.0058** | **ADOPTED** |
| Prefixes {0, 7, 14, 30}, uniform weights | 0.4191 +- 0.0033 | 0.4394 +- 0.0013 | 0.4564 +- 0.0036 | +0.0060 | +0.0091 | +0.0029 | passes (second in the declared order) |
| Prefixes {0, 7} (ablation) | 0.4148 +- 0.0017 | - | - | +0.0017 | - | - | descriptive |
| Day-7 prefix only (ablation) | 0.4083 +- 0.0015 | - | - | -0.0048 | - | - | descriptive |
| Prefix {0} only (identity check) | 0.4119 (seed 0) | - | - | 0.0000 | - | - | reproduces lineage_g3 |

Test Recall@10 0.3256 and NDCG@20 0.3061 for the adopted model (lineage_g3: 0.3239, 0.3026).

**What happened.**
- **Prefix supervision is the first change since lineage memory that holds up under the tightened rule.** The
  adopted model gains on every seed in all three evaluations: val 116 +0.0054 to +0.0067, val 115 +0.0067 to
  +0.0159, test +0.0035 to +0.0074. Against the best baseline it is +0.066 Recall@20 on test (0.459 vs 0.393).
- **The ablations show where the gain comes from.** Adding only day 7 gives +0.0017, and training on day 7 alone
  loses 0.0048 (a distribution shift: day-7 prefixes are not day-0 problems). The gain needs the longer prefixes
  (14 and 30), which teach how support keeps growing after the first week.
- **Weighting matters a little.** Keeping day 0 at half of the loss is more stable than uniform weights (sd 0.0014
  vs 0.0033 on val 116) and better on val 115 and test, which is consistent with protecting the evaluation
  distribution.
- **Caveat.** The gain is about 0.006 on val 116, below the 0.01 minimum detectable effect, and the paired bootstrap
  interval on val 116 includes zero ([-0.0013, +0.0129]). The evidence is that all 9 seed-by-evaluation differences are
  positive, not any one interval.

**Decision.** The Task-1 reference becomes lineage_g3 trained on prefixes {0, 7, 14, 30} with day 0 at half the
loss. Task 2 is unaffected (this idea only applies to cosponsor prediction).
