# Leaderboard: baselines and improvement rounds (fold 117)

Generated 2026-12-05T00:28:15 by `improvements.leaderboard` (registry `notebooks/improvements/results/registry.json`).

Test 117 is reported only and never used for selection. Adoption is judged on validation 116 against the reference of the round (the best learned baseline or earlier adopted improvement), by more than config.D_TOL, and for round-2 picks also requires the 115 guard (positive mean gain on validation 115 and at least 2 of 3 seeds). Bold rows: best baseline and current reference; `->` marks the best model by validation now.

## Sources

| source | file | rows |
|---|---|---|
| baselines | notebooks/baselines_results/reference_fold117_3seeds/results.csv | 420 |
| boosted_residual | notebooks/improvements/results/boosted_residual/results.csv | 126 |
| coalition_cascade | notebooks/improvements/results/coalition_cascade/results.csv | 90 |
| lineage_memory | notebooks/improvements/results/lineage_memory/results.csv | 108 |
| rank_map | notebooks/improvements/results/rank_map/results.csv | 264 |
| stream_snap | notebooks/improvements/results/stream_snap/results.csv | 36 |
| survival_multitask | notebooks/improvements/results/survival_multitask/results.csv | 90 |


### t1: Recall@20 (fold 117, val 116 decides, test 117 reported)
- Best baseline: G1 HeteroSAGE (val 0.3746 / test 0.3934)
- Current reference before round 2: 02 G3+lineage (val 0.4131 / test 0.4535; val +0.0385 vs best baseline)
- Best model now by val: 02 G3+lineage (val 0.4131 / test 0.4535; val +0.0385 vs best baseline, +0.0000 vs reference; 115 check -; adopted yes)
- No model beats the reference 02 G3+lineage on validation (D_TOL 0.005): the reference stays.
- D_TOL used: 0.005 Recall@20 (config.D_TOL['t1']).

| Model | Round/idea | Val Recall@20 | Test Recall@20 [95% CI] | Seeds (val/test) | dVal vs best baseline | dTest vs best baseline | dVal vs reference | dTest vs reference | 115 check | Adopted? | Recall@10 val / test | NDCG@20 val / test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sponsor_hist | heuristic | 0.2884 | 0.3071 [-] | 1/1 | -0.0862 | -0.0863 | -0.1246 | -0.1464 | - | - | 0.1885 / 0.2035 | 0.1885 / 0.1931 |
| PairMLP | baseline | 0.3672 +- 0.0035 | 0.3864 +- 0.0029 [0.3793, 0.3935] | 3/3 | -0.0074 | -0.0070 | -0.0459 | -0.0671 | - | - | 0.2408 / 0.2514 | 0.2413 / 0.2413 |
| **G1 HeteroSAGE** | baseline | 0.3746 +- 0.0024 | 0.3934 +- 0.0032 [0.3854, 0.4013] | 3/3 | - | - | -0.0385 | -0.0601 | - | - | 0.2460 / 0.2541 | 0.2449 / 0.2446 |
| G2 R-GCN | baseline | 0.3743 +- 0.0021 | 0.3935 +- 0.0047 [0.3818, 0.4053] | 3/3 | -0.0004 | +0.0001 | -0.0388 | -0.0600 | - | - | 0.2453 / 0.2569 | 0.2450 / 0.2453 |
| G3 LightGCN-feat | baseline | 0.3708 +- 0.0005 | 0.3997 +- 0.0007 [0.3979, 0.4014] | 3/3 | -0.0039 | +0.0063 | -0.0423 | -0.0538 | - | - | 0.2412 / 0.2604 | 0.2423 / 0.2487 |
| 01 Boosted residual, G3 residual | R1/01 | 0.3644 +- 0.0011 | 0.3891 +- 0.0036 [0.3801, 0.3981] | 3/3 | -0.0102 | -0.0043 | -0.0487 | -0.0644 | - | no | 0.2377 / 0.2500 | 0.2343 / 0.2364 |
| 01 Boosted residual, PairMLP residual | R1/01 | 0.3600 +- 0.0019 | 0.3779 +- 0.0027 [0.3711, 0.3847] | 3/3 | -0.0146 | -0.0155 | -0.0531 | -0.0756 | - | no | 0.2315 / 0.2405 | 0.2321 / 0.2305 |
| 01 GBDT offset alone | R1/01 | 0.3400 | 0.3591 [-] | 1/1 | -0.0346 | -0.0343 | -0.0731 | -0.0944 | - | no | 0.2185 / 0.2270 | 0.2224 / 0.2178 |
| -> **02 G3+lineage** | R1/02 | 0.4131 +- 0.0011 | 0.4535 +- 0.0030 [0.4460, 0.4609] | 3/3 | +0.0385 | +0.0601 | - | - | - | yes | 0.2854 / 0.3239 | 0.2815 / 0.3026 |
| 02 PairMLP+lineage counts | R1/02 | 0.4080 +- 0.0022 | 0.4426 +- 0.0042 [0.4321, 0.4532] | 3/3 | +0.0334 | +0.0493 | -0.0051 | -0.0109 | - | no | 0.2810 / 0.3083 | 0.2762 / 0.2919 |
| 03 Survival auxiliary (t1) | R1/03 | 0.3725 +- 0.0031 | 0.3972 +- 0.0012 [0.3943, 0.4002] | 3/3 | -0.0022 | +0.0038 | -0.0406 | -0.0563 | - | no | 0.2440 / 0.2601 | 0.2443 / 0.2464 |
| 04 Coalition cascade on G3 | R1/04 | 0.3751 +- 0.0026 | 0.4029 +- 0.0032 [0.3949, 0.4110] | 3/3 | +0.0004 | +0.0096 | -0.0380 | -0.0505 | - | no | 0.2457 / 0.2664 | 0.2447 / 0.2525 |
| 05 StreamSnap | R1/05 | 0.3774 +- 0.0004 | 0.4059 +- 0.0019 [0.4013, 0.4106] | 3/3 | +0.0028 | +0.0126 | -0.0357 | -0.0476 | - | no | 0.2494 / 0.2678 | 0.2458 / 0.2552 |
| 05 StreamSnap, zero-stream ablation | R1/05 | 0.3727 +- 0.0024 | 0.3974 +- 0.0028 [0.3903, 0.4044] | 3/3 | -0.0019 | +0.0040 | -0.0404 | -0.0561 | - | no | 0.2419 / 0.2626 | 0.2421 / 0.2495 |

### t2: AUROC (fold 117, val 116 decides, test 117 reported)
- Best baseline: G2 R-GCN (val 0.8043 / test 0.8095)
- Current reference before round 2: G2 R-GCN (val 0.8043 / test 0.8095; val +0.0000 vs best baseline)
- Best model now by val: 04 Coalition cascade on G3 (val 0.8083 / test 0.8293; val +0.0040 vs best baseline, +0.0040 vs reference; 115 check -; adopted no)
- 04 Coalition cascade on G3 beats the reference by +0.0040 on validation (D_TOL 0.01): not adopted.
- D_TOL used: 0.01 AUROC (config.D_TOL['t2']).

| Model | Round/idea | Val AUROC | Test AUROC [95% CI] | Seeds (val/test) | dVal vs best baseline | dTest vs best baseline | dVal vs reference | dTest vs reference | 115 check | Adopted? | AP val / test | Recall@20 val / test | Recall@100 val / test | Recall@500 val / test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eb_committee | heuristic | 0.7712 | 0.7258 [-] | 1/1 | -0.0330 | -0.0837 | -0.0330 | -0.0837 | - | - | 0.1241 / 0.0788 | 0.0059 / 0.0061 | 0.0389 / 0.0449 | 0.2034 / 0.1943 |
| PairMLP | baseline | 0.7923 +- 0.0034 | 0.8014 +- 0.0045 [0.7902, 0.8126] | 3/3 | -0.0120 | -0.0081 | -0.0120 | -0.0081 | - | - | 0.1732 / 0.1350 | 0.0197 / 0.0156 | 0.0767 / 0.0815 | 0.2315 / 0.2509 |
| G1 HeteroSAGE | baseline | 0.8014 +- 0.0041 | 0.8048 +- 0.0050 [0.7923, 0.8173] | 3/3 | -0.0029 | -0.0047 | -0.0029 | -0.0047 | - | - | 0.1922 / 0.1509 | 0.0238 / 0.0192 | 0.0849 / 0.0833 | 0.2451 / 0.2711 |
| **G2 R-GCN** | baseline | 0.8043 +- 0.0075 | 0.8095 +- 0.0022 [0.8039, 0.8151] | 3/3 | - | - | - | - | - | - | 0.1945 / 0.1543 | 0.0244 / 0.0174 | 0.0862 / 0.0815 | 0.2437 / 0.2885 |
| G3 LightGCN-feat | baseline | 0.8013 +- 0.0074 | 0.8252 +- 0.0022 [0.8198, 0.8307] | 3/3 | -0.0030 | +0.0157 | -0.0030 | +0.0157 | - | - | 0.1865 / 0.1618 | 0.0217 / 0.0174 | 0.0862 / 0.0916 | 0.2349 / 0.2949 |
| TabGBDT | baseline | 0.7923 +- 0.0035 | 0.8201 +- 0.0036 [0.8110, 0.8291] | 3/3 | -0.0120 | +0.0106 | -0.0120 | +0.0106 | - | - | 0.1644 / 0.1515 | 0.0170 / 0.0156 | 0.0740 / 0.0806 | 0.2193 / 0.2738 |
| 01 Boosted residual, G3 residual | R1/01 | 0.8072 +- 0.0086 | 0.7982 +- 0.0065 [0.7820, 0.8143] | 3/3 | +0.0029 | -0.0114 | +0.0029 | -0.0114 | - | no | 0.1788 / 0.1500 | 0.0163 / 0.0183 | 0.0699 / 0.0907 | 0.2519 / 0.2784 |
| 01 Boosted residual, PairMLP residual | R1/01 | 0.7970 +- 0.0047 | 0.8157 +- 0.0144 [0.7800, 0.8514] | 3/3 | -0.0073 | +0.0062 | -0.0073 | +0.0062 | - | no | 0.1772 / 0.1504 | 0.0170 / 0.0165 | 0.0794 / 0.0888 | 0.2363 / 0.2720 |
| 01 GBDT offset alone | R1/01 | 0.7958 | 0.8211 [-] | 1/1 | -0.0085 | +0.0116 | -0.0085 | +0.0116 | - | no | 0.1708 / 0.1541 | 0.0224 / 0.0137 | 0.0733 / 0.0907 | 0.2098 / 0.2747 |
| 02 G3+lineage | R1/02 | 0.7998 +- 0.0048 | 0.8291 +- 0.0064 [0.8133, 0.8449] | 3/3 | -0.0045 | +0.0196 | -0.0045 | +0.0196 | - | no | 0.1891 / 0.1720 | 0.0204 / 0.0238 | 0.0794 / 0.0788 | 0.2519 / 0.2930 |
| 02 PairMLP+lineage counts | R1/02 | 0.7952 +- 0.0021 | 0.8128 +- 0.0014 [0.8094, 0.8163] | 3/3 | -0.0091 | +0.0033 | -0.0091 | +0.0033 | - | no | 0.1770 / 0.1494 | 0.0190 / 0.0211 | 0.0686 / 0.0778 | 0.2424 / 0.2628 |
| 03 Survival multitask | R1/03 | 0.7990 +- 0.0037 | 0.8321 +- 0.0051 [0.8195, 0.8447] | 3/3 | -0.0053 | +0.0226 | -0.0053 | +0.0226 | - | no | 0.1745 / 0.1688 | 0.0204 / 0.0165 | 0.0747 / 0.1007 | 0.2349 / 0.2866 |
| 03 Hazard only | R1/03 | 0.8024 +- 0.0052 | 0.8262 +- 0.0060 [0.8112, 0.8411] | 3/3 | -0.0018 | +0.0167 | -0.0018 | +0.0167 | - | no | 0.1746 / 0.1609 | 0.0204 / 0.0147 | 0.0760 / 0.0879 | 0.2274 / 0.3049 |
| -> 04 Coalition cascade on G3 | R1/04 | 0.8083 +- 0.0062 | 0.8293 +- 0.0066 [0.8128, 0.8458] | 3/3 | +0.0040 | +0.0198 | +0.0040 | +0.0198 | - | no | 0.1992 / 0.1657 | 0.0183 / 0.0147 | 0.0903 / 0.0907 | 0.2621 / 0.2995 |
| 04 Cascade, no Task-1 auxiliary | R1/04 | 0.7984 +- 0.0051 | 0.8219 +- 0.0040 [0.8119, 0.8318] | 3/3 | -0.0059 | +0.0124 | -0.0059 | +0.0124 | - | no | 0.1811 / 0.1633 | 0.0197 / 0.0174 | 0.0883 / 0.0897 | 0.2240 / 0.2995 |

## Selection notes (115 guard, fold-116 rows; not in the tables)

- no selection.json or recipe.json yet

0 fold-116 rows (115 guard) are excluded from the tables.

## Footnotes

- Superseded slugs (excluded; --all shows them): rank_map (Rank map pilot (validation only; superseded by rank_features); 264 rows)
- `notebooks/improvements/registry.json` (round-1 / pilot schema) is superseded by `results/registry.json` and left untouched; rank_features and design_space still read it for their run-time reference.
- 95% CI = mean +- t(0.975, n-1) * sd / sqrt(n) over seeds; n = 1 shows [-]. Heuristics have one deterministic run. t1 rows use the '+stream' protocol; a heuristic without a stream run shows '(plain)'.
- note: rank_features decision (rf_verdict): notebooks/improvements/results/rank_features/verdict.json not found (skipped)
- note: design_search_t1 decision (selection): notebooks/improvements/results/design_search_t1/selection.json not found (skipped)
- note: design_search_t2 decision (selection): notebooks/improvements/results/design_search_t2/selection.json not found (skipped)
- note: combined decision (recipe): notebooks/improvements/results/combined/recipe.json not found (skipped)
- note: rank_features (round 2, idea 06): no results.csv yet (skipped)
- note: design_search_t1 (round 2, idea 07): no results.csv yet (skipped)
- note: design_search_t2 (round 2, idea 08): no results.csv yet (skipped)
- note: combined (round 2, idea 09): no results.csv yet (skipped)
