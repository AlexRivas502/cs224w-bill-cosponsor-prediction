# Leaderboard: baselines, round 1 and round 2 (fold 117)

## Task 1 cosponsor prediction (Recall@20, +stream)

t1 Recall@20: round-2 best = gym_t1_F1__rm val116 0.4194 +- 0.0021 (3 seeds), +0.0063 vs best improvement lineage_g3 (0.4131 in-session, 0.4131 cached), +0.0448 vs best baseline G1 HeteroSAGE (0.3746); val115 +0.0032 vs lineage_g3; test117 0.4427 +- 0.0013 vs lineage_g3 0.4535 (cached 0.4535) and G1 HeteroSAGE 0.3934 -> ADOPT.

| section | model | idea | adoptable | params | seeds (v116/v115/test) | val116 mean +- sd | d val116 vs best baseline | d val116 vs best improvement | val116 5-seed d (t2) | val115 mean +- sd | d val115 vs reference | paired 'real' (val116 / test) | test117 mean +- sd [95% CI] | d test vs best baseline | d test vs best improvement | secondary test (R@10, NDCG@20) | runtime s/seed | DECISION |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [A] Baselines (cached, 3 seeds) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [A] | Best heuristic (sponsor_hist) | baseline | n | - | 1/0/1 | 0.2884 | -0.0862 | -0.1246 | - | - | - | - | 0.3071 [0.2906, 0.3246] | -0.0863 | -0.1464 | 0.2035, 0.1931 | 2 | descriptive |
| [A] | PairMLP | baseline | n | 125,146 | 3/0/3 | 0.3672 +- 0.0035 | -0.0074 | -0.0459 | - | - | - | - | 0.3864 +- 0.0029 [0.3686, 0.4068] | -0.0070 | -0.0671 | 0.2514, 0.2413 | 25 | descriptive |
| [A] | G1 HeteroSAGE (best baseline) | baseline | n | 685,914 | 3/0/3 | 0.3746 +- 0.0024 | +0.0000 | -0.0385 | - | - | - | - | 0.3934 +- 0.0032 [0.3744, 0.4141] | +0.0000 | -0.0601 | 0.2541, 0.2446 | 207 | descriptive |
| [A] | G2 R-GCN | baseline | n | 290,866 | 3/0/3 | 0.3743 +- 0.0021 | -0.0004 | -0.0388 | - | - | - | - | 0.3935 +- 0.0047 [0.3745, 0.4147] | +0.0001 | -0.0600 | 0.2569, 0.2453 | 136 | descriptive |
| [A] | G3 LightGCN-feat | baseline | n | 462,692 | 3/0/3 | 0.3708 +- 0.0005 | -0.0039 | -0.0423 | - | - | - | - | 0.3997 +- 0.0007 [0.3813, 0.4195] | +0.0063 | -0.0538 | 0.2604, 0.2487 | 135 | descriptive |
| [B] Best improvement so far |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [B] | G3+lineage (02, cached) | 02 lineage memory | n | - | 3/0/3 | 0.4131 +- 0.0011 | **+0.0385** | +0.0000 | - | - | - | - | 0.4535 +- 0.0030 [0.4362, 0.4726] | +0.0601 | +0.0000 | 0.3239, 0.3026 | 147 | REFERENCE (cached) |
| [B] | G3+lineage (in-session rerun) | 02 lineage memory | n | 498,261 | 3/3/3 | 0.4131 +- 0.0011 | **+0.0385** | +0.0000 | - | 0.4304 +- 0.0040 | - | - | 0.4535 +- 0.0030 [0.4362, 0.4726] | +0.0601 | +0.0000 | 0.3239, 0.3026 | 154 | REFERENCE |
| [C] Round 2, idea 2: rank map |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [C] | G3+lineage + rank map | 06 rank map | y | 507,539 | 3/3/3 | 0.4105 +- 0.0015 | **+0.0359** | -0.0026 | - | 0.4338 +- 0.0022 | +0.0034 | no (-0.0026) / no (+0.0006) | 0.4541 +- 0.0029 [0.4376, 0.4727] | +0.0608 | +0.0006 | 0.3235, 0.3025 | 188 | NOT BETTER |
| [C] | PairMLP + rank map | 06 rank map | n | 126,554 | 3/0/3 | 0.3674 +- 0.0015 | -0.0072 | -0.0456 | - | - | - | yes (-0.0456) / yes (-0.0660) | 0.3875 +- 0.0057 [0.3696, 0.4068] | -0.0058 | -0.0660 | 0.2521, 0.2420 | 29 | descriptive |
| [D] Round 2, idea 1: GraphGym |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [D] | GymHGNN gym_ref (+lineage counts) | 07 GraphGym | y | 685,955 | 3/3/3 | 0.4163 +- 0.0019 | **+0.0416** | +0.0032 | - | 0.4333 +- 0.0012 | +0.0030 | no (+0.0032) / no (-0.0057) | 0.4478 +- 0.0010 [0.4307, 0.4679] | +0.0544 | -0.0057 | 0.3101, 0.2940 | 198 | NOT BETTER |
| [D] | GymHGNN F1 consensus | 07 GraphGym | y | 665,715 | 3/3/3 | 0.4194 +- 0.0026 | **+0.0447** | **+0.0063** | - | 0.4282 +- 0.0020 | -0.0021 | no (+0.0063) / no (-0.0095) | 0.4440 +- 0.0068 [0.4259, 0.4636] | +0.0507 | -0.0095 | 0.3090, 0.2915 | 360 | PROMISING |
| [D] | GymHGNN F2 best single | 07 GraphGym | y | 735,491 | 3/3/3 | 0.4159 +- 0.0020 | **+0.0413** | +0.0028 | - | 0.4358 +- 0.0037 | +0.0055 | no (+0.0028) / no (-0.0076) | 0.4459 +- 0.0051 [0.4291, 0.4655] | +0.0525 | -0.0076 | 0.3138, 0.2930 | 122 | NOT BETTER |
| [E] Combination: F1 + rank map |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [E] | GymHGNN F1 + rank map | 07 + 06 | y | 666,739 | 3/3/3 | 0.4194 +- 0.0021 | **+0.0448** | **+0.0063** | - | 0.4336 +- 0.0024 | +0.0032 | no (+0.0063) / no (-0.0108) | 0.4427 +- 0.0013 [0.4244, 0.4623] | +0.0493 | -0.0108 | 0.3077, 0.2891 | 374 | ADOPT - WINNER |

## Task 2 bill advancement (AUROC, plain)

t2 AUROC: round-2 best = gym_t2_F1__rm val116 0.8099 +- 0.0074 (3 seeds; 5-seed d +0.0076), +0.0057 vs in-session R-GCN (0.8043), vs best baseline (= reference) G2 R-GCN 0.8043 / 0.8095 (cached); best round-1 (not adopted) cascade_g3 0.8083 / 0.8293; val115 +0.0102 vs R-GCN; test117 0.8145 +- 0.0044 vs in-session R-GCN 0.8095 -> NOT BETTER; reference unchanged.

| section | model | idea | adoptable | params | seeds (v116/v115/test) | val116 mean +- sd | d val116 vs best baseline | d val116 vs reference R-GCN | val116 5-seed d (t2) | val115 mean +- sd | d val115 vs reference | paired 'real' (val116 / test) | test117 mean +- sd [95% CI] | d test vs best baseline | d test vs reference | secondary test (AP, R@20/100/500) | runtime s/seed | DECISION |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [A] Baselines (cached, 3 seeds) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [A] | Best heuristic (eb_committee) | baseline | n | - | 1/0/1 | 0.7712 | -0.0330 | -0.0330 | - | - | - | - | 0.7258 [0.6876, 0.7607] | -0.0837 | -0.0837 | 0.0788, 0.0061/0.0449/0.1943 | 0 | descriptive |
| [A] | PairMLP | baseline | n | 124,922 | 3/0/3 | 0.7923 +- 0.0034 | -0.0120 | -0.0120 | - | - | - | - | 0.8014 +- 0.0045 [0.7675, 0.8294] | -0.0081 | -0.0081 | 0.1350, 0.0156/0.0815/0.2509 | 6 | descriptive |
| [A] | G1 HeteroSAGE | baseline | n | 685,690 | 3/0/3 | 0.8014 +- 0.0041 | -0.0029 | -0.0029 | - | - | - | - | 0.8048 +- 0.0050 [0.7703, 0.8328] | -0.0047 | -0.0047 | 0.1509, 0.0192/0.0833/0.2711 | 141 | descriptive |
| [A] | G2 R-GCN (best baseline) | baseline | n | 290,642 | 3/0/3 | 0.8043 +- 0.0075 | +0.0000 | +0.0000 | - | - | - | - | 0.8095 +- 0.0022 [0.7761, 0.8383] | +0.0000 | +0.0000 | 0.1543, 0.0174/0.0815/0.2885 | 99 | REFERENCE (cached) |
| [A] | G3 LightGCN-feat | baseline | n | 462,468 | 3/0/3 | 0.8013 +- 0.0074 | -0.0030 | -0.0030 | - | - | - | - | 0.8252 +- 0.0022 [0.7968, 0.8499] | +0.0157 | +0.0157 | 0.1618, 0.0174/0.0916/0.2949 | 65 | descriptive |
| [A] | TabGBDT | baseline | n | - | 3/0/3 | 0.7923 +- 0.0035 | -0.0120 | -0.0120 | - | - | - | - | 0.8201 +- 0.0036 [0.7916, 0.8455] | +0.0106 | +0.0106 | 0.1515, 0.0156/0.0806/0.2738 | 6 | descriptive |
| [A] | G2 R-GCN (in-session rerun) | reference | n | 290,642 | 5/3/3 | 0.8043 +- 0.0075 | +0.0000 | +0.0000 | - | 0.8064 +- 0.0055 | - | - | 0.8095 +- 0.0022 [0.7761, 0.8383] | +0.0000 | +0.0000 | 0.1543, 0.0174/0.0815/0.2885 | 81 | REFERENCE |
| [B] Best improvement so far |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [B] | Coalition cascade on G3 (04, cached; not adopted in round 1) | 04 coalition cascade | n | - | 3/0/3 | 0.8083 +- 0.0062 | +0.0040 | +0.0040 | - | - | - | - | 0.8293 +- 0.0066 [0.7990, 0.8540] | +0.0198 | +0.0198 | 0.1657, 0.0147/0.0907/0.2995 | 158 | descriptive (not adopted) |
| [C] Round 2, idea 2: rank map |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [C] | G2 R-GCN + rank map | 06 rank map | y | 292,050 | 5/3/3 | 0.8043 +- 0.0006 | +0.0000 | +0.0000 | +0.0006 | 0.8177 +- 0.0031 | +0.0113 | no (+0.0000) / no (+0.0064) | 0.8159 +- 0.0018 [0.7823, 0.8423] | +0.0064 | +0.0064 | 0.1512, 0.0183/0.0888/0.2656 | 81 | NOT BETTER |
| [C] | PairMLP + rank map | 06 rank map | n | 126,330 | 3/0/3 | 0.7953 +- 0.0033 | -0.0089 | -0.0089 | - | - | - | no (-0.0089) / no (-0.0005) | 0.8090 +- 0.0083 [0.7780, 0.8355] | -0.0005 | -0.0005 | 0.1329, 0.0147/0.0760/0.2491 | 7 | descriptive |
| [C] | G3 LightGCN-feat + rank map | 06 rank map | n | 471,618 | 3/0/3 | 0.8049 +- 0.0025 | +0.0006 | +0.0006 | - | - | - | no (+0.0006) / yes (+0.0235) | 0.8330 +- 0.0035 [0.8054, 0.8571] | +0.0235 | +0.0235 | 0.1685, 0.0137/0.0998/0.3077 | 67 | descriptive |
| [C] | TabLogReg on rank-mapped x_b | 06 rank map | n | - | 1/0/1 | 0.7774 | -0.0268 | -0.0184 | - | - | - | yes (-0.0184) / no (+0.0021) | 0.8109 [0.7784, 0.8363] | +0.0014 | +0.0021 | 0.1360, 0.0165/0.0797/0.2555 | 9 | descriptive |
| [C] | TabGBDT on rank-mapped x_b (invariance) | 06 rank map | n | - | 3/0/3 | 0.7923 +- 0.0035 | -0.0120 | -0.0120 | - | - | - | no (-0.0120) / no (+0.0106) | 0.8201 +- 0.0036 [0.7916, 0.8455] | +0.0106 | +0.0106 | 0.1515, 0.0156/0.0806/0.2738 | 8 | descriptive |
| [D] Round 2, idea 1: GraphGym |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [D] | GymHGNN gym_ref | 07 GraphGym | y | 685,690 | 5/3/3 | 0.8010 +- 0.0085 | -0.0033 | -0.0033 | +0.0011 | 0.8117 +- 0.0019 | +0.0052 | no (-0.0033) / no (+0.0035) | 0.8130 +- 0.0062 [0.7796, 0.8403] | +0.0035 | +0.0035 | 0.1511, 0.0192/0.0842/0.2775 | 116 | NOT BETTER |
| [D] | GymHGNN F1 consensus | 07 GraphGym | y | 579,946 | 5/3/3 | 0.8036 +- 0.0066 | -0.0007 | -0.0007 | +0.0002 | 0.8129 +- 0.0016 | +0.0065 | no (-0.0007) / no (-0.0010) | 0.8085 +- 0.0035 [0.7747, 0.8363] | -0.0010 | -0.0010 | 0.1472, 0.0174/0.0824/0.2720 | 210 | NOT BETTER |
| [D] | GymHGNN F2 best single | 07 GraphGym | y | 633,066 | 5/3/3 | 0.7910 +- 0.0019 | -0.0133 | -0.0133 | -0.0079 | 0.8055 +- 0.0033 | -0.0010 | no (-0.0133) / no (-0.0081) | 0.8014 +- 0.0071 [0.7672, 0.8285] | -0.0081 | -0.0081 | 0.1272, 0.0137/0.0687/0.2454 | 265 | NOT BETTER |
| [E] Combination: F1 + rank map |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| [E] | GymHGNN F1 + rank map | 07 + 06 | y | 580,970 | 5/3/3 | 0.8099 +- 0.0074 | +0.0057 | +0.0057 | +0.0076 | 0.8166 +- 0.0025 | +0.0102 | no (+0.0057) / no (+0.0050) | 0.8145 +- 0.0044 [0.7815, 0.8417] | +0.0050 | +0.0050 | 0.1616, 0.0229/0.0916/0.2729 | 264 | NOT BETTER |

## Rules and reproduction

Rules. Validation decides: screening on val 116 (fold 117: fit 109-115), the confirmation guard on val 115 (fold 116: fit 109-114). ADOPT iff the 3-seed val116 mean gain over the in-session reference (t1 lineage_g3, t2 R-GCN, same bills, seeds 0-2) is > D_TOL (0.005 Recall@20 / 0.01 AUROC) AND the 3-seed val115 gain is > 0; for t2 the 5-seed (seeds 0-4) val116 gain must also stay > D_TOL. PROMISING = only the val116 rule holds. n candidates = 5 adoptable cells per task (multiplicity). GraphGym screening used seed 100 only, so no reported number comes from a seed that took part in selection. Test 117 was computed once, after SELECTION.json was written and its hash checked, and enters no rule. The 'real' flag is the project rule (|mean diff| >= MDE 0.01 and every seed's sponsor-clustered paired CI excludes 0). Congress 118 is locked and never scored; 119 is excluded. Bold = validation delta larger than D_TOL. Deltas vs the reference use the in-session rerun (paired by seed) when it exists, else the cached value. Runtime = validation fit + refit per seed (8 threads).

- t1 in-session lineage_g3 (08) minus cached: val116 mean +0.0000, max |seed diff| 0.0000 (seeds [0, 1, 2]); test117 mean +0.0000, max |seed diff| 0.0000 (seeds [0, 1, 2]).
- t2 in-session R-GCN (08) minus cached: val116 mean +0.0000, max |seed diff| 0.0000 (seeds [0, 1, 2]); test117 mean +0.0000, max |seed diff| 0.0000 (seeds [0, 1, 2]).

## GraphGym rank distribution per design dimension (07, screening seed 100, val 116)

| dim | value | t1 mean rank | t1 % rank 1 | t1 n groups | t2 mean rank | t2 % rank 1 | t2 n groups |
|---|---|---|---|---|---|---|---|
| norm | none | 2.00 | 50.0 | 2 | 2.00 | 50.0 | 2 |
| norm | layer | 1.75 | 50.0 | 2 | 1.50 | 100.0 | 2 |
| norm | batch | 2.25 | 0.0 | 2 | 2.50 | 50.0 | 2 |
| dropout | 0 | 3.00 | 0.0 | 2 | 1.75 | 100.0 | 2 |
| dropout | 0.3 | 1.25 | 100.0 | 2 | 1.75 | 100.0 | 2 |
| dropout | 0.6 | 1.75 | 50.0 | 2 | 2.50 | 50.0 | 2 |
| act | relu | 3.00 | 0.0 | 2 | 1.25 | 100.0 | 2 |
| act | prelu | 1.75 | 50.0 | 2 | 2.25 | 50.0 | 2 |
| act | swish | 1.25 | 100.0 | 2 | 2.50 | 0.0 | 2 |
| aggr | mean | 2.50 | 0.0 | 2 | 1.75 | 100.0 | 2 |
| aggr | max | 2.25 | 50.0 | 2 | 1.75 | 100.0 | 2 |
| aggr | sum | 1.25 | 100.0 | 2 | 2.50 | 50.0 | 2 |
| layers | 1 | 2.75 | 50.0 | 2 | 2.50 | 50.0 | 2 |
| layers | 2 | 2.75 | 50.0 | 2 | 3.50 | 0.0 | 2 |
| layers | 3 | 2.75 | 50.0 | 2 | 2.50 | 50.0 | 2 |
| layers | 4 | 1.75 | 100.0 | 2 | 1.50 | 100.0 | 2 |
| pre | 1 | 2.25 | 50.0 | 2 | 1.75 | 100.0 | 2 |
| pre | 2 | 1.75 | 50.0 | 2 | 1.75 | 100.0 | 2 |
| pre | 3 | 2.00 | 50.0 | 2 | 2.50 | 50.0 | 2 |
| post | 1 | 2.25 | 50.0 | 2 | 1.50 | 50.0 | 2 |
| post | 2 | 2.25 | 50.0 | 2 | 1.75 | 50.0 | 2 |
| post | 3 | 1.50 | 100.0 | 2 | 2.75 | 0.0 | 2 |
| conn | stack | 2.25 | 50.0 | 2 | 3.00 | 0.0 | 2 |
| conn | skip-sum | 1.50 | 100.0 | 2 | 1.25 | 100.0 | 2 |
| conn | skip-cat | 2.25 | 50.0 | 2 | 1.75 | 50.0 | 2 |
| lr | 0.001 | 3.00 | 0.0 | 2 | 1.75 | 100.0 | 2 |
| lr | 0.003 | 1.25 | 100.0 | 2 | 1.75 | 100.0 | 2 |
| lr | 0.01 | 1.75 | 50.0 | 2 | 2.50 | 50.0 | 2 |

## Rank-map column diagnostics (06, supervision 109-115, drift on 116)

| node_type | cls | columns | mean_abs_skew | mean_zero_share | indicators | pct_val_clipped |
|---|---|---|---|---|---|---|
| leg | binary | 16 | 1.995 | 0.68 | 0 | 0.0 |
| leg | rank | 5 | 0.973 | 0.32 | 3 | 0.01 |
| hbill | binary | 16 | 3.996 | 0.795 | 0 | 0.0 |
| hbill | rank | 2 | 1.037 | 0.437 | 2 | 0.0 |
| hbill | title_z | 64 | 1.08 | 0.0 | 0 | 0.0 |
| comm | binary | 2 | 3.157 | 0.756 | 0 | 0.0 |
| comm | rank | 2 | 1.328 | 0.024 | 0 | 0.0 |
| tbill | binary | 14 | 4.799 | 0.646 | 0 | 0.0 |
| tbill | rank | 10 | 1.355 | 0.194 | 3 | 0.0 |
| tbill | title_z | 64 | 1.074 | 0.0 | 0 | 0.0 |
| phi | rank | 14 | 1.529 | 0.381 | 0 | 0.02 |
| phi | binary | 8 | 3.217 | 0.732 | 0 | 0.0 |

Most skewed rank-mapped columns:

| node_type | column | cls | sup_skew | sup_zero_share | indicator | pct_val_clipped |
|---|---|---|---|---|---|---|
| leg | sponsor_eb_rate | rank | 2.727 | 0.0 | False | 0.0 |
| phi | rw1_w | rank | 2.532 | 0.602 | False | 0.0 |
| phi | rw1_st | rank | 2.455 | 0.523 | False | 0.0 |
| tbill | sp_eb_rate | rank | 2.424 | 0.0 | False | 0.0 |
| phi | recip_st | rank | 2.276 | 0.789 | False | 0.0 |
| phi | sh_st | rank | 2.045 | 0.757 | False | 0.0 |
| tbill | n_referral_comms_t0 | rank | 2.013 | 0.017 | False | 0.01 |
| phi | rw2_st | rank | 2.002 | 0.039 | False | 0.0 |
| phi | rw2_w | rank | 1.971 | 0.24 | False | 0.0 |
| phi | recip_w | rank | 1.866 | 0.627 | False | 0.0 |
| phi | pop_w | rank | -1.765 | 0.141 | False | 0.18 |
| phi | sh_w | rank | 1.707 | 0.602 | False | 0.0 |

## Every idea so far (validation decides; d vs the round-2 reference uses its in-session value when available)

### t1 Recall@20

| idea | model | primary | val116 | d val vs best baseline | d val vs lineage_g3 | test117 | d test vs best baseline | verdict |
|---|---|---|---|---|---|---|---|---|
| 01 | 01 Boosted residual, G3 residual (B1) | y | 0.3644 +- 0.0011 | -0.0102 | -0.0487 | 0.3891 +- 0.0036 | -0.0043 | not better |
| 01 | 01 Boosted residual, PairMLP residual |  | 0.3600 +- 0.0019 | -0.0146 | -0.0531 | 0.3779 +- 0.0027 | -0.0155 | not better |
| 01 | 01 GBDT offset alone |  | 0.3400 | -0.0346 | -0.0731 | 0.3591 | -0.0343 | not better |
| 02 | 02 G3+lineage | y | 0.4131 +- 0.0011 | +0.0385 | +0.0000 | 0.4535 +- 0.0030 | +0.0601 | promising, adopted as the round-2 reference |
| 02 | 02 PairMLP+lineage counts |  | 0.4080 +- 0.0022 | +0.0334 | -0.0051 | 0.4426 +- 0.0042 | +0.0493 | promising, adopted as the round-2 reference |
| 03 | 03 Survival auxiliary (t1) | y | 0.3725 +- 0.0031 | -0.0022 | -0.0406 | 0.3972 +- 0.0012 | +0.0038 | not better |
| 04 | 04 Coalition cascade on G3 | y | 0.3751 +- 0.0026 | +0.0004 | -0.0380 | 0.4029 +- 0.0032 | +0.0096 | not better |
| 05 | 05 StreamSnap | y | 0.3774 +- 0.0004 | +0.0028 | -0.0357 | 0.4059 +- 0.0019 | +0.0126 | not better |
| 05 | 05 StreamSnap, zero-stream ablation |  | 0.3727 +- 0.0024 | -0.0019 | -0.0404 | 0.3974 +- 0.0028 | +0.0040 | not better |
| 08 | 08 G3+lineage (in-session reference) |  | 0.4131 +- 0.0011 | +0.0385 | +0.0000 | 0.4535 +- 0.0030 | +0.0601 | reference |
| 08 | 08 G3+lineage + rank map | y | 0.4105 +- 0.0015 | +0.0359 | -0.0026 | 0.4541 +- 0.0029 | +0.0608 | NOT BETTER |
| 08 | 08 GymHGNN gym_ref |  | 0.4163 +- 0.0019 | +0.0416 | +0.0032 | 0.4478 +- 0.0010 | +0.0544 | NOT BETTER |
| 08 | 08 GymHGNN F1 (consensus) | y | 0.4194 +- 0.0026 | +0.0447 | +0.0063 | 0.4440 +- 0.0068 | +0.0507 | PROMISING |
| 08 | 08 GymHGNN F2 (best single) |  | 0.4159 +- 0.0020 | +0.0413 | +0.0028 | 0.4459 +- 0.0051 | +0.0525 | NOT BETTER |
| 08 | 08 GymHGNN F1 + rank map |  | 0.4194 +- 0.0021 | +0.0448 | +0.0063 | 0.4427 +- 0.0013 | +0.0493 | ADOPT |
| 08 | 08 PairMLP + rank map |  | 0.3674 +- 0.0015 | -0.0072 | -0.0456 | 0.3875 +- 0.0057 | -0.0058 | descriptive |

### t2 AUROC

| idea | model | primary | val116 | d val vs best baseline | d val vs R-GCN | test117 | d test vs best baseline | verdict |
|---|---|---|---|---|---|---|---|---|
| 01 | 01 Boosted residual, G3 residual (B1) | y | 0.8072 +- 0.0086 | +0.0029 | +0.0029 | 0.7982 +- 0.0065 | -0.0114 | not better |
| 01 | 01 Boosted residual, PairMLP residual |  | 0.7970 +- 0.0047 | -0.0073 | -0.0073 | 0.8157 +- 0.0144 | +0.0062 | not better |
| 01 | 01 GBDT offset alone |  | 0.7958 | -0.0085 | -0.0085 | 0.8211 | +0.0116 | not better |
| 02 | 02 G3+lineage | y | 0.7998 +- 0.0048 | -0.0045 | -0.0045 | 0.8291 +- 0.0064 | +0.0196 | not better |
| 02 | 02 PairMLP+lineage counts |  | 0.7952 +- 0.0021 | -0.0091 | -0.0091 | 0.8128 +- 0.0014 | +0.0033 | not better |
| 03 | 03 Survival multitask | y | 0.7990 +- 0.0037 | -0.0053 | -0.0053 | 0.8321 +- 0.0051 | +0.0226 | not better |
| 03 | 03 Hazard only |  | 0.8024 +- 0.0052 | -0.0018 | -0.0018 | 0.8262 +- 0.0060 | +0.0167 | not better |
| 04 | 04 Coalition cascade on G3 | y | 0.8083 +- 0.0062 | +0.0040 | +0.0040 | 0.8293 +- 0.0066 | +0.0198 | not better (best round-1 t2 validation) |
| 04 | 04 Cascade, no Task-1 auxiliary |  | 0.7984 +- 0.0051 | -0.0059 | -0.0059 | 0.8219 +- 0.0040 | +0.0124 | not better (best round-1 t2 validation) |
| 08 | 08 G2 R-GCN (in-session reference) |  | 0.8043 +- 0.0075 | +0.0000 | +0.0000 | 0.8095 +- 0.0022 | +0.0000 | reference |
| 08 | 08 G2 R-GCN + rank map | y | 0.8043 +- 0.0006 | +0.0000 | +0.0000 | 0.8159 +- 0.0018 | +0.0064 | NOT BETTER |
| 08 | 08 GymHGNN gym_ref |  | 0.8010 +- 0.0085 | -0.0033 | -0.0033 | 0.8130 +- 0.0062 | +0.0035 | NOT BETTER |
| 08 | 08 GymHGNN F1 (consensus) | y | 0.8036 +- 0.0066 | -0.0007 | -0.0007 | 0.8085 +- 0.0035 | -0.0010 | NOT BETTER |
| 08 | 08 GymHGNN F2 (best single) |  | 0.7910 +- 0.0019 | -0.0133 | -0.0133 | 0.8014 +- 0.0071 | -0.0081 | NOT BETTER |
| 08 | 08 GymHGNN F1 + rank map |  | 0.8099 +- 0.0074 | +0.0057 | +0.0057 | 0.8145 +- 0.0044 | +0.0050 | NOT BETTER |
| 08 | 08 PairMLP + rank map |  | 0.7953 +- 0.0033 | -0.0089 | -0.0089 | 0.8090 +- 0.0083 | -0.0005 | descriptive |
| 08 | 08 G3 LightGCN-feat + rank map |  | 0.8049 +- 0.0025 | +0.0006 | +0.0006 | 0.8330 +- 0.0035 | +0.0235 | descriptive |
| 08 | 08 TabLogReg on rank-mapped x_b |  | 0.7774 | -0.0268 | -0.0268 | 0.8109 | +0.0014 | descriptive |
| 08 | 08 TabGBDT on rank-mapped x_b |  | 0.7923 +- 0.0035 | -0.0120 | -0.0120 | 0.8201 +- 0.0036 | +0.0106 | descriptive |
