# Technical Appendix: Predicting Bill Advancement and Cosponsorship with Graph Deep Learning on Congress.gov Data

Andrew Dana Lawlor and Alejandro Rivas Rojas, Stanford CS224W. Companion to the blog post.

This appendix holds the exact definitions, configurations and complete result tables that the blog post summarizes. Section letters are stable so the post can cite them. Unless a table says otherwise, learned models are the mean over 10 seeds (0-9), brackets are 95% bootstrap intervals clustered by sponsor (averaged over seeds), "val" is the validation Congress and "test" the test Congress of the fold.

## A. Data and tasks

### A.1 Tables and cleaning

All data comes from the Congress.gov API, with bill records taken from the bulk BILLSTATUS files on GovInfo. Parsed tables for Congresses 108-118:

| Table | Rows |
|---|---|
| bill | 154K |
| bill_subject | 1.49M |
| action | 852K |
| cosponsorship | 1.92M |
| committee_referral | 260K |
| committee | 251 |
| legislator | 1,369 |
| membership | 6,079 |
| congress | 11 |

Rows before and after the project's filters (notebook 02, section A):

| Congress | All bills | Law-capable bills (kept) | All cosponsorships | Active, on law-capable bills (kept) |
|---|---|---|---|---|
| 108 | 10,667 | 8,621 | 145,882 | 119,960 |
| 109 | 13,068 | 10,697 | 158,130 | 121,862 |
| 110 | 14,038 | 11,224 | 197,725 | 144,862 |
| 111 | 13,675 | 10,770 | 179,971 | 125,469 |
| 112 | 12,299 | 10,612 | 132,763 | 111,724 |
| 113 | 10,637 | 9,083 | 141,960 | 121,193 |
| 114 | 12,063 | 10,223 | 157,076 | 129,885 |
| 115 | 13,556 | 11,414 | 169,038 | 139,131 |
| 116 | 16,601 | 14,340 | 218,094 | 181,572 |
| 117 | 17,828 | 15,242 | 214,609 | 175,965 |
| 118 | 19,315 | 16,565 | 206,520 | 168,971 |
| Total | 153,747 | 128,791 | 1,921,768 | 1,540,594 |

Cleaning steps:

- **Time range.** Congresses 108-118 (2003-2024). Congress 119 is in session and never loaded as labels. Congress 108 is used only as history.
- **Law-capable bills.** Only HR, S, HJRES and SJRES (128,791 bills) are prediction targets. Simple and concurrent resolutions appear only as history bills.
- **Parsing.** 173,437 XML files converted to Parquet tables partitioned by Congress.
- **Withdrawn cosponsorships.** 1,771 withdrawn cosponsorships removed. Only active signatures count.
- **Point-in-time facts.** Party, caucus, chamber, majority status and office are taken as of the Congress (and, for eligibility, as of the cutoff month), never from current records. Independents are assigned a caucus from their cosponsorships in earlier Congresses only.
- **Censoring.** Bills whose label window runs past the end of their Congress are dropped from that task (A.2).
- **Leaky fields.** For target bills we never read legislative subjects, CRS summaries, later text versions, related bills, latest action, final counts (cosponsors, committees, actions, subjects) or the policy area. An allowlist check rejects any feature whose name matches these patterns. History bills from earlier Congresses are finished, so their outcomes and final counts are legal inputs.

### A.2 Labels, candidate pools and censoring

**Bill advancement (node classification).** A law-capable bill is positive if its first action that satisfies all of the following is dated 0 to 180 days after introduction (inclusive):

- Action type is `Committee` or `Calendars`.
- The action text contains the word "Reported" (regular expression `\bReported\b`).
- The action text does not contain "Ordered to be".

Censoring: a bill is dropped if its introduction date plus 180 days falls after the end of its Congress. This removes 14% of law-capable bills overall, 66.9% of the last 20% of introductions (month 17 onward) and 80.8% of that last 20% in Congresses 116-118.

**Cosponsor prediction (temporal link prediction).** Prediction time is day 0 (introduction). For each bill, a candidate legislator is positive if they cosponsor (active signature) with a lag of 1 to 30 days after introduction. Day-0 cosponsors (original cosponsors) are inputs, never targets. A bill is censored if introduction plus 30 days falls after the end of its Congress (1.8% of bills). A bill is an evaluation bill only if it has at least one positive.

**Candidate pool.** For each bill, every legislator who is:

- In the bill's chamber (voting members and delegates).
- In office at the cutoff, using a point-in-time roster built per month (members in office on day 15 of each month).
- Not the sponsor.
- Not a day-0 cosponsor.

Pool sizes are 434-437 House members and delegates and 96-97 senators per Congress. Every model ranks the full pool, never a sample. Ties are broken by a fixed random draw.

**Fold protocol.** Fold *c*: train on Congresses 109 to *c*-2, choose settings and the stopping epoch on *c*-1, refit on 109 to *c*-1 for that number of epochs, score *c* once. The main fold is 117 (train 109-115, validate 116, refit 109-116, test 117). The second validation Congress is 115 (train 109-114). Congress 118 is the locked test (train 109-116, validate 117, refit 109-117, test 118) and was scored once with every choice frozen. Heuristics count history from 108 onward.

### A.3 Task sizes

Per Congress (notebook 03, section 1). Cosponsor pairs are the positive (bill, legislator) pairs of the evaluation bills.

| Congress | Law-capable bills | Advancement bills (uncensored) | Advancement rate | Cosponsor evaluation bills | Positive cosponsor pairs |
|---|---|---|---|---|---|
| 109 | 10,697 | 9,494 | 0.0552 | 3,124 | 24,663 |
| 110 | 11,224 | 9,784 | 0.0778 | 3,906 | 30,855 |
| 111 | 10,770 | 9,382 | 0.0473 | 3,637 | 25,753 |
| 112 | 10,612 | 9,592 | 0.0432 | 3,230 | 22,857 |
| 113 | 9,083 | 7,727 | 0.0578 | 3,459 | 26,606 |
| 114 | 10,223 | 8,948 | 0.0730 | 3,812 | 25,487 |
| 115 | 11,414 | 9,679 | 0.0867 | 4,072 | 25,199 |
| 116 | 14,340 | 11,866 | 0.0414 | 5,391 | 36,888 |
| 117 | 15,242 | 12,953 | 0.0281 | 5,101 | 30,129 |
| 118 | 16,565 | 13,844 | 0.044 | 5,138 | n/a |

Evaluation and training sizes:

| Split | Advancement bills (positives) | Cosponsor bills |
|---|---|---|
| Training, fold 117 (109-115) | 64,606 | 25,240 |
| Validation 116 | 11,866 (491) | 5,391 |
| Test 117 | 12,953 (364) | 5,101 |
| Training, fold 118 (109-116) | 76,472 | 30,631 |
| Validation 117 (fold 118) | 12,953 (364) | 5,101 |
| Locked test 118 | 13,844 (611) | 5,138 |

With 364 advancing bills in Congress 117, the maximum Recall@20 is 0.055 and the maximum Recall@100 is 0.275. Random AP equals the base rate: 0.028 (117) and 0.044 (118).

### A.4 Leak-free construction and checks

**Graph per target Congress.** For each target Congress *k*, one PyG `HeteroData` graph with four node types (`leg`, `hbill`, `comm`, `tbill`) and 11 relations. Counts are for target Congress 117 (history window 114-116):

| Relation | Direction | Edges (117) |
|---|---|---|
| leg sponsors hbill | history | 42,220 |
| leg cosp_orig hbill | history | 228,331 |
| leg cosp_later hbill | history | 315,629 |
| hbill referred comm | history | 52,596 |
| hbill rev_sponsors leg | reverse | 42,220 |
| hbill rev_cosp_orig leg | reverse | 228,331 |
| hbill rev_cosp_later leg | reverse | 315,629 |
| comm rev_referred hbill | reverse | 52,596 |
| leg sponsors_t tbill | target, incoming only | 15,231 |
| leg cosp_t tbill | target, incoming only | 81,018 |
| comm referred_t tbill | target, incoming only | 19,175 |

Nodes for 117: 1,452 legislators, 42,220 history bills, 41 committees and 15,242 target bills.

- **Incoming-only target edges.** No relation starts at a `tbill`. A target bill receives its sponsor, its cosponsors dated on or before its cutoff and its full-committee referrals dated on or before its cutoff. Target bills cannot see each other or any later event. Labels are never edges.
- **History window.** History bills are all bills (8 types) of the window W_k = max(108, k-3) to k-1, so three Congresses for k of 111 or later, two for 110 and one for 109. History edges run in both directions.
- **Current-Congress signal.** Earlier events of the same Congress enter only as pair features computed exactly up to each bill's cutoff day (B.2).
- **Delete-the-future test.** An automated truncation test deletes every event dated after the cutoff and confirms that no model input changes. A deliberately leaky feature is caught by the same test. Every trained model also passes a perturbation test: moving all post-cutoff events far into the future leaves its scores bit-identical.
- **Other automated checks (notebook 03, section 2).** Graph-structure asserts on every graph, eligibility of the candidate pool, the feature-name allowlist, history depth, point-in-time caucus and censoring of the empirical-Bayes rates. If any check fails, the notebook raises an error.
- **Kumo Relational, six leak checks.** On the six Kumo tables, each must report 0 rows, and all do: actions after introduction, actions mentioning "reported", cosponsorships after introduction, withdrawn cosponsorships, committee referrals after introduction, leaky bill columns (status, Congress number, absolute dates).
- **Kumo Engine synthetic leak check.** Synthetic users each get three events before their anchor time, and positives also get two events after it (12 hours and 1 day later). Nothing else separates the classes. A model that reads past the anchor would score close to 1. Kumo Engine scored test AUROC 0.54 (0.543), so it does not read past the anchor.

## B. Features

All numeric features are standardized with statistics fitted on the training Congresses only. Counts enter as log1p. Rates use empirical-Bayes shrinkage with prior strength m = 20. Windowed quantities over W_k use weights 0.5^(k-1-k') normalized to sum 1 (half-life 1 Congress).

### B.1 Node features

**Legislator (21), as of Congress k.** No ID vector. The input encoder appends an 8-dimension state embedding.

| Group | Features | Count |
|---|---|---|
| Party | one-hot D, R, other | 3 |
| Caucus | one-hot D, R, other (point in time) | 3 |
| Chamber | one-hot House, Senate, none | 3 |
| History depth | one-hot 1, 2, 3 Congresses | 3 |
| Status | delegate, in office, in the majority, new member, tenure over W_k | 5 |
| Activity rates over W_k | log sponsored per Congress, log cosponsored per Congress, cross-caucus cosponsorship share (shrunk to 0.5), sponsor report rate (shrunk to the chamber rate) | 4 |

**History bill (82), every bill of W_k.** All values are final before Congress k starts.

| Group | Features | Count |
|---|---|---|
| Bill type | one-hot over 8 types (hr, s, hjres, sjres, hres, sres, hconres, sconres) | 8 |
| Chamber | is Senate | 1 |
| Congress lag | one-hot 1, 2, 3 | 3 |
| Sponsor | sponsor in the majority | 1 |
| Support | log1p final cosponsors, cross-caucus share of cosponsors | 2 |
| Outcome | advanced (0 if censored), censored flag, not law-capable flag | 3 |
| Title | 64-dimension title embedding (B.3) | 64 |

**Target bill (88), law-capable bills of Congress k.** Every value is known at the bill's cutoff (introduction plus t0, t0 = 0).

| Group | Features | Count |
|---|---|---|
| Bill type | one-hot hr, s, hjres, sjres | 4 |
| Bill | is Senate, by request, day of the Congress (divided by 730), second session | 4 |
| History depth | one-hot 1, 2, 3 | 3 |
| Sponsor | in the majority, tenure over W_k, report rate, log sponsored per Congress, new member | 5 |
| Day-0 cosponsors | log1p count, any, cross-caucus share, majority share | 4 |
| Referrals at cutoff | log1p number of committees, any, max and mean committee report rate | 4 |
| Title | 64-dimension title embedding (B.3) | 64 |

**Committee (4), full committees plus one "unknown" row.** Is Senate, unknown flag, log1p referrals per Congress over W_k, report rate over W_k (uncensored law-capable bills, shrunk to the chamber rate). The input encoder appends a 16-dimension committee embedding.

### B.2 Pair features

The cosponsor head reads 22 features per (bill, candidate) pair, all computed from events dated on or before the bill's cutoff. The 15 history features read W_k only, with the window weights above.

| Name | Definition |
|---|---|
| sh_w | candidate's cosponsorships of the sponsor's bills (sponsor history) |
| recip_w | sponsor's cosponsorships of the candidate's bills (reciprocity) |
| pop_w | candidate's total cosponsorships (popularity) |
| rw1_w, rw2_w | 1-hop and 2-hop random-walk proximity from the sponsor to the candidate |
| cosup_sum, cosup_max | co-support between the candidate and the bill's day-0 cosponsors (log1p of the sum, and the max) |
| same_caucus, same_state, same_both | candidate shares the sponsor's caucus, state, or both |
| cand_majority, cand_new, cand_delegate | candidate is in the majority, new, a delegate |
| hist_depth_2, hist_depth_3 | history window has 2 or 3 Congresses |

The 7 current-Congress features read Congress k events up to the cutoff day (the random-walk and co-support ones use events before the cutoff month):

| Name | Definition |
|---|---|
| sh_st | candidate's cosponsorships of the sponsor's bills so far this Congress |
| pop_st | candidate's cosponsorships so far this Congress |
| recip_st | sponsor's cosponsorships of the candidate's bills so far this Congress |
| act30_st | candidate's cosponsorships in the last 30 days |
| rw1_st, rw2_st | 1-hop and 2-hop random-walk proximity this Congress |
| cosup_st | co-support with the day-0 cosponsors this Congress |

Heuristics and models marked "earlier Congresses only" use the 15 history features or their counts. "+ current Congress" adds the 7 current-Congress features (all learned models use all 22).

### B.3 Title embedding

The official title as introduced (titles can change later) goes through TF-IDF over word unigrams and bigrams (min_df 5, sublinear tf, at most 50,000 features), then a 64-dimension truncated SVD (random_state 0). Both are fitted on the bills of Congresses 108 up to the last training Congress of the run (115 for validation fits, 116 for the fold-117 refit, 117 for the fold-118 refit). The same fitted TF-IDF supplies the title cosine for the lineage edges (E.1). Kumo Engine uses this embedding fitted on Congresses 108-115.

## C. Models and training

### C.1 Shared training recipe

All four trained models (HeteroSAGE, R-GCN, LightGCN-feat, PairMLP) share the encoders, heads, losses and loop below. Kumo is not covered here (F).

| Setting | Value |
|---|---|
| Input encoder | One Linear layer per node type, then LayerNorm and ReLU, to d = 128. Legislators append an 8-dim state embedding, committees a 16-dim committee embedding. No per-node ID vectors |
| Cosponsor head | score = dot(q_b, k_l) / 8 + g(pair features). q_b = MLP([bill, sponsor], 256 to 128 to 64), k_l = Linear(128 to 64), g = MLP(22 to 32 to 1) |
| Advancement head | MLP([bill, sponsor, bill features], 344 to 128 to 1) |
| Cosponsor loss | Multi-positive listwise softmax over each bill's full eligible pool (about 100 senators or about 440 House members and delegates), other positives left out of each denominator, averaged per bill. No negative sampling |
| Advancement loss | Binary cross-entropy, no class weights |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 1e-4 (none on biases, LayerNorm or embeddings), gradient clipping at norm 1.0 |
| Schedule | 5% linear warmup, then cosine decay to 0.1 x lr |
| Epochs and early stopping | Cosponsor: up to 20 epochs, patience 4. Advancement: up to 30 epochs, patience 6. Both stop on a 3-epoch moving average of validation Recall@20 or AUROC |
| Refit | Retrain from scratch on 109 to *c*-1 for the best validation epoch E*, score the test Congress once |
| Seeds | Baselines, lineage, prefix training, final model and the locked test: 10 seeds (0-9), mean and sd. Exploratory runs: 3 seeds (0, 1, 2), see C.4 |
| Confidence intervals | 95% bootstrap clustered by sponsor (sponsors resampled, not bills), averaged over seeds |
| Batching | One Congress graph plus 1,024 (cosponsor) or 2,048 (advancement) of its bills per step. LightGCN-feat: 256 or 1,024 bills mixed across Congresses |
| Message passing | Full batch, one graph per Congress, no neighbor sampling |

### C.2 Model configurations

| Setting | HeteroSAGE | R-GCN | LightGCN-feat | PairMLP |
|---|---|---|---|---|
| Message passing | 2 x HeteroConv, one SAGEConv per relation (11), summed per node type | 2 R-GCN layers, 11 relations, 4 shared bases | No learned weights: P_j = Â^j X, Â = D^-1/2 A D^-1/2 on the history graph, K = 2 hops | None |
| Aggregation | Mean plus root weight | Mean per relation plus self-connection | Fixed symmetric normalization, hop blocks concatenated, each with its own LayerNorm | n/a |
| After aggregation | h = LayerNorm(h + Dropout(ReLU(conv(h)))) | Same as HeteroSAGE | z = LayerNorm(h0 + MLP([h0, P_1, P_2])), MLP 256 to 128 | Encoder into heads |
| Dropout | 0.2 | 0.2 | 0.2 cosponsor, 0.5 advancement | 0.2 |
| DropEdge (history, training) | 0.1 | 0.2 | None | None |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 3e-3 |

| Model | Recency weighting | Parameters, cosponsor | Parameters, advancement |
|---|---|---|---|
| HeteroSAGE | None | 685,914 | 685,690 |
| R-GCN | None | 290,866 | 290,642 |
| LightGCN-feat | Half-life 3 Congresses | 462,692 | 462,468 |
| PairMLP | None | 125,146 | 124,922 |

All models use hidden size 128.

- **HeteroSAGE.** GraphSAGE with one convolution per relation, full-batch passes with a residual and LayerNorm instead of neighbor sampling and L2 normalization, and DropEdge on history edges. Inductive: legislators are built from features and neighbors.
- **R-GCN.** Schlichtkrull et al. as published: per-relation mean, self-connection, basis decomposition (4 bases shared by 11 relations), two layers, DropEdge 0.2. Adds HeteroSAGE's residual and LayerNorm and the shared heads.
- **LightGCN-feat.** LightGCN's weight-free propagation applied to node features instead of ID embeddings (as in SGC), with hops concatenated (as in SIGN) because on a bipartite graph each hop lands on a different node type. Target bills average the diffused blocks of their sponsor, day-0 cosponsors and committees. Propagation runs once before training, so batches mix Congresses and recency weighting (0.5^((k_last - k)/3), rescaled to mean 1) applies.
- **PairMLP.** HeteroSAGE with zero message-passing layers and no DropEdge. Not tuned separately.
- **Tabular references (advancement).** Gradient-boosted trees: scikit-learn HistGradientBoosting, 300 iterations, learning rate 0.05, 31 leaves, early stopping. Logistic regression: standardized inputs, C = 1, 2,000 iterations. Both read the 88 target-bill features.

### C.3 Hyperparameter search

**A-priori defaults**, set before any score was seen:

- Two layers, because the cosponsor signal runs legislator to bill to legislator, and both Russo et al. and Schlichtkrull et al. use two.
- Mean aggregation, so a prolific cosponsor with 1,000 history edges stays on the same scale as a freshman with 10.
- LayerNorm, because degree statistics differ between Congress graphs.
- Learning rate 3e-3, between the 1e-4 of Russo et al. and the 1e-2 of Schlichtkrull et al. LightGCN-feat uses 1e-3 because of its wider MLP inputs.

**One-factor-at-a-time search** around the defaults, validation only, about 85 runs. Cosponsor prediction is judged on validation 116. Advancement is judged on the mean AUROC over validation Congresses 114, 115 and 116, each fit on the Congresses before it.

| Setting | Values tried | Outcome |
|---|---|---|
| Learning rate | 1e-3, 3e-3, 6e-3 (HeteroSAGE), 1e-2 (R-GCN), 3e-4 to 3e-3 (LightGCN-feat) | Defaults best, 1e-3 worse for HeteroSAGE and R-GCN |
| Width | 64, 128, 256 | Equal within noise |
| Depth | 1, 2, 3 layers | No gain over 2 |
| Dropout | 0.1, 0.2, 0.3, 0.4, 0.5 | 0.5 adopted for LightGCN-feat on advancement only |
| DropEdge | 0, 0.1, 0.2, 0.4 | Equal within noise |
| History window | 2, 3, 4 Congresses | 2 worse |
| Cosponsor loss | Listwise softmax, BPR | BPR 0.003 to 0.005 worse |
| Weight decay (AdamW) | 1e-4, 1e-3, 1e-2 | Larger equal or worse |
| R-GCN bases | 2, 4, 8, block decomposition | 8 gave +0.005 AUROC, below the bar |
| LightGCN-feat propagation | K = 1, 2, 3, concatenate or mean | Defaults kept |
| Other | batch size, recency weighting, pair-MLP width, patience, title on or off (advancement) | No gain above the tolerance |

**Flat surface.** The seeds of the defaults already differed by 0.001 to 0.006, and no single setting gained more than that. Only dropout 0.5 for LightGCN-feat on advancement was adopted. Its gain (+0.004 AUROC) was below the 0.01 tolerance, but it was better in all 6 seed-by-Congress checks. Every other setting in C.2 is the a-priori default.

### C.4 Adoption rule and seeds

**Adoption rule.** A change is adopted only if it beats the reference by at least 0.005 Recall@20 (cosponsor) or 0.01 AUROC (advancement) on validation 116 and on validation 115. The test Congress is only reported. The minimum detectable effect of a single comparison is 0.01 for both tasks.

**10 seeds (0-9):**

- Every learned baseline on fold 117 (D.1, D.2) and on Congress 118 (D.3).
- LightGCN-feat + lineage and PairMLP + lineage counts on cosponsor prediction (validation 116, test 117).
- The final model (lineage + prefix training) on validation 116 and test 117.
- The final model and lineage alone on Congress 118.

**3 seeds (0, 1, 2):**

- Every run on validation 115.
- Recall@10 and NDCG@20 of the lineage and final models on test 117.
- Lineage on advancement.
- The prefix-training ablations.
- GraphGym (screening used seed 100) and rank-transformed features.
- Coalition cascade, same-Congress snapshots, survival loss and boosted-tree residual.

Heuristics are deterministic. Kumo Relational uses 3 seeded context samples on validation and 5 on each test Congress. Kumo Engine is one unseeded training run per task and fold.

## D. Complete results

### D.1 Bill advancement, fold 117

Validation 116 (11,866 bills, 491 advancing) and test 117 (12,953 bills, 364 advancing). Heuristics have no seeds.

| Model | Seeds | Val AUROC (116) | Test AUROC (117) [95% CI] | Test AP | Test Recall@20 / @100 / @500 |
|---|---|---|---|---|---|
| Prior (random) | - | 0.500 | 0.500 [0.500, 0.500] | 0.028 | 0.002 / 0.008 / 0.039 |
| Chamber x sponsor-majority rate | - | 0.535 | 0.545 [0.511, 0.586] | 0.031 | 0.002 / 0.008 / 0.042 |
| Policy-area rate, day-0 safe | - | 0.569 | 0.560 [0.526, 0.598] | 0.036 | 0.008 / 0.025 / 0.070 |
| Policy-area rate (leaky reference) | - | 0.688 | 0.692 [0.653, 0.726] | 0.062 | 0.002 / 0.036 / 0.133 |
| Committee report rate | - | 0.771 | 0.726 [0.688, 0.761] | 0.079 | 0.006 / 0.045 / 0.194 |
| Logistic regression (bill features) | 10 | 0.768 | 0.794 [0.761, 0.823] | 0.130 | 0.017 / 0.082 / 0.247 |
| Gradient-boosted trees (bill features) | 10 | 0.793 | 0.820 [0.791, 0.846] | 0.153 | 0.015 / 0.085 / 0.281 |
| PairMLP (no message passing) | 10 | 0.790 | 0.799 [0.766, 0.829] | 0.135 | 0.017 / 0.078 / 0.251 |
| HeteroSAGE | 10 | 0.800 | 0.805 [0.770, 0.833] | 0.149 | 0.020 / 0.082 / 0.273 |
| R-GCN | 10 | 0.799 | 0.806 [0.772, 0.835] | 0.150 | 0.019 / 0.085 / 0.278 |
| LightGCN-feat (final model) | 10 | 0.804 | 0.825 [0.796, 0.851] | 0.165 | 0.019 / 0.095 / 0.300 |
| Kumo Relational (frozen, ICL) | 5 ctx | 0.528 | 0.578 [0.541, 0.610] | 0.037 | 0.005 / 0.017 / 0.060 |
| Kumo Engine (trained) | 1 | 0.687 | 0.656 [0.624, 0.686] | 0.060 | 0.011 / 0.055 / 0.132 |

Heuristic definitions. Committee report rate: empirical-Bayes report rate by (first full-committee referral dated on or before the cutoff, chamber, sponsor in the majority), shrunk with m = 20 to the chamber x sponsor-majority rate. Policy-area rate, day-0 safe: report rate by policy area, with the policy area hidden at random for the share of bills that have none at introduction. Policy-area rate (leaky reference): the same with the policy area always visible. It reads a field assigned after introduction, so it is a reference, not a baseline.

Seed sd of test AUROC: logistic regression 0.000, gradient-boosted trees 0.004, HeteroSAGE 0.006, R-GCN 0.006, LightGCN-feat 0.007, PairMLP 0.009. Validation AP: committee 0.124, gradient-boosted trees 0.177, PairMLP 0.169, HeteroSAGE 0.183, R-GCN 0.186, LightGCN-feat 0.181. Kumo Engine's validation AUROC is Kumo's own metric on the trial chosen on validation 116.

Paired test differences (10 seeds): LightGCN-feat minus gradient-boosted trees +0.0046, HeteroSAGE minus gradient-boosted trees -0.0152, every GNN minus the committee report rate +0.079 to +0.099.

### D.2 Cosponsor prediction, fold 117

Validation 116 (5,391 bills) and test 117 (5,101 bills), Recall@10, Recall@20 and NDCG@20 per bill, averaged over bills.

| Model | Seeds | Val Recall@20 (116) | Test Recall@20 (117) [95% CI] | Test Recall@10 | Test NDCG@20 |
|---|---|---|---|---|---|
| Popularity (earlier Congresses only) | - | 0.162 | 0.138 [0.124, 0.152] | 0.086 | 0.085 |
| Popularity (+ current Congress) | - | 0.167 | 0.140 [0.127, 0.155] | 0.088 | 0.091 |
| Party + popularity (earlier Congresses only) | - | 0.204 | 0.191 [0.174, 0.208] | 0.113 | 0.115 |
| Party + popularity (+ current Congress) | - | 0.211 | 0.195 [0.179, 0.212] | 0.117 | 0.122 |
| Co-support with day-0 cosponsors (earlier only) | - | 0.245 | 0.261 [0.245, 0.278] | 0.170 | 0.166 |
| Co-support with day-0 cosponsors (+ current) | - | 0.269 | 0.281 [0.264, 0.297] | 0.186 | 0.179 |
| Sponsor history (earlier Congresses only) | - | 0.254 | 0.262 [0.245, 0.279] | 0.173 | 0.166 |
| Sponsor history, half-life 1 Congress (earlier only) | - | 0.278 | 0.285 [0.267, 0.304] | 0.192 | 0.184 |
| Sponsor history (+ current Congress) | - | 0.288 | 0.307 [0.291, 0.325] | 0.204 | 0.193 |
| 2-hop random walk (earlier Congresses only) | - | 0.253 | 0.263 [0.247, 0.281] | 0.170 | 0.165 |
| 2-hop random walk (+ current Congress) | - | 0.286 | 0.308 [0.291, 0.325] | 0.199 | 0.192 |
| Learned embeddings (SVD, rank 512) | - | 0.276 | 0.283 [0.265, 0.303] | 0.191 | 0.182 |
| PairMLP (no message passing) | 10 | 0.366 | 0.386 [0.368, 0.406] | 0.249 | 0.241 |
| HeteroSAGE | 10 | 0.374 | 0.393 [0.375, 0.414] | 0.255 | 0.244 |
| R-GCN | 10 | 0.370 | 0.392 [0.374, 0.412] | 0.255 | 0.244 |
| LightGCN-feat | 10 | 0.372 | 0.397 [0.379, 0.418] | 0.262 | 0.249 |
| LightGCN-feat + lineage (E.1) | 10 | 0.412 | 0.454 | 0.324 (3 seeds) | 0.303 (3 seeds) |
| Final model: + lineage + prefix training (E.2) | 10 | 0.417 | 0.455 | 0.326 (3 seeds) | 0.306 (3 seeds) |
| Kumo Engine (trained) | 1 | n/a | 0.226 [0.211, 0.240] | 0.144 | 0.144 |

Heuristic definitions. Popularity ranks candidates by their cosponsorship count. Party + popularity ranks same-party candidates first, then by popularity. Sponsor history ranks by how many of the sponsor's earlier bills the candidate cosponsored. The 2-hop random walk scores 1-hop plus 0.3 x 2-hop proximity from the sponsor. Co-support counts the candidate's past joint cosponsorships with the day-0 cosponsors. SVD factorizes log1p legislator-by-sponsor counts at rank 512 and cannot score legislators it never saw. Kumo Relational is scored on a 200-bill sample and appears in F.1 only.

Seed sd of test Recall@20: PairMLP 0.004, HeteroSAGE 0.005, R-GCN 0.005, LightGCN-feat 0.003, lineage 0.0042, final model 0.0040.

**New legislators.** Hit@20 on test positives from legislators with no earlier cosponsorship in our data (12.7% of the 30-day test positives) and from returning legislators. Learned models are the mean of the 10 per-seed values in the notebook output.

| Model | New-legislator Hit@20 | Returning-legislator Hit@20 |
|---|---|---|
| Popularity (+ current Congress) | 0.000 | 0.136 |
| Co-support (+ current Congress) | 0.002 | 0.248 |
| Party + popularity (+ current Congress) | 0.004 | 0.182 |
| Sponsor history (+ current Congress) | 0.049 | 0.250 |
| 2-hop random walk (+ current Congress) | 0.052 | 0.249 |
| PairMLP | 0.236 | 0.283 |
| HeteroSAGE | 0.251 | 0.284 |
| R-GCN | 0.220 | 0.288 |
| LightGCN-feat | 0.219 | 0.291 |

Paired test differences (10 seeds): GNNs minus PairMLP +0.0060 to +0.0116, GNNs minus the 2-hop random walk +0.0843 to +0.0899.

### D.3 Locked test, Congress 118

Fit 109-116, validate 117, refit 109-117, test 118, 10 seeds. Test sizes: 5,138 cosponsor bills, 13,844 advancement bills (611 advancing, base rate 0.044).

**Cosponsor prediction, Congress 118:**

| Model | Seeds | Val Recall@20 (117) | Test Recall@20 (118) [95% CI] | Test Recall@10 | Test NDCG@20 |
|---|---|---|---|---|---|
| Final model: LightGCN-feat + lineage + prefix training | 10 | 0.457 | 0.448 [0.429, 0.467] | 0.319 | 0.280 |
| LightGCN-feat + lineage (no prefix training) | 10 | 0.454 | 0.448 [0.429, 0.467] | 0.320 | 0.281 |
| HeteroSAGE | 10 | 0.394 | 0.387 [0.369, 0.405] | 0.256 | 0.230 |
| R-GCN | 10 | 0.396 | 0.387 [0.370, 0.406] | 0.256 | 0.229 |
| LightGCN-feat | 10 | 0.398 | 0.386 [0.369, 0.406] | 0.255 | 0.229 |
| PairMLP (no message passing) | 10 | 0.388 | 0.384 [0.367, 0.403] | 0.253 | 0.228 |
| Sponsor history (+ current Congress) | - | 0.307 | 0.297 [0.281, 0.315] | 0.194 | 0.178 |
| 2-hop random walk (+ current Congress) | - | 0.308 | 0.296 [0.280, 0.313] | 0.192 | 0.178 |
| Co-support (+ current Congress) | - | 0.281 | 0.251 [0.234, 0.270] | 0.167 | 0.155 |
| Sponsor history, half-life 1 Congress (earlier only) | - | 0.285 | 0.271 [0.253, 0.292] | 0.177 | 0.164 |
| Learned embeddings (SVD, rank 512) | - | 0.283 | 0.268 [0.249, 0.287] | 0.176 | 0.162 |
| 2-hop random walk (earlier Congresses only) | - | 0.263 | 0.245 [0.229, 0.264] | 0.157 | 0.148 |
| Sponsor history (earlier Congresses only) | - | 0.262 | 0.244 [0.227, 0.263] | 0.159 | 0.148 |
| Co-support (earlier Congresses only) | - | 0.261 | 0.226 [0.209, 0.245] | 0.153 | 0.140 |
| Party + popularity (+ current Congress) | - | 0.195 | 0.182 [0.165, 0.201] | 0.106 | 0.104 |
| Party + popularity (earlier Congresses only) | - | 0.191 | 0.177 [0.160, 0.196] | 0.105 | 0.102 |
| Popularity (+ current Congress) | - | 0.140 | 0.114 [0.099, 0.132] | 0.070 | 0.070 |
| Popularity (earlier Congresses only) | - | 0.138 | 0.113 [0.099, 0.130] | 0.069 | 0.070 |
| Kumo Engine (trained) | 1 | n/a | 0.178 [0.163, 0.194] | 0.105 | 0.103 |

Seed sd of test Recall@20: final model 0.0050, lineage 0.0066, HeteroSAGE 0.003, R-GCN 0.003, LightGCN-feat 0.006, PairMLP 0.004. Final model minus HeteroSAGE: +0.062. Final model minus sponsor history: +0.151. Prefix training over lineage alone: +0.0005.

**Bill advancement, Congress 118:**

| Model | Seeds | Val AUROC (117) | Test AUROC (118) [95% CI] | Test AP | Test Recall@20 / @100 / @500 |
|---|---|---|---|---|---|
| Prior (random) | - | 0.500 | 0.500 [0.500, 0.500] | 0.044 | 0.001 / 0.007 / 0.036 |
| Chamber x sponsor-majority rate | - | 0.545 | 0.615 [0.575, 0.649] | 0.058 | 0.002 / 0.010 / 0.050 |
| Policy-area rate, day-0 safe | - | 0.560 | 0.619 [0.584, 0.650] | 0.060 | 0.003 / 0.015 / 0.046 |
| Policy-area rate (leaky reference) | - | 0.692 | 0.697 [0.665, 0.730] | 0.093 | 0.007 / 0.024 / 0.131 |
| Committee report rate | - | 0.726 | 0.721 [0.686, 0.753] | 0.113 | 0.008 / 0.035 / 0.162 |
| Logistic regression (bill features) | 10 | 0.794 | 0.766 [0.736, 0.795] | 0.176 | 0.018 / 0.062 / 0.219 |
| Gradient-boosted trees (bill features) | 10 | 0.820 | 0.811 [0.788, 0.836] | 0.230 | 0.022 / 0.076 / 0.256 |
| PairMLP (no message passing) | 10 | 0.807 | 0.803 [0.779, 0.828] | 0.218 | 0.024 / 0.080 / 0.229 |
| HeteroSAGE | 10 | 0.810 | 0.803 [0.779, 0.828] | 0.207 | 0.021 / 0.073 / 0.222 |
| R-GCN | 10 | 0.809 | 0.806 [0.782, 0.831] | 0.211 | 0.021 / 0.074 / 0.230 |
| LightGCN-feat (final model) | 10 | 0.829 | 0.815 [0.792, 0.840] | 0.233 | 0.021 / 0.086 / 0.250 |
| Kumo Relational (frozen, ICL) | 5 ctx | n/a | 0.582 [0.549, 0.621] | 0.060 | 0.002 / 0.015 / 0.061 |
| Kumo Engine (trained) | 1 | 0.686 | 0.682 [0.650, 0.719] | 0.090 | 0.008 / 0.028 / 0.113 |

Seed sd of test AUROC: gradient-boosted trees 0.002, LightGCN-feat 0.004, HeteroSAGE 0.007, PairMLP 0.008, R-GCN 0.008. No advancement improvement was adopted, so the final advancement model is LightGCN-feat.

## E. Improvements

All improvements are judged against the best baseline on validation 116: HeteroSAGE (0.374 Recall@20) for cosponsor prediction and LightGCN-feat (0.804 AUROC) for advancement.

### E.1 Lineage edges

**Edge rule.** A new relation `precedes` from history bills to target bills (`hbill` to `tbill`). For each target bill:

- Candidates: same-chamber bills of the history window W_k only.
- Top 3 candidates by TF-IDF title cosine, kept if cosine is at least 0.5.
- Plus up to 5 history bills with exactly the same normalized title, most recent first.

Matching reads only the titles as introduced, with the TF-IDF fitted on training Congresses (B.3). The relation only points into target bills and is kept out of the 11 propagation relations. Related-bill tables and same-Congress companion bills are never read. Leak-freeness is asserted in code and the perturbation test passes.

**Edge features (8):** title cosine, exact title match, same sponsor, same sponsor caucus, lag 1, lag 2 and lag 3 Congresses (one-hot), same bill type.

**Module (on LightGCN-feat).** Untuned. Everything not listed is LightGCN-feat's configuration (C.2).

| Setting | Value |
|---|---|
| Predecessor message | History-bill features (including advanced, censored and final cosponsors) plus the 8 edge features, through Linear(90 to 64), LayerNorm and a 2-layer MLP of width 64 |
| Attention | Single head, width 64. alpha = softmax(dot(W_q h_b, W_k m_j) / sqrt(64) + w . e_j) over the predecessors plus a learned "no predecessor" slot. r_b = sum_j alpha_j m_j, h_b' = h_b + Linear(64 to 128)(r_b). The advancement head reads h_b' |
| Count channel (cosponsor) | For each candidate, attention-weighted counts of having sponsored, originally cosponsored or later cosponsored a predecessor. log1p, MLP 3 to 8 to 1, added to the cosponsor score. Last layer initialized at zero |
| Training | LightGCN-feat's dropout, lr 1e-3, batches, half-life, epochs and patience |
| Parameters | 498,261 (cosponsor), about 35,600 more than LightGCN-feat |

The ablation model PairMLP + lineage counts adds only the three counts with uniform weights (cosponsor) and the predecessors' mean advancement label (advancement) to PairMLP, with no message passing and no attention.

**Lineage statistics per target Congress** (refit graphs of fold 117):

| Congress | Target bills | With a predecessor | With an exact title match | Edges per bill with a predecessor | Edges with the same sponsor |
|---|---|---|---|---|---|
| 109 | 10,697 | 0.466 | 0.241 | 1.72 | 0.416 |
| 110 | 11,224 | 0.532 | 0.264 | 2.05 | 0.373 |
| 111 | 10,770 | 0.558 | 0.278 | 2.20 | 0.411 |
| 112 | 10,612 | 0.621 | 0.278 | 2.33 | 0.339 |
| 113 | 9,083 | 0.550 | 0.323 | 2.09 | 0.469 |
| 114 | 10,223 | 0.574 | 0.352 | 2.08 | 0.475 |
| 115 | 11,414 | 0.564 | 0.338 | 2.09 | 0.495 |
| 116 | 14,340 | 0.507 | 0.300 | 2.08 | 0.469 |
| 117 | 15,242 | 0.592 | 0.368 | 2.07 | 0.504 |

Mean edge cosine is 0.801 to 0.844, and the share of edges from Congress k-1 is 0.373 to 0.629 for 110-117 (1.000 for 109). In Congress 117 the relation adds 18,661 edges and 9,017 of the 15,242 target bills get at least one predecessor.

Supporting statistics (training Congresses 109-115): among bills with a predecessor, 0.436 to 0.520 of the new bill's cosponsors had sponsored or cosponsored a predecessor, against 0.067 to 0.086 for a degree-preserving shuffle to random same-chamber history bills. New bills whose predecessor was reported advance at 0.2872 (3,353 bills), against 0.0392 when no predecessor was reported (34,628 bills) and 0.0662 with no predecessor (26,625 bills).

**Results, cosponsor prediction (10 seeds):**

| Model | Val Recall@20 (116) | Test Recall@20 (117) |
|---|---|---|
| HeteroSAGE (best baseline) | 0.374 | 0.393 |
| LightGCN-feat | 0.372 | 0.397 |
| PairMLP + lineage counts | 0.406 (0.4062 ± 0.0030) | 0.440 (0.4402 ± 0.0029) |
| LightGCN-feat + lineage | 0.412 (0.4116 ± 0.0020) | 0.454 (0.4537 ± 0.0042) |

Gain of LightGCN-feat + lineage over HeteroSAGE: +0.038 on validation 116 and +0.061 on test 117. On validation 115 (3 seeds) lineage scores 0.4304 ± 0.0040. Three-seed breakdowns: bills with a predecessor reach test Recall@20 0.496 against 0.392 for bills without one, and new legislators appear in the top 20 26% of the time against 22% for LightGCN-feat.

**2x2 ablation, validation 116, 10 seeds:**

| | No lineage | With lineage | Gain |
|---|---|---|---|
| PairMLP (no message passing) | 0.366 | 0.406 (plain counts) | +0.040 |
| LightGCN-feat (fixed propagation) | 0.372 | 0.412 (attention + counts) | +0.040 |
| Message-passing gain | +0.006 | +0.005 | |

**Advancement (3 seeds, not adopted).** LightGCN-feat + lineage: validation 0.800 (0.7998 ± 0.0048), test 0.829 (0.8291 ± 0.0064), test AP 0.172, test Recall@100 0.079. PairMLP + lineage counts: validation 0.795 against 0.792 for PairMLP in the same 3-seed run, test 0.813.

### E.2 Prefix training

Each training bill gives one example per prefix day t in {0, 7, 14, 30}: given everything known at day t, rank the eligible legislators by who joins in (t, t+30]. Each example is built by the baseline code at its own cutoff: target edges and current-Congress pair features stop at day t, members who joined with lag at most t leave the pool, members out of office in the prefix month are excluded, and censored or empty prefixes are dropped. Prefix examples come only from the training Congresses. The model is the lineage model unchanged, with no new parameters. Evaluation, early stopping and refit use day 0 only.

| Prefix day t | Training examples (109-115) | Positives per example | Already joined (removed) | Eligible pool | Weight |
|---|---|---|---|---|---|
| 0 | 25,240 | 7.19 | 8.73 | 339 | 1.672 |
| 7 | 21,837 | 6.63 | 10.88 | 344 | 0.644 |
| 14 | 19,959 | 6.15 | 12.57 | 345 | 0.705 |
| 30 | 17,376 | 5.22 | 15.83 | 343 | 0.810 |

Relative to day 0, days 7, 14 and 30 give 0.87, 0.79 and 0.69 times as many examples, so all prefixes together give 3.3x the day-0 training examples. Share of training bills that gain at least one cosponsor in the window after each prefix: 0.347 (day 0), 0.301 (day 7), 0.276 (day 14), 0.242 (day 30).

- **Weighting.** Day-0 examples carry half of the weighted loss, days 7, 14 and 30 share the other half (mean weight 1).
- **Schedule.** Step-matched: each epoch has exactly the lineage model's number of steps (batches of 256), drawn from fresh shuffles of all prefix examples. With prefixes {0} the loop reproduces the lineage model step for step.

**Results (final model, `pfx_d4_bal`):**

| Evaluation | Seeds | Lineage | Lineage + prefix training | Seed-paired difference |
|---|---|---|---|---|
| Validation 116 | 10 | 0.4116 ± 0.0020 | 0.4166 ± 0.0028 | +0.005, positive on all 10 seeds (+0.0016 to +0.0092) |
| Validation 115 | 3 | 0.4304 ± 0.0040 | 0.4414 ± 0.0007 | +0.011, positive on all 3 seeds (+0.0067 to +0.0159) |
| Test 117 | 10 | 0.4537 ± 0.0042 | 0.4546 ± 0.0040 | +0.001, positive on 6 of 10 seeds (-0.0046 to +0.0073) |
| Locked test 118 | 10 | 0.4476 ± 0.0066 | 0.4481 ± 0.0050 | +0.0005 |

Stopping epochs E* over the 10 seeds range from 7 to 12. Ablations (3 seeds, validation 116, difference over lineage): prefixes {0, 7} +0.0017, day 7 alone -0.0048. Uniform weights over {0, 7, 14, 30}: +0.0060 (validation 116), +0.0091 (validation 115), +0.0029 (test 117). The 3-seed paired bootstrap interval on validation 116 is +0.0061 [-0.0013, +0.0129].

### E.3 GraphGym design search

**Design space (9 dimensions):** aggregation, normalization, dropout, activation, message-passing layers (1 to 4), pre-processing layers, post-processing layers, connectivity (stack or skip-sum), learning rate. Every design is held to HeteroSAGE's parameter budget (685,914 cosponsor, 685,690 advancement).

**Screening.** Controlled random search with 2 base designs and 40 screening runs per task (all 40 successful), screening seed 100, validation 116. Mean run time 4.2 minutes (cosponsor) and 3.1 minutes (advancement) on 8 CPU threads. Finalists: the a-priori design (gym_ref), the consensus design (F1) and the best screened design (F2).

**Best and worst value per dimension** (mean rank inside its groups, 1 = best):

| Dimension | Best, cosponsor | Best, advancement | Worst, cosponsor | Worst, advancement |
|---|---|---|---|---|
| Normalization | layer (1.75) | layer (1.50) | batch (2.25) | batch (2.50) |
| Dropout | 0.3 (1.25) | 0.3 (1.75) | 0 (3.00) | 0.6 (2.50) |
| Activation | swish (1.25) | relu (1.25) | relu (3.00) | swish (2.50) |
| Aggregation | sum (1.25) | mean (1.75) | mean (2.50) | sum (2.50) |
| Message-passing layers | 4 (1.75) | 4 (1.50) | 2 (2.75) | 2 (3.50) |
| Pre-process layers | 2 (1.75) | 2 (1.75) | 1 (2.25) | 3 (2.50) |
| Post-process layers | 3 (1.50) | 1 (1.50) | 2 (2.25) | 3 (2.75) |
| Connectivity | skip-sum (1.50) | skip-sum (1.25) | stack (2.25) | stack (3.00) |
| Learning rate | 0.003 (1.25) | 0.001 (1.75) | 0.001 (3.00) | 0.01 (2.50) |

**Confirmation, cosponsor prediction** (Recall@20, seeds 0-2, mean ± sd). The reference is the 3-seed lineage run.

| Model | Params | Val 116 | Val 115 | Test 117 |
|---|---|---|---|---|
| LightGCN-feat + lineage (reference) | 498,261 | 0.4131 ± 0.0011 | 0.4304 ± 0.0040 | 0.4535 ± 0.0030 |
| GymHGNN gym_ref (+ lineage counts) | 685,955 | 0.4163 ± 0.0019 | 0.4333 ± 0.0012 | 0.4478 ± 0.0010 |
| GymHGNN F1 (consensus) | 665,715 | 0.4194 ± 0.0026 | 0.4282 ± 0.0020 | 0.4440 ± 0.0068 |
| GymHGNN F2 (best screened) | 735,491 | 0.4159 ± 0.0020 | 0.4358 ± 0.0037 | 0.4459 ± 0.0051 |
| GymHGNN F1 + rank map | 666,739 | 0.4194 ± 0.0021 | 0.4336 ± 0.0024 | 0.4427 ± 0.0013 |

GymHGNN F1 + rank map against the reference: +0.0063 (validation 116), +0.0032 (validation 115), -0.0108 (test 117). It fails the two-Congress rule and is not adopted.

**Confirmation, advancement** (AUROC, 3 seeds on validation 115 and test, mean ± sd). For comparison, LightGCN-feat scores 0.804 (validation 116) and 0.825 (test 117) with 10 seeds.

| Model | Params | Val 116 | Val 115 | Test 117 |
|---|---|---|---|---|
| R-GCN (3 seeds) | 290,642 | 0.8043 ± 0.0075 | 0.8064 ± 0.0055 | 0.8095 ± 0.0022 |
| GymHGNN gym_ref | 685,690 | 0.8010 ± 0.0085 | 0.8117 ± 0.0019 | 0.8130 ± 0.0062 |
| GymHGNN F1 (consensus) | 579,946 | 0.8036 ± 0.0066 | 0.8129 ± 0.0016 | 0.8085 ± 0.0035 |
| GymHGNN F2 (best screened) | 633,066 | 0.7910 ± 0.0019 | 0.8055 ± 0.0033 | 0.8014 ± 0.0071 |
| GymHGNN F1 + rank map | 580,970 | 0.8099 ± 0.0074 | 0.8166 ± 0.0025 | 0.8145 ± 0.0044 |

No advancement design gains 0.01 AUROC over LightGCN-feat on validation 116.

### E.4 Rank-transformed features

**Method.** Replace z-scoring of every numeric node feature with a rank map: each feature goes through its empirical distribution, fitted on training Congresses only, to a standard normal quantile. Zero and missing indicators are added for zero-inflated features. Example (Congress 116, fit on 109-115): the skew of the sponsor's report rate goes from 1.660 to -0.403 and its max |z| from 5.869 to 3.045.

**Results, validation 116, seeds 0-2 (paired over seeds):**

| Task | Model | z-score | Rank map | Paired difference | Seeds better |
|---|---|---|---|---|---|
| Cosponsor | LightGCN-feat + lineage | 0.4131 | 0.4105 | -0.0026 | 0 of 3 |
| Cosponsor | PairMLP | 0.3672 | 0.3674 | +0.0003 | 1 of 3 |
| Advancement | R-GCN | 0.8043 | 0.8043 | 0.0000 | 1 of 3 |
| Advancement | LightGCN-feat | 0.8013 | 0.8049 | +0.0036 | 2 of 3 |
| Advancement | PairMLP | 0.7923 | 0.7953 | +0.0030 | 2 of 3 |

Test 117 with the rank map (3 seeds): LightGCN-feat + lineage 0.4541, PairMLP 0.3875 (cosponsor), LightGCN-feat 0.8330, R-GCN 0.8159, PairMLP 0.8090 (advancement). R-GCN + rank map on validation 115: 0.8177. No model passes the adoption rule.

**Tree-invariance check.** Gradient-boosted trees depend only on the order of feature values, so their scores must not change. Validation 116 AUROC per seed is bit-identical with raw features, rank map plus indicators, and rank map only: 0.7958 (seed 0), 0.7888 (seed 1), 0.7923 (seed 2).

### E.5 Other ideas

Each idea was run with 3 seeds. Cosponsor changes are against HeteroSAGE's 10-seed validation score (0.374). The advancement reference is LightGCN-feat (0.804 validation, 0.825 test, 10 seeds).

- **Coalition cascade.** Spread support from the day-0 cosponsors along past co-support ties (influence-cascade style) on top of LightGCN-feat, with a cosponsor auxiliary loss for advancement.
- **Same-Congress snapshots (ROLAND-style).** A snapshot memory updated with current-Congress activity on top of LightGCN-feat.
- **Survival loss (DeepHit-style).** Predict a discrete-time hazard of joining (cosponsor) or of being reported, keeping censored bills (advancement), instead of a fixed-window yes or no.
- **Boosted-tree residual (BGNN-style).** A gradient-boosted tree score as offset, with a LightGCN-feat residual learned on top.

| Idea | Cosponsor val 116 / test 117 | Cosponsor change (val) | Advancement val 116 / test 117 |
|---|---|---|---|
| Coalition cascade | 0.3751 / 0.4029 | +0.002 | 0.808 / 0.829 |
| Same-Congress snapshots | 0.3774 / 0.4059 | +0.004 | n/a |
| Survival loss | 0.3725 / 0.3972 | -0.001 | 0.802 / 0.826 |
| Boosted-tree residual | 0.3644 / 0.3891 | -0.009 | 0.807 / 0.798 |

None passes the adoption rule on either task. Seed standard deviations of these runs are 0.002 to 0.009.

## F. Kumo

### F.1 Kumo Relational (frozen, in-context learning)

**Setup.**

- Package `structured-data-models` 0.3.0 on a Colab T4 GPU. The model is never trained. Every call is seeded.
- Six tables built from our parsed data, every row dated on or before its bill's introduction: bill (128,791), legislator (1,452), committee (416), action (398,166), cosponsorship (589,425), committee_referral (157,080). Only full-committee referrals are kept, actions mentioning "reported" and withdrawn cosponsorships are removed, and the bill table has the day of the Congress instead of the Congress number, absolute dates or a status column.
- Text columns (legislator names, action text, committee names) are in the tables but the package does not consume them (it warns), so they never reach the model.
- Labels, bills, censoring and candidate pools are ours (A.2). Metrics use our code and sponsor-clustered bootstrap.
- Advancement context: 800 advancing and 800 stalled bills from the two Congresses before the one scored (114-115 for 116, 115-116 for 117, 116-117 for 118). Congresses 116-117 together have only 855 advancing bills under our label. All bills of each Congress are scored.
- Cosponsor rows: each (legislator, bill) candidate is a row with three pair features dated on or before introduction (same party as the sponsor, same state, number of the sponsor's earlier bills the legislator cosponsored). Context: 250 positive and 250 negative pairs from the two previous Congresses.

**Hop selection on validation 116** (3 context samples):

| Task | 1 hop | 2 hops | Chosen |
|---|---|---|---|
| Advancement, mean AUROC (range) | 0.528 (0.498-0.548) | 0.488 (0.463-0.522) | 1 hop |
| Cosponsor, Recall@20 (50 bills, 17,832 pairs) | 0.163 | 0.235 | 2 hops |

**Advancement, all bills of the Congress** (Kumo is the mean of 5 context samples):

| Model (same bills) | 117 AUROC [95% CI] | 117 AP | 118 AUROC [95% CI] | 118 AP |
|---|---|---|---|---|
| Kumo Relational (frozen, ICL), 1 hop | 0.578 [0.541, 0.610] | 0.037 | 0.582 [0.549, 0.621] | 0.060 |
| Committee report rate | 0.726 [0.688, 0.761] | 0.079 | 0.721 [0.686, 0.753] | 0.113 |
| Gradient-boosted trees (3 seeds, recomputed in the Kumo notebook) | 0.824 [0.796, 0.850] | 0.155 | 0.816 [0.794, 0.841] | 0.244 |

Kumo AUROC per context sample: 117: 0.591, 0.552, 0.568, 0.599, 0.553. 118: 0.569, 0.605, 0.573, 0.568, 0.573. Kumo Recall@20 / @100 / @500 in 117: 0.005 / 0.017 / 0.060 (committee rate 0.006 / 0.045 / 0.194).

**Cosponsor prediction, 200 random evaluation bills per Congress** (every eligible candidate of each bill: 67,642 pairs in 117 and 70,281 in 118, same pools for every row):

| Model (same 200 bills) | 117 Recall@20 [95% CI] | 117 Recall@10 | 117 NDCG@20 | 118 Recall@20 [95% CI] | 118 Recall@10 |
|---|---|---|---|---|---|
| Kumo Relational (frozen, ICL), 2 hops | 0.308 [0.255, 0.361] | 0.180 | 0.157 | 0.275 [0.227, 0.322] | 0.141 |
| Prior-cosponsorship count (same party as tie-break) | 0.375 [0.317, 0.431] | 0.242 | 0.208 | 0.330 [0.278, 0.379] | 0.208 |
| Sponsor history (+ current Congress) | 0.353 [0.297, 0.408] | 0.249 | 0.204 | 0.307 [0.257, 0.358] | 0.200 |

NDCG@20 in 118: Kumo 0.145, prior-cosponsorship count 0.193, sponsor history 0.184.

**200-bill sample note.** Per-pair scoring is slow, so cosponsor prediction is scored on 200 random bills per Congress. The samples are easier than average: on all evaluation bills, sponsor history scores 0.307 (117, 5,101 bills) and 0.297 (118, 5,138 bills). Kumo reaches about 87% (117) and 90% (118) of sponsor history on the same bills. Compare these rows only with each other.

### F.2 Kumo trained on our data (Kumo Engine)

**Setup.**

- Kumo Engine 1.2.0, NVIDIA's open-source (Apache-2.0) local runtime for relational deep learning, on an RTX 4080. It trains a relational GNN on our data and chooses the architecture with a small AutoML search. No account or API key.
- Seven tables with full history and timestamps: bills (128,791: type, chamber, sponsor, introduction date, 64-dimension title embedding fitted on Congresses 108-115), legislators (1,452), memberships (6,079: Congress-by-Congress party, caucus, state, chamber), cosponsorships (1,540,592), actions (717,740), committee referrals (164,888), committees (416). Columns written after introduction are left out.
- Training rows are exactly ours: each bill with our label (advancement: reported within 180 days. Cosponsor: the list of legislators who cosponsor within 30 days, with day-0 cosponsors as inputs), its introduction date as anchor time, and the Congress split.

| Training rows | Train | Validation | Test |
|---|---|---|---|
| Advancement, fold 117 (109-115 / 116 / 117) | 64,606 | 11,866 | 12,953 |
| Advancement, fold 118 (109-116 / 117 / 118) | 76,472 | 12,953 | 13,844 |
| Cosponsor, fold 117 | 25,240 | 5,391 | 5,101 |
| Cosponsor, fold 118 | 30,631 | 5,101 | 5,138 |

- **Anchor time.** Kumo only lets a row read graph rows dated on or before its anchor time, which is our day-0 cutoff (synthetic check in A.4: test AUROC 0.54).
- **AutoML "best" plan.** Up to 8 trials of up to 16 epochs for advancement and 16 trials for cosponsor prediction, early-stopped. The trial is chosen on validation, then refit on train plus validation. One training run per task and fold (not seeded).
- **Cosponsor scoring.** Predictions are made one introduction date at a time (Kumo's rule for link prediction). Kumo scored 0.720 (117) and 0.549 (118) of the eligible pool members. All evaluation bills are scored with our metric code and sponsor-clustered bootstrap.

**Advancement, all bills:**

| Model | Val AUROC (116) | Test AUROC 117 [95% CI] | AP 117 | Test AUROC 118 [95% CI] | AP 118 |
|---|---|---|---|---|---|
| Kumo trained (Kumo Engine) | 0.687 | 0.656 [0.624, 0.686] | 0.060 | 0.682 [0.650, 0.719] | 0.090 |
| Kumo Relational, frozen | 0.528 | 0.578 [0.541, 0.610] | 0.037 | 0.582 [0.549, 0.621] | 0.060 |
| Committee report rate | 0.771 | 0.726 [0.688, 0.761] | 0.079 | 0.721 [0.686, 0.753] | 0.113 |
| Gradient-boosted trees (10 seeds) | 0.793 | 0.820 | 0.153 | 0.811 | 0.230 |
| LightGCN-feat (10 seeds) | 0.804 | 0.825 | 0.165 | 0.815 | 0.233 |

Kumo Engine Recall@20 / @100 / @500: 0.011 / 0.055 / 0.132 (117) and 0.008 / 0.028 / 0.113 (118). Training lifts Kumo by +0.08 (117) and +0.10 (118) AUROC over the frozen model, and it stays below the committee report rate by 0.07 (117) and 0.04 (118).

**Cosponsor prediction, all evaluation bills (5,101 in 117, 5,138 in 118), same pools as our models:**

| Model | Test 117 [95% CI] | Recall@10 117 | NDCG@20 117 | Test 118 [95% CI] | Recall@10 118 |
|---|---|---|---|---|---|
| Kumo trained (Kumo Engine) | 0.226 [0.211, 0.240] | 0.144 | 0.144 | 0.178 [0.163, 0.194] | 0.105 |
| Sponsor history (+ current Congress) | 0.307 [0.291, 0.325] | 0.204 | 0.193 | 0.297 [0.280, 0.315] | 0.194 |
| HeteroSAGE (10 seeds) | 0.393 | 0.255 | 0.244 | 0.387 | 0.256 |
| Final model (10 seeds) | 0.455 | 0.326 (3 seeds) | 0.306 (3 seeds) | 0.448 | 0.319 |

Kumo Engine NDCG@20 in 118: 0.103. Trained Kumo reaches 74% (117) and 60% (118) of sponsor history on all bills. It does not see our engineered pair features and learns them from the raw tables. The frozen model was scored only on the 200-bill sample with three pair features as inputs, so frozen and trained cosponsor numbers are compared to sponsor history on their own bills (frozen 87% to 90% on the sample, trained 60% to 74% on all bills).

## G. Reproducibility

**Which notebook produced which table.**

| Source | Tables |
|---|---|
| `CS224W - 01 Data Parsing.ipynb`, `src/data_processing/` | Parsed tables in `data/parsed/` (A.1) |
| `CS224W - 02 Data Exploration.ipynb`, `src/exploration/` | A.1 row counts, censoring and split statistics (plots B1-B4, C1-C4) |
| `local_notebooks/CS224W - 03 Heuristic & Graph Baselines (local GPU, 10 seeds).ipynb` | A.3, A.4 graph counts, D.1, D.2, D.3 baselines. Saved in `src/baselines_results/gpu_10seeds_fold117/` and `gpu_10_seeds_holdout118/` |
| `CS224W - 03 Heuristic & Graph Baselines.ipynb` (Colab) | Same pipeline, single seed or 3-seed cached results |
| `local_notebooks/CS224W - 05 Graph Based Improvements (local GPU, 10 seeds).ipynb`, `src/improvements/` | E.1 to E.4, D.3 final model and lineage on 118, lineage and prefix plots |
| `CS224W - 05 Graph Based Improvements.ipynb` (Colab) | Same content with cached 3-seed results |
| `src/improvements/results/` (`lineage_memory`, `prefix_supervision`, `graphgym_design`, `rank_map`, `round2_final`) | Saved 3-seed results for E.1 to E.4 |
| `CS224W - 04 Kumo Relational.ipynb`, `src/kumo_relational/` | F.1 |
| `local_notebooks/CS224W - 04 Kumo Engine (trained GNN, local GPU).ipynb`, `src/kumo_trained/` | F.2. Saved in `src/baselines_results/kumo_engine_best/` (`summary.csv`, `kumo_metrics.csv`, predictions) |

**Seeds.** Learned baselines, lineage, prefix training and the locked test use seeds 0-9. Exploratory runs use seeds 0, 1, 2. GraphGym screening uses seed 100. Kumo Relational context samples use seeds 0-2 (validation) and 0-4 (test). Kumo Engine training is not seeded, so a rerun gives slightly different numbers.

**Hardware and software.**

- Local runs: NVIDIA GeForce RTX 4080, torch 2.6.0+cu124, torch_geometric 2.8.1, pandas 3.1.0, numpy 2.4.6.
- Kumo Engine: RTX 4080, kumo-engine 1.2.0, torch 2.15.0, pandas 2.3.3 (separate environment, Kumo Engine needs pandas below 3).
- Kumo Relational: Colab T4 GPU, structured-data-models 0.3.0, torch 2.14.1.

**Measured runtimes** (from notebook outputs):

| Step | Time |
|---|---|
| Baselines, fold 117, all models and heuristics, 10 seeds (RTX 4080) | 94.9 minutes |
| LightGCN-feat + lineage, val fit + refit + test, per seed (RTX 4080) | 261 to 376 s |
| PairMLP + lineage counts, per seed (RTX 4080) | 27 to 44 s |
| Prefix training, val fit + refit + test, per seed (RTX 4080) | 1,007 to 1,558 s |
| Same steps per seed on a laptop, 8 threads: lineage, counts, prefix, R-GCN + rank map (val fit) | 147, 35, 495, 54 s |
| GraphGym screening, mean per run, 8 threads | 4.2 min (cosponsor), 3.1 min (advancement) |
| Kumo Relational, corpus and day-0 tables (Colab) | 24 s |
| Kumo Engine training per task and fold (RTX 4080) | 7.8 min (advancement 117), 9.0 min (cosponsor 117), 10.2 min (advancement 118), 10.6 min (cosponsor 118) |

**Links.**

- Code: https://github.com/AlexRivas502/cs224w-bill-cosponsor-prediction
- Colab: https://drive.google.com/file/d/1paeOVpNTWKT27dQ9dfuEmHFZ-Lg5Tgy1/view?usp=sharing
- Data exploration plots: notebook 02 (plots B1-B4, C1-C4). Lineage and prefix-training plots: notebook 05.
- Kumo Engine package: https://pypi.org/project/kumo-engine/
