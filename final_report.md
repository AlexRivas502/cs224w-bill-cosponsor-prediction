# Predicting Bill Advancement and Cosponsorship with Graph Deep Learning on Congress.gov Data

Final Report · Stanford University CS224W - Machine Learning with Graphs, Fall 2026
Andrew Lawlor (`adlawlor@stanford.edu`) · Alex Rivas (`alex502@stanford.edu`)

>**Abstract.** Which bills will move, and who will sign on next? We turn 20 years of U.S. Congress records (about 154,000 bills and 1.9 million cosponsorships) into a leak-free temporal graph and predict, on the day a bill is introduced, whether it will be reported out of committee and which legislators will cosponsor it. On cosponsor prediction, GNNs beat the best heuristic by about 28%, mostly through pair features. Adding edges from each bill to its earlier versions lifts Recall@20 from 0.393 to 0.454, and training on every prefix of its cosponsor list adds little on top (0.455). On advancement, gradient-boosted trees match the best GNN (AUROC 0.820 against 0.825). Kumo Relational, a frozen relational foundation model scored with our labels, cutoffs and candidate pools, stays below simple heuristics on both tasks: AUROC 0.578 against 0.726 for a committee heuristic, and 87% to 90% of a sponsor-history heuristic's Recall@20 on the same 200 sampled bills per Congress. On Congress 118, a locked test that nothing was tuned on, the final model reaches Recall@20 0.448 against 0.387 for the best baseline.

---

## 1. Why this problem

Legislative staff, advocacy groups and government-affairs platforms (Quorum, FiscalNote, GovTrack) ask two questions every day: *which bills are going to move?* and *whom should we ask for support next?* Both answers are relational. In our data, 76.6% of cosponsorships are same-party, and 54.7% come from a legislator who already backed the same sponsor earlier in that Congress. Earlier work has used cosponsorship networks to explain which bills pass [1] and to distinguish kinds of cosponsorship [2], which makes Congress a natural, public, timestamped graph benchmark in the spirit of RelBench [3].

We approach it two ways: trained GNNs on a leak-free graph, built up from strong heuristics and a no-graph control, and Kumo Relational [4, 5], a pretrained relational foundation model that predicts from labeled examples with no training on our data, scored with exactly our labels, cutoffs and candidate pools. Comparing them shows how far a general-purpose model gets on its own, and what task-specific training and features add.

## 2. Data

### Sources

All data comes from the Congress.gov API [6]: legislators, committees, and every bill with its sponsor, cosponsors (and the date each signed on), committee referrals and actions. For the bill records we used the API's bulk-download equivalent, the BILLSTATUS files published on GovInfo [7]. Figure 1 shows the resulting tables. Congresses 116 to 118 are the largest, with 14,340 to 16,565 law-capable bills each.

![](report_figures/fig_schema_compact.png)

*Figure 1: Relational schema for Congresses 108-118 (row counts per table, arrows point from foreign key to primary key).*

### What we used, and how we cleaned it

| Step | What we did | Why |
|---|---|---|
| Time range | Congresses 108-118 (2003-2024). 119 excluded | 119 is still in session, so its outcomes are unknown |
| Bills | Law-capable types only: HR, S, HJRES, SJRES (128,791 bills) | Simple and concurrent resolutions cannot become law |
| Parsing | Converted the API data from XML into Parquet tables (173,437 XML files) | Columnar tables, partitioned by Congress, are fast to load and join |
| Cosponsorships | 1,771 withdrawn cosponsorships removed (1.92M remain) | A withdrawn signature is not support |
| Point-in-time facts | Describe each legislator as they were *during that Congress* (their party and chamber then, not today). Only members actually in office on the prediction date count as possible cosponsors | Legislators switch parties, change chambers and leave office. Using today's values would leak information from the future |
| Censoring | Drop bills whose label window runs past the end of their Congress (Section 3) | Bills die at adjournment, so their outcome can never be observed |
| Leaky fields | For the bills we predict on, never use legislative subjects, CRS summaries, later text versions, final counts (e.g. total cosponsors) or, for advancement, the policy area | These are written or updated *after* introduction and encode the outcome. History bills from earlier Congresses are finished, so their outcomes are known facts (Section 4.1) |

## 3. Evaluation protocol (shared by both tasks)

Both tasks predict at the moment a bill is introduced, using only information dated on or before that moment. Two design choices make this honest: a temporal split and graphs built as of the prediction time.

### A temporal split by Congress

A random split would leak the future: for 40% of evaluation bills, a near-identical bill introduced later would sit in the training set. A split within a Congress fails differently, because bills introduced late in a session never get an observable outcome (67% of the last fifth are censored for the 180-day label). So we split by whole Congresses, in time order (Figure 2): train on Congresses up to *c*-2, tune on *c*-1, then retrain on everything up to *c*-1 and score Congress *c* once.

All development results use fold 117: train on 109-115, validate on 116, retrain on 109-116, test on 117. Congress 108 serves only as history, since it has no earlier Congresses of its own. To adopt an improvement, we also require it to help on a second validation Congress (115), a rule we added after the design search of Section 7.4. **Congress 118 is locked**: never used for any choice, and scored once at the end (Section 8).

Kumo Relational follows the same protocol: our labels, our bills and our censoring rule, tables cut at each bill's introduction, and labeled context drawn from the two Congresses before the one scored (115-116 for test 117, 116-117 for 118). Its one setting, the number of hops, was chosen on validation Congress 116, so Congress 117 and Congress 118 are both clean tests for it.

![](report_figures/fig_rolling_split.png)

*Figure 2: Rolling-origin evaluation folds.*

### Graphs built as of the prediction time

For each target Congress *k* we build one graph (Figure 3). Legislators, committees and the bills of the three previous Congresses form the history part, with edges in both directions. Each new bill of Congress *k* receives only incoming edges dated on or before its cutoff (its sponsor, cosponsors so far and committee referrals), so target bills cannot see each other or the future. For cosponsor prediction, activity earlier in the same Congress enters as pair features computed up to the bill's cutoff day. Automated tests delete every event after the cutoff and confirm that no model input changes.

![](report_figures/fig_leakfree_graph.png)

*Figure 3: Leak-free graph for target Congress k. History edges run both ways, target bills only receive edges dated on or before their cutoff, and labels are never edges.*

## 4. Models and training

### 4.1 What the models see

Each node type gets features describing it *as of* the prediction time, standardized using the training Congresses only.

| Node | Features |
|---|---|
| Legislator (21) | Party, chamber, majority status, tenure, new member, and sponsoring and cosponsoring rates over the previous three Congresses. No ID, so new members can be scored, as in GraphSAGE [8] and PinSAGE [12] |
| History bill (82) | Bill type, chamber, sponsor's majority status, final cosponsor count, cross-party share, whether it advanced, title embedding. Finished bills, so outcomes are known facts |
| Target bill (88) | Chamber, timing, the sponsor's majority status, tenure and report rate, day-0 cosponsors, referred committees and their report rates, title embedding |
| Committee (4) | Chamber, referrals per Congress, historical report rate |

The title embedding is TF-IDF over the title *as introduced*, reduced to 64 dimensions, fitted on the training Congresses only. Because some cosponsor signals belong to a (bill, legislator) *pair*, the cosponsor head also reads 22 leak-free pair features, computed only from events dated on or before the bill's cutoff. Fifteen come from the three previous Congresses: how often the candidate backed this sponsor and the reverse, popularity, 1- and 2-hop random-walk proximity, co-support with the day-0 cosponsors, same caucus or state, and a few flags. Seven repeat the main ones for the current Congress up to the cutoff day.

### 4.2 Three GNN encoders and a no-graph control

All three GNNs mix in information from each node's neighbors, two hops deep, but differ in how:

- **HeteroSAGE** (GraphSAGE [8] per relation): averages neighbors separately for each edge type. It works from features, not IDs, so it handles unseen nodes.
- **R-GCN** [9]: learns a separate transformation per edge type, with the 11 types sharing 4 basis matrices.
- **LightGCN-feat** [10]: spreads features with a fixed normalized average and learns only an MLP on the result, testing whether *learned* message passing is needed at all.

**PairMLP** is the same model with message passing switched off, so comparing against it isolates what the graph adds. We skipped GIN, whose extra expressiveness matters for distinguishing graph structures, and HGT, which has more parameters than our roughly seven training graphs can support. All models share the same input encoders and output heads (Figure 4).

![](report_figures/fig_model_pipeline.png)

*Figure 4: Shared pipeline. One encoder per model, a node head for bill advancement and a link head (two-tower dot product plus a pair-feature MLP) for cosponsor prediction.*

### 4.3 A different approach: Kumo Relational

Kumo Relational [4, 5] is a foundation model pretrained once, on many relational databases, in the relational deep learning setting [11]. We do not train it on our data. Instead, at prediction time we give it a set of labeled examples, the *context*, alongside the rows to score, and it conditions its predictions on them, much like giving a large language model a few worked examples in its prompt. Its weights never change. Only its inputs do.

Figure 5 shows this for bill advancement. (1) The context is a set of bills from earlier Congresses, each labeled advanced or stalled. (2) For each test bill, the model reads its neighborhood in our database up to `num_hops` hops: at one hop its sponsor, cosponsors, committee referrals and day-0 actions. At two hops it also reads the sponsor's earlier bills, the cosponsors' other bills and the committee's past bills, all dated on or before introduction. We choose the number of hops on validation, separately for each task (Sections 5.4 and 6.4). (3) The frozen model compares the test bill with the labeled context and outputs a probability that it advances. For cosponsor prediction, each (legislator, bill) candidate is a row with three pair features (same party, same state, prior cosponsorships of the sponsor's bills), a small subset of the 22 our models read.

![](report_figures/fig_kumo_icl.png)

*Figure 5: How Kumo Relational predicts bill advancement with in-context learning. Labeled context bills (1) and the test bill's neighborhood up to `num_hops` (2) are given to the frozen model (3), which scores the test bill. The score shown is illustrative.*

Because predictions depend on the context, its size, source and sampled bills all change the scores, so we average over several context samples (five per test Congress, each seeded so runs are reproducible). Needing no training makes Kumo quick to set up, but it cannot specialize to our data the way a trained model can. It is therefore a reference point: how far a general-purpose relational model gets without task-specific training.

### 4.4 Training and hyperparameters

All trained models share the same input encoders, heads and training loop: two layers, hidden size 128, dropout 0.2, AdamW (learning rate 3e-3, or 1e-3 for LightGCN-feat) with warmup and cosine decay. Cosponsor prediction uses a listwise softmax over each bill's full pool of eligible legislators, so it needs no negative sampling. Advancement uses binary cross-entropy. We stop early on validation, retrain on train plus validation for the same number of epochs, and score the test Congress once. Baselines and the two adopted improvements use 10 seeds, and the other improvement ideas use 3. 95% bootstrap confidence intervals are resampled by sponsor. Kumo Relational is not trained, so the training setup does not apply to it. Its scores go through the same metric code and sponsor-resampled bootstrap.

**How we chose the hyperparameters.** Validation decides and test is only reported. We set every default before seeing any score, from the lectures, the papers we build on [2, 8, 9, 10] and the structure of the data. Two layers, because the signal runs legislator to bill to legislator, and both [2] and [9] use two. Mean aggregation, so a prolific cosponsor with 1,000 history edges stays on the same scale as a freshman with 10. LayerNorm, because degree statistics differ between Congress graphs. Learning rate 3e-3, between the 1e-4 of [2] and the 1e-2 of [9]. We then varied one setting at a time around these defaults, on validation only (about 85 runs). Advancement used the mean AUROC over validation Congresses 114 to 116, a steadier signal than one Congress.

| Setting | Values tried | Outcome |
|---|---|---|
| Learning rate | 1e-3, 3e-3 (3e-4 to 3e-3 for LightGCN-feat) | Defaults best |
| Width | 64, 128, 256 | Equal within noise |
| Dropout | 0.2, 0.3, 0.5 | 0.5 adopted for LightGCN-feat on advancement only |
| DropEdge [15] | 0, 0.1, 0.2 | Equal within noise |
| History window | 2 or 3 Congresses | 2 worse |
| Cosponsor loss | Listwise softmax, BPR [13] | BPR 0.003 to 0.005 worse |
| Weight decay (AdamW [14]) | 1e-4, 1e-3, 1e-2 | Larger equal or worse |
| R-GCN bases | 4, 8 | 8 gave +0.005 AUROC, below the bar |

A change had to beat the default by more than 0.005 Recall@20 or 0.01 AUROC, about two seed standard deviations. The seeds of the defaults already differed by 0.001 to 0.006, and no setting gained more than that. Only dropout 0.5 for LightGCN-feat on advancement was adopted, because it won in all 6 seed-by-Congress checks even though its +0.004 gain was below the bar. Section 7.4 tests whether the flat surface was real with a GraphGym design search. The four models therefore differ in only a few settings:

| | HeteroSAGE | R-GCN | LightGCN-feat | PairMLP |
|---|---|---|---|---|
| Message passing | One SAGEConv per relation (11) | 11 relations, 4 shared bases | Fixed Â^j X as in SGC [16], hops concatenated as in SIGN [17] | None |
| DropEdge | 0.1 | 0.2 | None | None |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 3e-3 |
| Dropout | 0.2 | 0.2 | 0.2 cosponsor, 0.5 advancement | 0.2 |
| Parameters (cosponsor) | 686k | 291k | 463k | 125k |

Full configurations and every search result are in the [technical appendix](https://github.com/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/TECHNICAL_APPENDIX.md).

## 5. Bill advancement

### 5.1 Task and metrics

**Will a law-capable bill be reported out of committee within 180 days of introduction?** Most are not, as committees winnow most bills early [18]: 5.6% of uncensored bills overall, and 2.8% (364 of 12,953) in test Congress 117. The base rate also moves between Congresses (8.7% in 115, 4.1% in 116, 4.4% in 118).

Accuracy is useless here, since predicting "no" for every bill is 97% accurate. Our headline metric is **AUROC**: the probability that a random advancing bill is scored above a random stalled one, which does not depend on the base rate (random = 0.5). **AP** focuses on the top of the ranking (random = the positive rate, 0.028). **Recall@k** asks what share of advancing bills land in a top-*k* watch list (maximum 0.055 at k = 20 and 0.275 at k = 100).

### 5.2 Baselines

Committees are the gatekeepers: by first committee, the training-Congress report rate runs from 0.3% (Senate Agriculture) to 23.5% (House Science), against 6.3% overall (Figure 6). So our heuristic is each committee's historical report rate. Because advancement is largely a property of a single bill (its sponsor, majority status, committees and original cosponsors), logistic regression and gradient-boosted trees on the bill's 88 features show how much signal exists without any graph. Gradient-boosted trees are the standard baseline in relational benchmarks [3].

![](report_figures/expl_C4_committee_rates.png)

*Figure 6: Share of bills reported within 180 days by first committee of referral (training Congresses 109-115, committees with 300+ bills).*

### 5.3 Results

Test Congress 117, mean over 10 seeds. Brackets are 95% bootstrap CIs.

| Model | Val AUROC (116) | Test AUROC (117) | AP | Recall@20 | Recall@100 | Recall@500 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Random | 0.500 | 0.500 | 0.028 | 0.002 | 0.008 | 0.039 |
| Kumo Relational (frozen, ICL)* | 0.528 | 0.578 [0.541, 0.610] | 0.037 | 0.005 | 0.017 | 0.060 |
| Committee report rate | 0.771 | 0.726 [0.688, 0.761] | 0.079 | 0.006 | 0.045 | 0.194 |
| Logistic regression | 0.768 | 0.794 [0.761, 0.823] | 0.130 | 0.017 | 0.082 | 0.247 |
| Gradient-boosted trees | 0.793 | 0.820 [0.791, 0.846] | 0.153 | 0.015 | 0.085 | 0.281 |
| PairMLP (no message passing) | 0.790 | 0.799 [0.766, 0.829] | 0.135 | 0.017 | 0.078 | 0.251 |
| HeteroSAGE | 0.800 | 0.805 [0.770, 0.833] | 0.149 | **0.020** | 0.082 | 0.273 |
| R-GCN | 0.799 | 0.806 [0.772, 0.835] | 0.150 | 0.019 | 0.085 | 0.278 |
| **LightGCN-feat** | **0.804** | **0.825** [0.796, 0.851] | **0.165** | 0.019 | **0.095** | **0.300** |

*\* Same bills and label. Mean of 5 context samples on test, 1 hop chosen on validation (3 context samples). Setup in Section 5.4.*

The trained models beat the committee heuristic by 0.07 to 0.10 AUROC, and LightGCN-feat's top 100 bills include about 35 of the 364 that advance, against 16 for the heuristic and 3 at random. Among the trained models, though, most of the signal sits in the bill's own features: gradient-boosted trees reach 0.820, HeteroSAGE and R-GCN stay about 0.015 below them, and LightGCN-feat only ties them (+0.005, within noise). Differences between learned models at every k are within the confidence intervals. **For this task, a tabular model is the bar the graph has to clear.** Kumo Relational, with no training, reaches 0.578: above chance but well below the committee heuristic, with about 6 advancing bills in its top 100 (Section 5.4).

### 5.4 Kumo Relational: aligned setup and what changed

**Setup.** Kumo scores every bill of the Congress (12,953 in 117 and 13,844 in 118) with our 180-day label and censoring rule, so every row of the table below covers the same bills. It reads six of our own parsed tables (bill, legislator, committee, action, cosponsorship, committee referral). Every row a bill can reach is dated on or before its introduction: referrals and actions are cut at introduction, no day-0 action mentions "reported", and withdrawn cosponsorships are removed. Bills carry no latest status, Congress number or absolute dates, only the day of the Congress. Six automated leak checks all return zero rows. The package does not read text columns, so unlike our models Kumo never sees titles. The context holds 800 advancing and 800 stalled bills from the two previous Congresses. A balanced 1,000 per class was impossible, because Congresses 116-117 together have only 855 advancing bills under our label. On validation Congress 116, one hop scored 0.528 and two hops 0.488, so we use one hop.

| Same bills, our label | AUROC 117 [95% CI] | AP 117 | AUROC 118 [95% CI] | AP 118 |
|---|:---:|:---:|:---:|:---:|
| Kumo Relational (frozen, ICL) | 0.578 [0.541, 0.610] | 0.037 | 0.582 [0.549, 0.621] | 0.060 |
| Committee report rate | 0.726 [0.688, 0.761] | 0.079 | 0.721 [0.686, 0.753] | 0.113 |
| Gradient-boosted trees (3 seeds, recomputed in the Kumo notebook) | 0.824 [0.796, 0.850] | 0.155 | 0.816 [0.794, 0.841] | 0.244 |

*Random AP equals the base rate: 0.028 in 117 and 0.044 in 118. Kumo is the mean of 5 context samples. Single samples range from 0.552 to 0.599 (117) and from 0.568 to 0.605 (118).*

Kumo is stable across Congresses and above chance, but close to chance on validation and 0.14 to 0.15 AUROC below the committee heuristic. Committee gatekeeping is exactly the kind of pattern a model has to learn from this database, and a frozen model reading 1,600 labeled bills does not recover it.

**What the corrections changed.** Our first Kumo runs reported AUROC 0.671 on 117 and 0.667 on 118. Three things inflated them: a broader label (any action mentioning "reported", 1,033 positives in 117 against our 364, mostly markup votes), committee referrals not cut by date (including other-chamber referrals that only happen after a bill passes its own chamber), and settings tuned on 117 itself. Aligning all three cost Kumo about 0.09 AUROC.

## 6. Cosponsor prediction

### 6.1 Task and metrics

**Given a new bill, rank every legislator who could still sign on (same chamber, in office, not the sponsor, not already a cosponsor) by how likely they are to cosponsor within the next 30 days.** The window follows how support arrives: 41.6% of cosponsorships are original cosponsors on day 0, which the model gets as input, and 62.0% are in by day 30 (Figure 7).

![](report_figures/expl_C2_cosponsor_timing.png)

*Figure 7: Cumulative share of cosponsorships by days since introduction, Congresses 108-118 (original cosponsors count as day 0).*

Our headline metric is **Recall@20**, the share of a bill's new cosponsors in the model's top 20, a realistic shortlist for staff deciding whom to contact. It weights every bill equally, which matters because the top 10% of bills hold 63% of all cosponsorships. We rank the full pool (about 440 House members or 100 senators), never a sample, and also report Recall@10 and NDCG@20.

### 6.2 Baselines

Two patterns hold in every Congress: most cosponsorships are same-party (76.6%), and most come from someone who already backed the same sponsor earlier in the Congress (54.7%). Our heuristics follow from them: party plus popularity, sponsor history, a 2-hop random walk, and versions that also count activity earlier in the same Congress. SVD matrix factorization adds a classic recommender baseline, though it cannot score legislators it has never seen. That matters: each Congress brings 9.5% to 19.3% new legislators, which is why our models build legislators from features rather than IDs.

### 6.3 Results

Test Congress 117 has 5,101 bills with at least one new cosponsor. Learned models show the mean over 10 seeds.

| Model | Val Recall@20 (116) | Test Recall@20 (117) | Recall@10 | NDCG@20 |
|---|:---:|:---:|:---:|:---:|
| Party + popularity | 0.204 | 0.191 | 0.113 | 0.115 |
| Learned embeddings (SVD) | 0.276 | 0.283 | 0.191 | 0.182 |
| Sponsor history (+ current Congress) | 0.288 | 0.307 | 0.204 | 0.193 |
| 2-hop random walk (+ current Congress) | 0.286 | 0.308 | 0.199 | 0.192 |
| PairMLP (no message passing) | 0.366 | 0.386 | 0.249 | 0.241 |
| **HeteroSAGE** | **0.374** | 0.393 | 0.255 | 0.244 |
| R-GCN | 0.370 | 0.392 | 0.255 | 0.244 |
| LightGCN-feat | 0.372 | **0.397** | **0.262** | **0.249** |

*Kumo Relational is scored on a 200-bill sample per Congress, so it is compared on those bills in Section 6.4: Recall@20 0.308 against 0.353 for sponsor history on the same 117 bills.*

Every GNN beats the best heuristic by about 0.09 Recall@20, roughly 28%: the model's top 20 holds about 40% of a bill's future cosponsors, against 31%. But most of that gain is already in PairMLP, from learning to combine leak-free pair features with legislator features. Message passing adds only +0.004 to +0.008 on validation and +0.006 to +0.011 on test, and the three GNNs cannot be ranked against each other. Learned models also find new legislators in the top 20 about 23% of the time, against 5% for the heuristics. Kumo Relational, used frozen, stays below the sponsor-history heuristic on the same bills (Section 6.4).

### 6.4 Kumo Relational: aligned setup and lessons

**Setup.** Each (legislator, bill) candidate is a row with three pair features dated on or before introduction: same party as the sponsor, same state, and prior cosponsorships of the sponsor's bills. Pools and the 30-day label are exactly ours. The context is 250 positive and 250 negative pairs from the two previous Congresses. On 50 validation bills, two hops beat one (Recall@20 0.235 against 0.163), so we use two. Kumo scores every candidate pair separately, which is slow, so we score every eligible candidate of 200 random bills per Congress, and score our heuristics on the same bills and pools.

| Same 200 bills | Recall@20 117 [95% CI] | Recall@10 117 | NDCG@20 117 | Recall@20 118 [95% CI] | Recall@10 118 | NDCG@20 118 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Kumo Relational (frozen, ICL), 2 hops | 0.308 [0.255, 0.361] | 0.180 | 0.157 | 0.275 [0.227, 0.322] | 0.141 | 0.145 |
| Prior-cosponsorship count (same party as tiebreaker) | **0.375** [0.317, 0.431] | 0.242 | **0.208** | **0.330** [0.278, 0.379] | **0.208** | **0.193** |
| Sponsor history (+ current Congress) | 0.353 [0.297, 0.408] | **0.249** | 0.204 | 0.307 [0.257, 0.358] | 0.200 | 0.184 |

Kumo trails both heuristics on both Congresses, reaching about 87% (117) and 90% (118) of sponsor history. The prior-cosponsorship count simply ranks candidates by one of Kumo's own three pair features, so on these bills a frozen model reading that feature plus the neighborhood does worse than sorting by it. The samples are somewhat easier than average: sponsor history scores 0.353 and 0.307 on the 117 and 118 samples, against 0.307 and 0.297 on all bills (5,101 and 5,138). Our trained models were not scored on these 200 bills, but on all bills they beat sponsor history by about 28% (Section 6.3).

**What we learned using Kumo.** Three lessons from developing these runs apply to any frozen relational model. Columns whose test values never appear in the context, such as the Congress number or absolute dates, can flip predictions, so we removed them. Without pair features, Kumo produced exactly two scores per bill, one for women and one for men, because gender was the only attribute that differed between candidates. Counting distinct scores per bill catches features that never reach the model. Results vary with the context sample, so several must be averaged.

## 7. Improvements: making the graph earn its keep

### 7.1 Where the gains came from

Sections 5 and 6 left the same question: if the graph adds so little beyond features, what is it failing to tell the models? On validation Congress 116, the heuristics reach Recall@20 of 0.204 to 0.288 and PairMLP, with no message passing, reaches 0.366. The three GNNs add only +0.004 to +0.008. Kumo Relational points the same way from outside our pipeline: reading a two-hop neighborhood without task-specific training, it did not match a simple count of prior cosponsorships on the same bills. Reading more of the same graph is not enough. The missing signal has to be exposed. We tried eight ideas across both tasks, judged against the best baseline on validation (HeteroSAGE for cosponsor prediction, LightGCN-feat for advancement). Two were adopted, both for cosponsor prediction.

### 7.2 Lineage edges: a bill reads its earlier versions

**Motivation.** Many bills are reintroductions, a pattern political scientists have traced through text reuse [19]: in the training Congresses, 46% to 62% of new bills have a close title match among the same chamber's bills of the previous three Congresses, and 24% to 35% reuse an earlier title word for word. And supporters come back: among bills with a predecessor, 44% to 52% of the new bill's cosponsors had backed a predecessor, against 7% to 8% for random history bills (Figure 8). Yet no edge connected a bill to its earlier version.

![](report_figures/expl_D3_backers_return.png)

*Figure 8: Share of a new bill's cosponsors who sponsored or cosponsored one of its predecessors, compared with random same-chamber history bills (shuffled control).*

**The edges.** We add a new relation from history bills to each new bill: its top 3 same-chamber title matches (cosine similarity at least 0.5, on the training-fitted title TF-IDF) plus up to 5 exact title matches, with 8 edge features (similarity, exact match, same sponsor, same party, Congresses back, same bill type). The edges only point from finished bills into the new bill, so they are leak-free. In Congress 117, 59% of target bills get at least one predecessor (Figure 9).

![](report_figures/fig_leakfree_graph_lineage.png)

*Figure 9: The leak-free graph with the new lineage edges (purple), from earlier versions of a bill to the new bill.*

**How the model reads them.** A small module on top of LightGCN-feat (about 35,600 extra parameters, untuned) reads the relation two ways: the new bill *attends over its predecessors*, whose outcomes travel inside the message as in retrieval-augmented models [20, 21], and each candidate gets *counts of how often they backed a predecessor*, which feed the cosponsor score.

**Result (10 seeds): Recall@20 rises from 0.374 to 0.412 on validation (+0.038) and from 0.393 to 0.454 on test (+0.061)** over the best baseline. The gain lands where it should: in the 3-seed runs, bills with a predecessor reach 0.496 on test, against 0.392 without one. A 2x2 ablation (10 seeds) shows where it comes from:

| Validation Recall@20 | No lineage | With lineage | Gain |
|---|:---:|:---:|:---:|
| PairMLP (no message passing) | 0.366 | 0.406 (plain counts) | +0.040 |
| LightGCN-feat | 0.372 | 0.412 (attention + counts) | +0.040 |
| *Message-passing gain* | *+0.006* | *+0.005* | |

Lineage adds about +0.04 whether or not the model passes messages, and message passing adds about +0.005 either way. **The win came from exposing a relation the data always had, not from a more powerful propagation rule.** Adding a candidate signal as plain counts to PairMLP, which takes minutes, turned out to be a cheap and reliable test of whether it would help (PairMLP with lineage counts reaches 0.440 on test).

### 7.3 Prefix training: learning from every day of a bill's support

A bill's cosponsor list grows over time, but our models used each training bill only once, at day 0. Support keeps arriving: 30%, 28% and 24% of bills still gain a cosponsor in the 30 days after day 7, 14 and 30. Following graph generative models such as GraphRNN [24], which train on every prefix of a sequence, each training bill now gives one example per prefix day *t* in {0, 7, 14, 30}: given everything known at day *t*, who joins in the next 30 days? Each example is built with the same leak-free code as day 0, giving 3.3 times as many training examples from the same data. Day-0 examples carry half the loss, and each epoch has the same number of steps as before, so any gain comes from data, not longer training.

**Result.** With the 3 seeds we used to decide, prefix training added +0.006 on validation 116 and +0.011 on validation 115 over the lineage model, with all 6 seed-by-Congress validation differences positive, so it passed our two-Congress rule and we adopted it. The gain needs the longer prefixes: adding only day 7 gives +0.002. Rerun with 10 seeds, the validation gain held (+0.005 on validation 116, positive for all 10 seeds), but the test gain shrank to +0.001 (from +0.006 with 3 seeds, 6 of 10 seeds positive), and on Congress 118 it adds +0.0005. Prefix training gives a small, consistent validation gain that mostly does not carry to test. Lineage is the real gain. We keep it in the final model because it passed our validation rule, and removing it after seeing the 10-seed test numbers would be a choice made on test.

### 7.4 What else we tried

| Idea | Was its information already in the model? | Cosponsor, Val Recall@20 change (116) | Advancement, Val AUROC (116, reference 0.804) |
|---|---|:---:|:---:|
| Lineage edges (7.2) | No | **+0.038, adopted** | 0.800 |
| Prefix training (7.3) | Partly: same data, 3.3x the examples | **+0.005, adopted** | n/a |
| Coalition cascade [25] | Yes: co-support pair features | +0.002 | 0.808 |
| Same-Congress snapshots (ROLAND-style [28]) | Yes: current-Congress pair features | +0.004 | n/a |
| Survival model or loss [27] | Yes: same labels, same encoder | -0.001 | 0.802 |
| Boosted-tree residual (BGNN-style [26]) | Yes: the trees see the same features | -0.009 | 0.807 |
| GraphGym design search [22] | n/a (same information) | +0.006, but +0.003 on val 115 and -0.011 on test | 0.810 |
| Rank-transformed features [23] | n/a (same information) | -0.003 to +0.004 | 0.805 |

*Lineage and prefix training use 10 seeds on cosponsor prediction (prefix training's change is over lineage). All advancement values and the other ideas use 3 seeds. Seed standard deviations are 0.002 to 0.009, so no advancement idea is distinguishable from the reference.*

The GraphGym design looked best on one validation Congress but not on the second, and was worse on test: the winner's curse of picking the best of many candidates on one validation set. After seeing it, we tightened our rule so that a change must beat the reference on **both** validation Congresses. Prefix training, tested afterwards, passed, though Section 7.3 shows how little of its gain reached test.

On advancement, nothing beat LightGCN-feat. Even lineage failed there, although 28.6% of bills whose predecessor was reported advance themselves, against 6.6% overall. The sponsor's and committees' past report rates likely already carry much of that signal. Advancement looks feature-limited: committee gatekeeping depends on information our graph lacks, such as committee membership and chairs, leadership priorities and bill text.

**The lesson:** the changes that worked first confirmed, in the data, that the model was missing a strong signal. Ideas that re-encoded information already in the pair features added at most a few thousandths. Section 8 asks whether the gains survive a Congress that nothing was tuned on.

## 8. Final results

The table brings together the best model of each kind on fold 117 and on **Congress 118, the locked test**, scored once with every choice frozen (retrained on Congresses up to 117). Validation is Congress 116 for fold 117. For Congress 118 we validate on 117 and retrain on 109-117.

| Task and metric | Model | Val (116) | Test (117) | Locked test (118) |
|---|---|:---:|:---:|:---:|
| **Cosponsor, Recall@20** | Kumo Relational (frozen, ICL), 200-bill sample† | n/a | 0.308 (sponsor history 0.353) | 0.275 (sponsor history 0.307) |
| | Best heuristic: sponsor history (+ current Congress) | 0.288 | 0.307 | 0.297 |
| | Best baseline: HeteroSAGE | 0.374 | 0.393 | 0.387 |
| | **Final model: LightGCN-feat + lineage + prefix training** | **0.417** | **0.455** | **0.448** |
| **Advancement, AUROC** | Kumo Relational (frozen, ICL) | 0.528 | 0.578 | 0.582 |
| | Best heuristic: committee report rate | 0.771 | 0.726 | 0.721 |
| | Gradient-boosted trees | 0.793 | 0.820 | 0.811 |
| | **Best baseline and final model: LightGCN-feat** | **0.804** | **0.825** | **0.815** |

*† Scored on 200 random bills per Congress with the same pools (validation used 50 bills only to choose hops). These bills are easier than average: sponsor history scores 0.353 on the 117 sample against 0.307 on all bills (Section 6.4).*

The findings hold on the Congress nothing was tuned on. On cosponsor prediction, the final model's top 20 holds almost half of a bill's future cosponsors: Recall@20 0.455 on Congress 117 and 0.448 on Congress 118, +0.062 (about 16%, from unrounded scores) over the best baseline on both, and about 51% over the best heuristic on 118. Lineage alone also scores 0.448 on 118, so the gain is lineage's. On advancement, LightGCN-feat stays best (0.815), with gradient-boosted trees close behind (0.811). Kumo Relational stays below the heuristics on both tasks and both Congresses. Full locked-test results for every trained baseline are in the [technical appendix](https://github.com/AlexRivas502/cs224w-bill-cosponsor-prediction/blob/main/TECHNICAL_APPENDIX.md) (Section 8.3).

## 9. Conclusion

We set out to predict, on the day a bill is introduced, whether it will leave committee and who will sign on next, and much of the work went into making that question honest: splitting by Congress, building each graph as of the prediction time, and testing that no input changes when the future is deleted. Four lessons stand out.

- **Strong features come first.** On both tasks, most of the gain over heuristics comes from features a model sees without the graph: the bill's own features for advancement and the pair features for cosponsor prediction.
- **The graph helps when it carries new information.** Better message passing on the same graph added a few thousandths, while a relation the data always had, a bill's earlier versions, added +0.04. Checking that a signal is missing, then testing it cheaply as plain counts, best predicted what would work.
- **Validation needs care at this resolution.** Seed noise is the size of the effects we chased. Requiring gains on two validation Congresses kept a lucky design out. Ten seeds then showed that even prefix training, which passed the rule, kept only +0.001 of its gain on test.
- **A general relational model is a reference, not a shortcut.** Kumo Relational read our tables with no training and, once aligned with our label, cutoffs and validation-chosen settings, scored below a committee heuristic on advancement (0.578 against 0.726) and below sponsor history on cosponsorship on the same 200 bills. Like the small gains from better message passing, its gap says the signal lives in task-specific features and relations. A fair comparison also needed care: our first, misaligned runs overstated it by about 0.09 AUROC.

**Limitations and next steps.** Our results come from one development fold plus the locked test, so running all six rolling folds would firm them up. The GraphGym and rank-map comparisons still use 3 seeds. Kumo Relational is used frozen, and its cosponsor numbers come from 200 bills per Congress because per-pair scoring is slow. Training a relational model on our data with Kumo is left to future work. Advancement likely needs new information rather than new models: committee membership and chairs, leadership roles, and bill text as introduced. Lineage could match on bill text to catch renamed reintroductions, and an extended label (reported *or* passed a chamber) would capture bills passed without a committee report.

## Code

- `CS224W - 01 Data Parsing.ipynb` and `src/data_processing/`: data download (`bulk_bill_download.sh`, `fetch_congress.py`) and the XML-to-Parquet ETL (`parsers.py`). The parsed tables are in `data/parsed/`.
- `CS224W - 02 Data Exploration.ipynb` and `src/exploration/`: the evidence for the split and every exploration chart in `report_figures/`.
- `CS224W - 03 Heuristic & Graph Baselines.ipynb` and `src/baselines/`: every baseline in this report, with saved results in `src/baselines_results/`. The 10-seed baseline runs are in `notebooks/nvidia_local/CS224W - 03 Heuristic & Graph Baselines (local GPU, 10 seeds).ipynb`.
- `CS224W - 04 Kumo Relational (Corrected).ipynb`: the aligned Kumo Relational runs (day-0 tables, leak checks, hop selection on 116, both tasks on 117 and 118).
- `CS224W - 05 Graph Based Improvements.ipynb` and `src/improvements/`: lineage edges (`lineage_memory.py`), prefix training (`prefix_supervision.py`), rank-transformed features, with the 10-seed runs and the locked-test scoring in `notebooks/nvidia_local/CS224W - 05 Graph Based Improvements (local GPU, 10 seeds).ipynb`.

## References

[1] Sotoudeh, S., et al. (2026) A network-based measure of cosponsorship influence on bill passage in the United States House of Representatives. *EPJ Data Science*.
[2] Russo, G., et al. (2023) Helping a friend or supporting a cause? Disentangling active and passive cosponsorship in the U.S. Congress. *ACL 2023*, pp. 2952-2969.
[3] Robinson, J., et al. (2024) RelBench: A benchmark for deep learning on relational databases. *arXiv:2407.20060*.
[4] Hudovernik, V., et al. (2026) KumoRFM-2: Scaling foundation models for relational learning. *arXiv:2604.12596*.
[5] NVIDIA (2026) Kumo Relational model card, version 1.0.0.
[6] Library of Congress. Congress.gov API. https://github.com/LibraryOfCongress/api.congress.gov
[7] U.S. Government Publishing Office. GovInfo bulk data repository. https://www.govinfo.gov/bulkdata
[8] Hamilton, W., Ying, R. & Leskovec, J. (2017) Inductive representation learning on large graphs. *NeurIPS*.
[9] Schlichtkrull, M., et al. (2018) Modeling relational data with graph convolutional networks. *The Semantic Web*, pp. 593-607.
[10] He, X., et al. (2020) LightGCN: Simplifying and powering graph convolution network for recommendation. *SIGIR*.
[11] Fey, M., et al. (2023) Relational deep learning: Graph representation learning on relational databases. *arXiv:2312.04615*.
[12] Ying, R., He, R., Chen, K., Eksombatchai, P., Hamilton, W. & Leskovec, J. (2018) Graph convolutional neural networks for web-scale recommender systems. *KDD*.
[13] Rendle, S., Freudenthaler, C., Gantner, Z. & Schmidt-Thieme, L. (2009) BPR: Bayesian personalized ranking from implicit feedback. *UAI*.
[14] Loshchilov, I. & Hutter, F. (2019) Decoupled weight decay regularization. *ICLR*.
[15] Rong, Y., Huang, W., Xu, T. & Huang, J. (2020) DropEdge: Towards deep graph convolutional networks on node classification. *ICLR*.
[16] Wu, F., Souza, A., Zhang, T., Fifty, C., Yu, T. & Weinberger, K. (2019) Simplifying graph convolutional networks. *ICML*.
[17] Frasca, F., Rossi, E., Eynard, D., Chamberlain, B., Bronstein, M. & Monti, F. (2020) SIGN: Scalable inception graph neural networks. *arXiv:2004.11198*.
[18] Krutz, G. S. (2005) Issues and institutions: "Winnowing" in the U.S. Congress. *American Journal of Political Science*, 49(2), 313-326.
[19] Wilkerson, J., Smith, D. & Stramp, N. (2015) Tracing the flow of policy ideas in legislatures: A text reuse approach. *American Journal of Political Science*, 59(4), 943-956.
[20] Gorishniy, Y., et al. (2024) TabR: Tabular deep learning meets nearest neighbors. *ICLR*.
[21] Shi, Y., et al. (2021) Masked label prediction: Unified message passing model for semi-supervised classification. *IJCAI*.
[22] You, J., Ying, R. & Leskovec, J. (2020) Design space for graph neural networks. *NeurIPS*.
[23] Kothapalli, V., Ranjan, R., Hudovernik, V., Dwivedi, V. P., Hoffart, J., Guestrin, C. & Leskovec, J. (2026) PluRel: Synthetic data unlocks scaling laws for relational foundation models. *ICML*. arXiv:2602.04029.
[24] You, J., Ying, R., Ren, X., Hamilton, W. & Leskovec, J. (2018) GraphRNN: Generating realistic graphs with deep auto-regressive models. *ICML*.
[25] Kempe, D., Kleinberg, J. & Tardos, E. (2003) Maximizing the spread of influence through a social network. *KDD*.
[26] Ivanov, S. & Prokhorenkova, L. (2021) Boost then convolve: Gradient boosting meets graph neural networks. *ICLR*.
[27] Lee, C., Zame, W., Yoon, J. & van der Schaar, M. (2018) DeepHit: A deep learning approach to survival analysis with competing risks. *AAAI*.
[28] You, J., Du, T. & Leskovec, J. (2022) ROLAND: Graph learning framework for dynamic graphs. *KDD*.
