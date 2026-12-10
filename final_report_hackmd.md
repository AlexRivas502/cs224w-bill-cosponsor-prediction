# Predicting Bill Advancement and Cosponsorship with Graph Deep Learning on Congress.gov Data

Final Report · Stanford University CS224W - Machine Learning with Graphs, Fall 2026
Andrew Lawlor (`adlawlor@stanford.edu`) · Alex Rivas (`alex502@stanford.edu`)

> **Abstract.** Which bills will move, and who will sign on next? We turn 20 years of U.S. Congress records (Congresses 108-118: about 154,000 bills and 1.9 million cosponsorships from Congress.gov) into a leak-free temporal graph and study two tasks on it: predicting whether a bill is reported out of committee within 180 days, and ranking which legislators will cosponsor a new bill. We split by whole Congresses and build each graph as of the prediction time, so no model sees the future. We compare domain heuristics, tabular models, three GNNs (HeteroSAGE, R-GCN and LightGCN-feat) and Kumo Relational, a pretrained relational foundation model used frozen through in-context learning.
>
> On cosponsor prediction, the GNNs beat the best heuristic by about 28% (Recall@20 of 0.393 against 0.307 on test Congress 117), though most of the gain comes from leak-free pair features rather than message passing. So we went looking for what the graph was missing. Many bills are reintroductions of earlier bills, and nothing in the graph connected them. A new relation linking each bill to its earlier versions, plus training on every prefix of a bill's cosponsor sequence, lifted Recall@20 from 0.393 to 0.459 (+0.066, about 17%). On bill advancement, gradient-boosted trees on the bill's own features (AUROC 0.820) match the best GNN (LightGCN-feat, 0.825), and none of our improvements beat it. Kumo Relational, with no task-specific training, trails the trained models on advancement (on a development version of the label, with our label still to come) and roughly matches a prior-cosponsorship heuristic on cosponsorship, but only once the legislator-sponsor relationship is supplied explicitly. Its ablations confirm that committee information drives advancement and prior collaboration drives cosponsorship, and expose evaluation pitfalls, including out-of-range features that reverse predictions and tied scores that inflate Recall@k. Every choice for our trained models was made on validation Congresses only, and Congress 118 stays locked for one final scoring.

---

## 1. Why this problem

Legislative staff, advocacy groups and government-affairs platforms (Quorum, FiscalNote, GovTrack) ask two questions every day: *which bills are going to move?* and *whom should we ask for support next?* Both answers are relational. In our data, 76.6% of cosponsorships are same-party, and 54.7% come from a legislator who had already backed the same sponsor earlier in that Congress (Section 6.2). Earlier work has used cosponsorship networks to explain which bills pass [1] and to tell different kinds of cosponsorship apart [2]. That makes Congress a natural, public, timestamped graph benchmark in the spirit of RelBench [3].

We attacked the problem in two ways, and this report follows both. First, we built a leak-free graph and trained GNNs for each task, starting from strong heuristics and a no-graph control, and then looked for what the graph was not telling the models. Second, we evaluated Kumo Relational [4, 5], a foundation model pretrained on many relational databases. It reads our tables directly and predicts from labeled examples given at prediction time, with no training on our data. Putting the two side by side shows how far a general-purpose relational model gets on its own, and what task-specific training and features add.

## 2. Data

### Sources

All data comes from the Congress.gov API [6]: legislators, committees, and every bill with its sponsor, cosponsors (and the date each signed on), committee referrals and actions. For the bill records we used the API's bulk-download equivalent, the BILLSTATUS files published on GovInfo [7]. Figure 1 shows the resulting tables. Congresses 116 to 118 are the largest, with 14,340 to 16,565 law-capable bills each.

![Figure 1](https://hackmd.io/_uploads/SJlvuvOeXx.png)


*Figure 1: Relational schema for Congresses 108-118 (row counts per table, arrows point from foreign key to primary key).*

### What we used, and how we cleaned it

| Step | What we did | Why |
|---|---|---|
| Time range | Congresses 108-118 (2003-2024). 119 excluded | 119 is still in session, so its outcomes are unknown |
| Bills | Law-capable types only: HR, S, HJRES, SJRES (128,791 bills) | Simple and concurrent resolutions cannot become law |
| Parsing | Converted the API data from XML into Parquet tables (173,437 XML files) | Columnar tables, partitioned by Congress, are fast to load and join |
| Cosponsorships | 1,771 withdrawn cosponsorships removed (1.92M remain) | A withdrawn signature is not support |
| Point-in-time facts | Describe each legislator as they were *during that Congress* (their party and chamber then, not today). Only members actually in office on the prediction date count as possible cosponsors | Legislators switch parties, change chambers and leave office. Using today's values would leak information from the future |
| Censoring | Drop bills whose label window runs past the end of their Congress (Figure 3) | Bills die at adjournment, so their outcome can never be observed |
| Leaky fields | For the bills we predict on, never use legislative subjects, CRS summaries, later text versions, final counts (e.g. total cosponsors) or, for advancement, the policy area | These are written or updated *after* introduction and encode the outcome. History bills from earlier Congresses are finished, so their outcomes are known facts (Section 4.1) |

## 3. Evaluation protocol (shared by both tasks)

Both tasks predict at the moment a bill is introduced (prediction time *t0* = 0), using only information dated on or before that moment. Two design choices make this honest: a temporal split, and graphs built as of the prediction time.

### A temporal split by Congress

Before choosing a split, we checked how often a random split would put the future into training. For 40% of evaluation bills, a twin introduced later (20% in the same Congress, 25% in a later one) would sit in the training set. Splitting by Congress drops this to 0% and keeps only the legitimate case, an earlier reintroduction (34% of bills in fold 117).

![Figure 2](https://hackmd.io/_uploads/Byh__wugme.png)


*Figure 2: Share of evaluation bills with a related or identically titled bill in the training portion, random split versus split by Congress.*

A within-Congress split, as in Russo et al. [2], fails for a different reason. Bills introduced late in a session never get an observable outcome. Of the last 20% of introductions (month 17 onward), 67% are censored for the 180-day advancement label, and 81% in Congresses 116 to 118. Overall we drop 14% of bills for advancement and 2% for cosponsor prediction.

![Figure 3](https://hackmd.io/_uploads/S1Yt_Ddxmg.png)


*Figure 3: Law-capable bills by month of introduction, colored by whether their 30-day and 180-day label windows end before the Congress does.*

So we split by whole Congresses, in time order. Each row of Figure 4 is one fold. Fold *c* is an honest forecast of Congress *c* that uses only earlier Congresses:
- Train on Congresses up to *c*-2.
- Tune hyperparameters and pick the stopping epoch on Congress *c*-1 (validation).
- Retrain on everything up to *c*-1 with those settings, and score Congress *c* (test) once.

Each Congress's graph is built from the bills of the three Congresses before it, so Congress 108, the first in our data, would have an empty history. We use its bills only as history for 109 to 111, never as training examples.

**The main fold and a second validation Congress.** All results use fold 117: train on 109-115, validate on 116, retrain on 109-116, test on 117. It is the last of six development folds (112-117), so the full protocol means running the same code on the other five. To adopt an improvement, we also require it to work on a second validation Congress (train on 109-114, validate on 115, Section 7.3).

**The locked test (Congress 118).** Congress 118, the most recent completed Congress, is never used to tune or choose anything. It is scored once, at the very end, with the final models frozen (Section 8.3), which protects the final number from the many small choices we made on fold 117.

Kumo Relational follows the same protocol where it applies: it is scored on the same test Congress, with inputs cut at each bill's introduction (Section 5.4 notes one table we are still fixing), and its labeled context comes from the two Congresses before the test Congress (115 and 116 for test 117, 116 and 117 for the locked test).

![Figure 4](https://hackmd.io/_uploads/SyK5dDOlQe.png)


*Figure 4: Rolling-origin evaluation folds.*

### Graphs built as of the prediction time

Message passing over the full graph would let a bill "see" cosponsorships that happen after its prediction time, so for every target Congress *k* we build one graph (Figure 5):

- History part: legislators, committees and the bills of the three previous Congresses, with edges in both directions.
- Target part: each new bill of Congress *k* is attached only through incoming edges dated on or before its cutoff (its sponsor, its cosponsors so far, and its committee referrals). No edge leaves a target bill, so target bills cannot see each other or the future.
- Current-Congress signal: for cosponsor prediction, what happened earlier in the same Congress (for example, how often a candidate has backed this sponsor this session) enters as leak-free pair features, computed exactly up to each bill's cutoff day.

Automated tests delete every event after a cutoff and confirm that no input changes, and a deliberately leaky feature is caught by the same test. Every trained model in this report also passes a perturbation test: moving all post-cutoff events far into the future leaves its scores bit-identical.

![Figure 5](https://hackmd.io/_uploads/BJho_Dde7x.png)


*Figure 5: Leak-free graph for target Congress k. History edges run both ways, target bills only receive edges dated on or before their cutoff, and labels are never edges.*

## 4. Models and training

### 4.1 What the models see

All numeric features are standardized with statistics fitted only on the training Congresses.

| Node | Features | Why |
|---|---|---|
| Legislator (21) | Party, chamber, delegate, in office, in the majority, new member, tenure, and sponsoring and cosponsoring rates over the three previous Congresses | The member *as of that Congress*. No ID, so new members can be scored (Section 6.2) |
| History bill (82) | Bill type and chamber, sponsor in the majority, final number of cosponsors, cross-party share, whether it advanced, and a 64-dim title embedding | Finished before the target Congress starts, so outcomes are known facts, not leaks |
| Target bill (88) | Chamber, day of the Congress, session, the sponsor's majority status, tenure, report rate and activity, the day-0 cosponsors (count, cross-party and majority shares), the referred committees and their report rates, the title embedding | What a staffer knows on the day a bill is introduced |
| Committee (4) | Chamber, an "unknown" flag, referrals per Congress, historical report rate | Its track record as gatekeeper |

The title embedding uses the official title *as introduced* (titles can change as a bill advances): TF-IDF over words and word pairs, then a 64-dimensional truncated SVD, both fitted on the training Congresses only. It replaces the text encoders of Russo et al. [2], which need full bill text and speeches.

Some of the strongest cosponsor signals belong to a *pair* (this bill, this legislator), which a model that embeds the two separately struggles to recover. So the cosponsor head also reads 22 pair features, computed only from events dated on or before the bill's cutoff. Fifteen come from the three previous Congresses: how often the candidate backed this sponsor and the reverse, popularity, 1- and 2-hop random-walk proximity, co-support with the day-0 cosponsors, same caucus or state, and a few flags. Seven repeat the main ones for the current Congress up to the cutoff day.

### 4.2 Three GNN encoders and a no-graph control

All three GNNs turn each node's features into an embedding by mixing in information from its neighbours, two hops deep. They differ in *how* they mix (some figures label them G1, G2 and G3):

- HeteroSAGE (G1, GraphSAGE [8] applied per relation): each node averages its neighbours separately for each kind of edge (sponsor, cosponsor, referral, and so on) and combines the results with its own features. It works from features rather than IDs, so it handles nodes never seen in training.
- R-GCN (G2) [9]: each kind of edge gets its own learned transformation. To keep the model small, the 11 edge types share 4 basis matrices and each type learns how to mix them.
- LightGCN-feat (G3) [10]: no learning inside the propagation. Node features are spread along the graph with a fixed normalized average, and an MLP learns from the result. It tests whether *learned* message passing is needed at all.

We also train PairMLP: the same model with message passing switched off, so comparing against it isolates what message passing adds. We did not use GIN, whose extra expressive power matters for telling graph structures apart, not for feature-rich node and link prediction, or HGT, which has far more parameters than about seven training graphs can support.

All models share the same input encoders and output heads (Figure 6).

![Figure 6](https://hackmd.io/_uploads/ryunODOg7l.png)


*Figure 6: Shared pipeline. One encoder per model, a node head for bill advancement and a link head (two-tower dot product plus a pair-feature MLP) for cosponsor prediction.*

### 4.3 A different approach: Kumo Relational

Most models in this report learn by training: their weights are adjusted over many passes through labeled bills from earlier Congresses. Kumo Relational [4, 5] works differently. It is a foundation model pretrained once, on many relational databases, to recognize patterns that link rows across tables, in the relational deep learning setting [11]. It is not trained on our data and does not use our encoders, heads or training recipe. To apply it to a new task, we do not train it at all. Instead, at prediction time we hand it a set of labeled examples, the *context*, alongside the rows we want it to score, and it conditions its prediction on them. This is the same idea as giving a large language model a few worked examples in its prompt before asking a new question, applied to a database instead of text. The model's weights never change. Only its inputs do.

Figure 7 shows how this works for bill advancement. (1) The context is a set of bills from earlier Congresses whose outcomes are known. Each is labeled as advanced or stalled, and each comes with its own related rows (sponsor, cosponsors, committee referrals and actions). (2) For each test bill, whose outcome is unknown, the model reads its relational neighborhood in our database. At one hop this is the bill's own sponsor, cosponsorships, committee referrals and day-0 actions. At two hops it also reaches the sponsor's earlier bills, the cosponsors' other bills and the committee's past bills. The setting `num_hops` controls how far out the model reads, and, as for every model in this report, only rows dated on or before the bill's introduction are visible. (3) The frozen model compares the test bill and its neighborhood with the labeled context and outputs a probability that the bill advances. Scoring every test bill this way produces a ranked watch list, evaluated with the same metrics as the trained models.

![Figure 7](https://hackmd.io/_uploads/ByqoKrOlmx.png)


*Figure 7: How Kumo Relational predicts bill advancement with in-context learning. Labeled context bills (1) and the test bill's relational neighborhood up to `num_hops` (2) are given to the frozen, pretrained model (3), which scores the test bill. Changing the context changes the prediction, but the weights never change. The score shown is illustrative, not a real prediction.*

This design has practical consequences that shape our experiments. Because the prediction depends on the context, the choice of context matters. Its size, which Congresses it comes from and which bills are sampled all change the scores, so we report results averaged over several context samples. And because nothing is trained, Kumo Relational is quick to apply to a new question, but it cannot specialize to our data the way a trained model can. It therefore serves as a reference point: how far a general-purpose relational model gets on Congress.gov data without any task-specific training. For cosponsor prediction, we frame each (legislator, bill) candidate as a row and supply pair features like the ones our models use. In the tables we call it "Kumo Relational (frozen, ICL)".

We tuned Kumo's few settings (hops, context size, which tables to include) on Congress 117 itself, so its Congress 117 numbers are, if anything, optimistic. Congress 118 is its clean test.

### 4.4 Shared training recipe

All our trained models use the same input encoders, heads, losses and training loop. Kumo Relational is not trained, so this recipe does not apply to it.

| Setting | Value | Where it came from |
|---|---|---|
| Input encoder | One Linear layer per node type, then LayerNorm and ReLU, to d = 128. Legislators also get an 8-dim state embedding and committees a 16-dim committee embedding. No per-node ID vectors | Type-specific pre-processing (heterogeneous-graph lecture). Features instead of IDs, as in GraphSAGE [8] and PinSAGE [12], so new nodes can be scored |
| Cosponsor head | Score = dot(q_b, k_l) / 8 + g(pair features). q_b = MLP([bill, sponsor], 256 to 128 to 64), k_l = Linear(128 to 64), g = MLP(22 to 32 to 1) | Two-tower scoring (recommender-systems lecture) scores the whole pool in one matrix product. Sponsor conditioning from Russo et al. [2] |
| Advancement head | MLP([bill, sponsor, bill features], 344 to 128 to 1) | Standard node-classification head |
| Cosponsor loss | Multi-positive listwise softmax over each bill's full eligible pool (about 100 senators, or about 440 House members and delegates), other positives left out of each denominator, averaged per bill | BPR's per-query idea [13] applied to every negative, so no negative sampling. The pool already holds hard negatives (same party, same state). BPR itself was 0.003 to 0.005 worse |
| Advancement loss | Binary cross-entropy, no class weights | AUROC and AP only depend on the ranking, so reweighting would not change them |
| Optimizer | AdamW [14], betas (0.9, 0.999), weight decay 1e-4 (none on biases, LayerNorm or embeddings), gradient clipping at norm 1.0 | AdamW as in Russo et al. [2]. Weight decay 1e-3 and 1e-2 were equal or worse in our search |
| Schedule | 5% linear warmup, then cosine decay to 0.1 x lr | Picked in advance |
| Epochs and early stopping | Cosponsor: up to 20 epochs, patience 4. Advancement: up to 30, patience 6. We stop on a 3-epoch moving average of validation Recall@20 or AUROC | One-epoch Recall@20 swung by more than our 0.005 tolerance |
| Refit | Retrain from scratch on 109-116, stop at the best validation epoch, score 117 once | Section 3 |
| Seeds | Baselines: 10 seeds (0 to 9), mean and sd reported. Improvements: 3 seeds (0, 1, 2) <!-- update: 10-seed improvements --> | With 3 seeds, the defaults already differed by up to 0.006 |
| Confidence intervals | 95% bootstrap, clustered by sponsor | A sponsor's bills are not independent, so we resample sponsors, not bills |
| Message passing | Full batch, one graph per Congress, no neighbour sampling | Each graph is small (about 0.1 s per layer) |

A single-seed run of the whole baseline notebook takes about 12 minutes on a laptop CPU.

### 4.5 How we chose the hyperparameters

We kept one rule throughout: validation decides, test is only reported.

**A-priori defaults.** We set every default from the lectures, the papers we build on [2, 8, 9, 10] and the structure of the data, *before* we saw any score: two layers, because we need legislator to bill to legislator, and both [2] and [9] use two. Mean aggregation, so a prolific cosponsor with 1,000 history edges stays on the same scale as a freshman with 10. LayerNorm, because degree statistics differ between Congress graphs. Learning rate 3e-3, between the 1e-4 of [2] and the 1e-2 of [9].

**One-factor-at-a-time search.** We then varied one setting at a time around the defaults (about 85 runs, validation only): learning rate, width, depth, dropout, DropEdge, R-GCN bases, history window, loss, batch size and recency weighting. Cosponsor prediction was validated on Congress 116. Advancement used the mean AUROC over validation Congresses 114, 115 and 116 (each fit on the Congresses before it), a steadier signal than one Congress. A change was adopted only if it beat the default by more than 0.005 Recall@20 or 0.01 AUROC, about two seed standard deviations.

**The validation surface was flat.** The seeds of the defaults already differed by 0.001 to 0.006, and no single setting gained more than that. Only one change was adopted: dropout 0.5 for LightGCN-feat on advancement. Its gain (+0.004 AUROC) was below the tolerance, but it was better in all 6 seed-by-Congress checks, and we let in a replicated, consistent gain like that under an extra rule. So almost every setting below is the a-priori default. Section 7.3 checks whether this flat surface was real.

### 4.6 Model configurations

| Setting | HeteroSAGE (G1) | R-GCN (G2) | LightGCN-feat (G3) | PairMLP |
|---|---|---|---|---|
| Message passing | 2 x HeteroConv, one SAGEConv per relation (11), summed per node type | 2 R-GCN layers over the same 11 relations, 4 shared bases | No learned weights: P_j = Â^j X with Â = D^-1/2 A D^-1/2 on the history graph, K = 2 hops | None |
| Aggregation | Mean, plus a separate root weight | Mean per relation, plus a self-connection W_0 | Fixed symmetric normalization, hop blocks concatenated (each with its own LayerNorm) | n/a |
| After aggregation | h = LayerNorm(h + Dropout(ReLU(conv(h)))) per node type | Same as G1 | z = LayerNorm(h0 + MLP([h0, P_1, P_2])), MLP 256 to 128 | Input encoder straight into the heads |
| Hidden size | 128 | 128 | 128 | 128 |
| Dropout | 0.2 | 0.2 | 0.2 cosponsor, 0.5 advancement | 0.2 |
| DropEdge (history edges, training only) | 0.1 | 0.2 | None | None |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 3e-3 |
| Batch | One Congress graph plus 1,024 (cosponsor) or 2,048 (advancement) of its bills | Same as G1 | 256 or 1,024 bills, mixed across Congresses | Same as G1 |
| Recency weighting | None | None | Half-life 3 Congresses | None |
| Parameters (cosponsor / advancement) | 685,914 / 685,690 | 290,866 / 290,642 | 462,692 / 462,468 | 125,146 / 124,922 |

**HeteroSAGE.** We started from GraphSAGE [8] and changed only what our graph needed: one convolution per relation (heterogeneous-graph lecture), full-batch passes with a residual and LayerNorm instead of neighbour sampling and L2 normalization, and DropEdge [15] on history edges. In the search, width 64 or 256 and DropEdge 0 or 0.2 were equal within noise, while lr 1e-3, a 2-Congress history, BPR and dropout 0.3 were worse.

**R-GCN.** We kept the model of Schlichtkrull et al. [9] as is (per-relation mean, self-connection, basis decomposition so rare relations borrow strength from frequent ones, two layers, and DropEdge 0.2 from their 0.2 to 0.4 edge dropout). We only added HeteroSAGE's residual and LayerNorm and our shared heads. The closest call in the search was 8 bases on advancement (+0.005 AUROC, below the tolerance).

**LightGCN-feat.** We kept LightGCN's weight-free propagation [10] but propagated features instead of ID embeddings, as in SGC [16], so the model stays inductive. Following SIGN [17], we concatenate the hops instead of averaging them, since on a bipartite graph each hop lands on a different node type. Target bills average the diffused blocks of their sponsor, day-0 cosponsors and committees. Propagation runs once, before training, so batches can mix Congresses and recency weighting becomes meaningful. We set lr 1e-3 a priori because of the wider MLP inputs, and a grid over 3e-4, 1e-3 and 3e-3 confirmed it. Dropout 0.5 on advancement is the one adopted change (a re-check after a later code fix found only +0.001, and we kept it).

**PairMLP.** HeteroSAGE with zero message-passing layers, not tuned separately.

## 5. Bill advancement

### 5.1 Task and metrics

**Question (node classification):** Will a law-capable bill be reported out of committee within 180 days of introduction? Most bills never get that far: only 5.6% of the 110,802 uncensored bills do, and 2.8% in our test Congress (117).

**Metrics: AUROC (headline), average precision (AP), and Recall@20, @100 and @500.**
- Accuracy is useless here: predicting "no" for every bill is 97% accurate.
- AUROC is the probability that a random advancing bill is scored above a random stalled one. It needs no threshold and does not depend on the base rate, so it is the fairest number across Congresses. Random = 0.5.
- AP focuses on the top of the ranking. Random AP equals the positive rate (0.028).
- Recall@k ranks every test bill in one list and asks what share of all advancing bills lands in the top *k*, as in "which 100 bills should we watch this Congress?". With 364 advancing bills in Congress 117, the maximum is 0.055 at k = 20 and 0.275 at k = 100.

The base rate moves a lot between Congresses: 8.7% in Congress 115, 4.1% in validation Congress 116, 2.8% in test Congress 117 and 4.4% in Congress 118. This is why AUROC is our headline metric, and why we read AP against each Congress's own positive rate.

![Figure 8](https://hackmd.io/_uploads/SktTOPOlXx.png)


*Figure 8: Share of uncensored law-capable bills reported out of committee within 180 days, by Congress and chamber (95% intervals).*

### 5.2 Baselines and why they fit this task

Committees are the gatekeepers, and the committee a bill lands in sets its odds. In the training Congresses, the report rate by first committee runs from 0.3% (Senate Agriculture, Nutrition, and Forestry) and 0.5% (Senate Finance) up to 23.5% (House Science, Space, and Technology), against 6.3% overall. That made the committee report rate our first heuristic, and each committee's historical rate a feature for every learned model.

![Figure 9](https://hackmd.io/_uploads/ryvROvdeme.png)


*Figure 9: Share of bills reported within 180 days by first committee of referral (training Congresses 109-115, committees with 300+ bills).*

| Model | Why it is a sensible baseline for advancement |
|---|---|
| Prior (random) | The floor: what AUROC and AP look like with no information |
| Committee report rate | A bill only advances if its committee reports it. A committee's historical report rate is the obvious domain heuristic |
| Logistic regression, gradient-boosted trees (bill features) | Advancement is a property of a single bill (sponsor, majority status, committees, original cosponsors). A strong tabular model on those 88 features shows how much signal exists without any graph. Gradient-boosted trees (300 iterations, lr 0.05, 31 leaves, early stopping) are the standard baseline in relational benchmarks [3] |
| PairMLP | The neural model without message passing, so any GNN gain over it comes from the graph |
| HeteroSAGE | Pulls in the sponsor's and committees' track records by averaging over the bill's neighbours, and stays inductive for new sponsors |
| R-GCN | "Sponsored by" and "referred to" carry very different meaning for advancement. R-GCN learns a separate transformation per edge type |
| LightGCN-feat | Smooths the sponsors' and committees' history signals over the graph cheaply, to test whether a learned propagation is needed |
| Kumo Relational (frozen, ICL) | Predicts each bill's outcome from labeled example bills supplied in context (Section 4.3) |

### 5.3 Results

Test Congress 117 has 12,953 bills, 2.8% positive. Learned models show the mean over 10 seeds (seed sd 0.004 to 0.009 on test). Brackets are 95% bootstrap CIs.

| Model | Validation AUROC (116) | Test AUROC (117) | Test AP |
|---|---|---|---|
| Prior (random) | 0.500 | 0.500 | 0.028 |
| Committee report rate (heuristic) | 0.771 | 0.726 [0.688, 0.761] | 0.079 |
| Logistic regression (bill features) | 0.768 | 0.794 [0.761, 0.823] | 0.130 |
| Gradient-boosted trees (bill features) | 0.793 | 0.820 [0.791, 0.846] | 0.153 |
| PairMLP (no message passing) | 0.790 | 0.799 [0.766, 0.829] | 0.135 |
| HeteroSAGE | 0.800 | 0.805 [0.770, 0.833] | 0.149 |
| R-GCN | 0.799 | 0.806 [0.772, 0.835] | 0.150 |
| **LightGCN-feat** | **0.804** | **0.825** [0.796, 0.851] | **0.165** |
| Kumo Relational (frozen, ICL), our label | n/a | *to be added* | *to be added* |

Kumo's development runs used a different label, so we keep those numbers in Section 5.4 and out of this table.

**Recall@k on test Congress 117** (mean over 10 seeds, 364 advancing bills, random = k/12,953):

| Model | Recall@20 | Recall@100 | Recall@500 |
|---|---|---|---|
| Prior (random) | 0.002 | 0.008 | 0.039 |
| Committee report rate (heuristic) | 0.006 | 0.045 | 0.194 |
| Logistic regression (bill features) | 0.017 | 0.082 | 0.247 |
| Gradient-boosted trees (bill features) | 0.015 | 0.085 | 0.281 |
| PairMLP (no message passing) | 0.017 | 0.078 | 0.251 |
| HeteroSAGE | **0.020** | 0.082 | 0.273 |
| R-GCN | 0.019 | 0.085 | 0.278 |
| **LightGCN-feat** | 0.019 | **0.095** | **0.300** |
| Kumo Relational (frozen, ICL), our label | *to be added* | *to be added* | *to be added* |
| *Maximum possible* | *0.055* | *0.275* | *1.000* |

In plain numbers, LightGCN-feat's top 100 bills contain about 34 of the 364 that advance (a third of its shortlist), against 3 at random and 16 for the committee report rate. The gaps between the learned models, at every k, are inside the CIs (about ±0.03 at k = 100 and ±0.06 at k = 500).

**What this shows.** The learned models beat the heuristics by a wide margin (+0.07 to +0.10 AUROC over the committee report rate). But most of the signal sits in the bill's own features: who sponsors it, which committees it goes to, and how many original cosponsors it has. Gradient-boosted trees on those features alone reach 0.820. HeteroSAGE and R-GCN stay about 0.015 below them, and LightGCN-feat only ties them (+0.005, within noise). For this task, a tabular model is the bar the graph has to clear.

**A note on seeds.** In our first 3-seed run, R-GCN was ahead on validation (0.804 against 0.801), so it served as the reference while we developed the improvements. With 10 seeds LightGCN-feat is best on validation too, and since the three GNNs sit within 0.005 of each other (about one seed sd), the flip is noise.

### 5.4 Kumo Relational: setup and ablations

Kumo's natural counterpart here is gradient-boosted trees: both see the bill's tables without task-specific graph training. The question is how close a pretrained model gets with a couple of thousand labeled bills in context, against seven Congresses of training data for our models.

**Setup for the run on our label.**

- Label: reported out of committee within 180 days of introduction (our label, Section 5.1).
- Population: HR, S, HJRES and SJRES bills. Censored bills dropped, leaving 12,953 test bills in Congress 117.
- Context: 2,000 labeled bills, class-balanced (1,000 advancing, 1,000 not), sampled from Congresses 115 and 116.
- Inputs: the bill, sponsor and cosponsor, committee referral and action tables. Actions and cosponsorships are cut at the bill's introduction. In the development runs below, committee referrals were not yet cut by date, so a few bills carried committees they only received later. We are fixing this for the run on our label.
- Context samples: 5. We report the mean and a 95% interval.

**Result.** *Kumo Relational on our label: to be added (AUROC with 95% interval, AP, Recall@20, @100 and @500).* <!-- Andrew placeholder: Kumo results on the report's label: AUROC [mean] [CI], AP [mean], Recall@20/100/500. Kumo Relational [falls between / trails] the committee report rate and the trained models. -->

**Ablations.** We ran the ablations below during development on Congress 117, with a development version of the label that counts a bill as positive when any action within 180 days mentions "reported" (1,033 positives, base rate 7.97%, random AP 0.080, against 364 positives under our label). The extra positives are mostly "ordered to be reported" markup votes. These runs compare Kumo settings with each other, not Kumo with the trained models.

*Hop depth* (1,000-bill context, 5 context samples). One, two and three hops gave AUROC 0.627, 0.619 and 0.661, with overlapping intervals (for example [0.592, 0.646] at 2 hops and [0.611, 0.711] at 3). Two hops was the most stable across context samples, so we kept it.

*Context size* (2 hops, single context sample). Going from 250 to 2,000 balanced bills raised AP from 0.106 to 0.284, while AUROC moved without a trend (0.591 to 0.661). More labeled examples mainly sharpen the top of the ranking, and they are cheap: going from 100 to 2,000 bills added about 4.5 seconds and 340 MB of GPU memory. We kept 2,000.

*Table inclusion* (2 hops, 2,000-bill context, single context sample):

| Tables | AUROC | AP |
|---|:---:|:---:|
| Bill only | 0.536 | 0.091 |
| + sponsors and cosponsors | 0.521 | 0.083 |
| + sponsors, cosponsors and actions | 0.533 | 0.102 |
| + sponsors, cosponsors and committees | 0.636 | 0.128 |
| All tables | 0.698 | 0.320 |

Bill attributes and legislator links alone give chance-level performance. Committee referrals are the most valuable single table, and committees together with day-0 actions are far better than either alone. This mirrors Figure 9 and Section 5.3: committee information is central to advancement. (Part of the committee table's value may come from the late referrals mentioned in the setup.) With 5 context samples, the full configuration averaged AUROC 0.671 ± 0.023 (a t-interval over the 5 context samples) and AP 0.271, against a random AP of 0.080. That is below the committee report rate on our label (0.726), although on a different label.

We also tried what the notebook called a fine-tuned Kumo, fit on Congresses 108-114. On a closer look, `fit()` only caches in-context examples, no optimizer exists, and none of the model's 835 weight tensors changed. So it was ICL with a larger, unbalanced context, not training, and we do not report it as fine-tuning.

## 6. Cosponsor prediction

### 6.1 Task and metrics

**Question (temporal link prediction):** given a new bill, rank every legislator who could still sign on (same chamber, in office, not the sponsor, not already a cosponsor) by how likely they are to cosponsor within the next 30 days.

We picked the prediction time and window from how support arrives. 41.6% of cosponsorships are original cosponsors on day 0, which we give the model as input. 62.0% are in by day 30 and 87.2% by day 180. So we predict at introduction who joins in days 1 to 30, the month in which most of the remaining early support arrives.

![Figure 10](https://hackmd.io/_uploads/S1_JKPuxXl.png)


*Figure 10: Cumulative share of cosponsorships by days since introduction, Congresses 108-118 (original cosponsors count as day 0).*

**Metric: Recall@20 (headline), plus Recall@10 and NDCG@20.**
- Recall@20 is the share of a bill's true new cosponsors in the model's top 20, a realistic shortlist for staff deciding whom to contact.
- It treats bills equally: a bill with 1 new cosponsor counts as much as one with 30. The top 10% of bills hold 63% of all cosponsorships, so precision would be dominated by popular bills.
- We rank the full pool (about 440 House members and delegates, or about 100 senators), never a sampled subset.
- NDCG@20 also rewards putting the true cosponsors near the top.

### 6.2 Baselines and why they fit this task

Two patterns hold in every Congress. 76.6% of cosponsorships are same-party (from 69.7% in Congress 108 to 82.6% in Congress 117), and 54.7% come from someone who already backed the same sponsor earlier in that Congress. These gave us our heuristics: party plus popularity, sponsor history, and their "+ current Congress" versions.

![Figure 11](https://hackmd.io/_uploads/B1NxKwOgQe.png)


*Figure 11: Share of cosponsorships where the cosponsor shares the sponsor's party, and where they already backed this sponsor earlier in the Congress.*

| Model | Why it is a sensible baseline for cosponsor prediction |
|---|---|
| Party + popularity | Most cosponsorships are same-party, and some legislators simply cosponsor far more than others (the middle 80% sign 139 to 552 per Congress) |
| Sponsor history | The strongest single signal: backing the same sponsor again |
| 2-hop random walk | "Friends of friends": legislators who cosponsor alongside the sponsor's usual supporters are likely next |
| Learned embeddings (SVD) | Classic collaborative filtering from recommender systems: legislator-bill matrix factorization. It cannot score legislators it never saw |
| "+ current Congress" variants | The same heuristics, also counting what happened earlier in the same session, up to the bill's cutoff |
| PairMLP | Learns how to combine the leak-free pair features with legislator features, without message passing |
| HeteroSAGE | Inductive: builds legislators from features and neighbours, so it can rank new legislators |
| R-GCN | Sponsoring, cosponsoring and committee referral are different relationships. R-GCN weighs each separately |
| LightGCN-feat | Comes from recommender systems, where users and items form a bipartite graph, just like legislators and bills |
| Kumo Relational (frozen, ICL) | The frozen foundation model of Section 4.3. Each (legislator, bill) candidate is a row with three pair features, scored against a context of labeled candidate pairs |

Every Congress brings 9.5% to 19.3% legislators who have never appeared in our data. In test Congress 117 they are 13.9% of members and make 11.5% of cosponsorships. This is why we build legislators from features rather than ID embeddings, and why SVD, which cannot score unseen legislators, is only a reference point.

![Figure 12](https://hackmd.io/_uploads/HkmbtDOg7g.png)


*Figure 12: Share of active legislators who are new to the data, and share of their Congress's cosponsorships they make.*

### 6.3 Results

Prediction at introduction (*t0* = 0). Test Congress 117 has 5,101 bills with at least one new cosponsor. Learned models show the mean over 10 seeds (seed sd 0.002 to 0.005).

| Model | Val Recall@20 (116) | Test Recall@20 (117) | Test Recall@10 | Test NDCG@20 |
|---|---|---|---|---|
| Party + popularity | 0.204 | 0.191 | 0.113 | 0.115 |
| Sponsor history (earlier Congresses only) | 0.254 | 0.262 | 0.173 | 0.166 |
| Learned embeddings (SVD) | 0.276 | 0.283 | 0.191 | 0.182 |
| Sponsor history (+ current Congress) | 0.288 | 0.307 | 0.204 | 0.193 |
| 2-hop random walk (+ current Congress) | 0.286 | 0.308 | 0.199 | 0.192 |
| PairMLP (no message passing) | 0.366 | 0.386 | 0.249 | 0.241 |
| **HeteroSAGE** | **0.374** | 0.393 | 0.255 | 0.244 |
| R-GCN | 0.370 | 0.392 | 0.255 | 0.244 |
| LightGCN-feat | 0.372 | **0.397** | **0.262** | **0.249** |
| *On a 50-bill subset of Congress 117, Kumo's own task:* | | | | |
| Prior cosponsorships of the sponsor's bills (Kumo notebook version)† | n/a | 0.297 | 0.187 | 0.196 |
| Kumo Relational (frozen, ICL)† | n/a | 0.254 | 0.148 | 0.154 |

† 50-bill random subset of Congress 117, with Kumo's own label, candidate pool and heuristic (Section 6.4). Not directly comparable with the rows above.

**What this shows.**
- Every GNN beats the best heuristic (chosen on validation) by about 0.09 Recall@20 (+0.085 to +0.090), roughly 28% better. In practice, the model's top 20 contains about 40% of a bill's future cosponsors, against 31% for the best heuristic.
- Most of the gain is already in PairMLP. It comes from learning to combine leak-free pair features with point-in-time legislator features.
- Message passing adds little so far. The GNNs are +0.004 to +0.007 above PairMLP on validation and +0.006 to +0.012 on test. LightGCN-feat has the largest test gap, but HeteroSAGE is first on validation, and the three GNNs cannot be ranked against each other.
- New legislators (12.7% of the 30-day test positives come from legislators with no earlier cosponsorship in our data) are found in the top 20 22% to 24% of the time by the learned models in our 3-seed run, against 5% for the heuristics. Building legislators from features is what makes this possible. <!-- update: 10-seed improvements -->
- Kumo Relational, used frozen, ranks cosponsors at about the level of a simple prior-cosponsorship count, not the trained models. It matches the count on AUROC but trails it at the top of the ranking (Section 6.4).

### 6.4 Kumo Relational: setup and ablations

Our trained models win mostly through the pair features (Section 6.3). Kumo gives a different test of the same idea: if we hand a frozen model the key pair features, how far does it get, and does its graph reading add anything?

**Setup.**

- Rows and label: each (legislator, bill) candidate is one row, labeled 1 if the legislator cosponsored within 30 days after introduction (days 1 to 30, as in Section 6.1). Candidates are members of the bill's chamber, excluding the sponsor.
- Differences from our task: day-0 original cosponsors stay in the pool as negatives (we remove them), and withdrawn cosponsorships are kept. Day-0 cosponsors have strong ties with the sponsor and crowd the top 20, which pushes Recall@k down for both Kumo and its heuristic.
- Pair features: same party as the sponsor, same state, and the number of the sponsor's earlier bills (since Congress 108) the legislator cosponsored. The earlier bills are cut at the target's introduction, but the signature date is not, so about 2% of the count comes from signatures made later. The effect on the count heuristic is small (about +0.002 Recall@20), and we will fix it for the locked test.
- Heuristic: that same count, with same party as a tiebreaker. It is close to our sponsor-history heuristic but not the same (ours uses a 3-Congress window plus the current-Congress count).
- Context: 500 labeled pairs from Congresses 115 and 116, class-balanced. `num_hops = 1` unless stated.
- Test set: 50 random bills from Congress 117, with every eligible candidate scored (about 435 per House bill, 99 per Senate bill). With 10-bill samples, AUROC ranged from 0.48 to 0.79, so we moved to 50.
- Metrics: per bill, averaged across bills. Recall@k and NDCG@20 break ties randomly (20 shuffles). We use 5 context samples and a paired bootstrap over the 50 bills.

**Main result.** On the same 50 bills, Kumo Relational matches the prior-cosponsorship heuristic on overall ranking and trails it at the top of the list:

| Model | AUROC | AP | Recall@10 | Recall@20 | NDCG@20 |
|---|:---:|:---:|:---:|:---:|:---:|
| Kumo Relational (mean ± SD of 5 context samples) | 0.733 ± 0.008 | 0.113 ± 0.024 | 0.148 ± 0.039 | 0.254 ± 0.027 | 0.154 ± 0.024 |
| Kumo Relational (scores averaged over the 5 samples) | 0.738 | 0.126 | 0.150 | 0.238 | 0.162 |
| Prior cosponsorships (Kumo notebook version) | 0.730 | 0.147 | 0.187 | 0.297 | 0.196 |
| Random | 0.500 | 0.030 | 0.053 | 0.105 | n/a |

The heuristic's AP, Recall@20 and NDCG@20 lie above Kumo's 95% interval across context samples. In the paired bootstrap of the averaged Kumo scores minus the heuristic, every interval includes zero (AUROC +0.008 [-0.028, +0.044], AP -0.020 [-0.057, +0.004], Recall@20 -0.059 [-0.140, +0.014]). A second run of the same setup found a significant heuristic advantage on AP (-0.030 [-0.062, -0.005]) and Recall@20 (-0.034 [-0.073, -0.001]). So Kumo matches the heuristic on AUROC and is behind it at the top of the ranking.

*Pair features.* Supplying the legislator-sponsor relationship on each row is what makes the model work. Without pair features, Kumo scored AUROC 0.512 and Recall@20 0.106, essentially random. With them, it reached 0.732 and 0.282 (single context sample). Without them, the model produced exactly two scores per bill, one for women and one for men: at one hop, gender was the only attribute that differed between candidates for the same bill.

*Which pair feature matters* (one removed at a time, single context sample):

| Configuration | AUROC | AP | Recall@10 | Recall@20 | NDCG@20 |
|---|:---:|:---:|:---:|:---:|:---:|
| All three features | 0.732 | 0.136 | 0.173 | 0.282 | 0.177 |
| Without same party | 0.696 | 0.145 | 0.184 | 0.325 | 0.201 |
| Without same state | 0.732 | 0.122 | 0.153 | 0.282 | 0.170 |
| Without prior cosponsorships | 0.708 | 0.085 | 0.109 | 0.207 | 0.128 |

Prior cosponsorships drive the top of the ranking: removing them causes the largest drops in AP, Recall@10 and NDCG@20. Party drives the overall ordering: removing it gives the largest AUROC drop. State matters least. Dropping party gave the best Recall@20 (0.325), but this is a single context sample, and the spread between context samples is about ±0.03, so we kept all three.

*Hop depth.* With pair features, going from 1 to 2 hops dropped AUROC from 0.732 to 0.605 and Recall@20 from 0.282 to 0.217. A second, independent run gave the same pattern (1 hop: AUROC 0.735, 2 hops: 0.680). Once the relationship is on the pair itself, a second hop adds a larger, noisier neighbourhood. This is consistent with Section 6.3: most of the signal is in the pair features.

*Combining Kumo with the heuristic.* Averaging each candidate's rank under the two methods gives the same results as the heuristic alone (all paired differences centred on zero, for example AP 0.146 against 0.147). Kumo's predictions closely track the heuristic, so it adds no information beyond it.

**What we learned using Kumo.** Three practical checks saved us from wrong numbers on both tasks. First, columns whose test values never appear in the context can flip predictions: with the Congress number as an input, the bill-only advancement model scored AUROC 0.217, far below chance, until we removed it. Second, counting the distinct scores per bill catches inputs that never reach the model: an early cosponsor version computed the pair features but did not pass them in, and the model ranked candidates by gender. With many tied scores and positives listed first, Recall@10 even looked three times random. Third, results depend on the context sample: single advancement runs varied by up to 0.15 AUROC (0.546 to 0.697 at 1 hop), and cosponsor AP ranged from 0.095 to 0.143 across 5 samples. We always report several samples.

## 7. Improvements: making the graph earn its keep

### 7.1 Where the gains came from

Put side by side on validation Congress 116 (10 seeds), the numbers tell a simple story. The heuristics reach 0.204 to 0.288. PairMLP, with no message passing, reaches 0.366. The three GNNs add only +0.004 to +0.007 on top (0.370 to 0.374). Kumo Relational told the same story from the other side: once it had the pair features, a second hop of graph made it worse. So the question for the rest of the project became: what information is the graph not giving the model?

![Figure 13](https://hackmd.io/_uploads/HkeQtvOe7e.png)


*Figure 13: Cosponsor Recall@20 on validation Congress 116 for heuristics, PairMLP and the three GNNs (dots are individual seeds).*

On advancement, gradient-boosted trees on the bill's own features matched every GNN. We tried eight ideas across both tasks, in three rounds, and report each against the best baseline chosen on validation with 10 seeds (HeteroSAGE for cosponsor prediction, LightGCN-feat for advancement). During development the advancement reference was R-GCN (Section 5.3). Two ideas were adopted. We describe those in detail and the rest briefly, though the failures taught us as much.

### 7.2 Lineage edges: a bill reads its earlier versions

**Motivation.** We went back to the data, looking for a strong signal the models could not see. Many new bills are reintroductions: in the training Congresses, 46% to 62% of new bills have a close title match (cosine 0.5 or more) among the same chamber's bills of the three previous Congresses, and 24% to 35% reuse an earlier title word for word. Yet no edge connected a bill to its earlier version, which reached it only indirectly, through the sponsor. Political scientists know reintroduction well [18, 19], but our graph was hiding it.

![Figure 14](https://hackmd.io/_uploads/SyRmFv_xQx.png)


*Figure 14: Share of new bills with a predecessor among the same chamber's bills of the previous three Congresses (training Congresses 109-115).*

And the predecessor's supporters come back: among bills with a predecessor, 44% to 52% of the new bill's cosponsors had sponsored or cosponsored one of its predecessors, against 7% to 8% for random same-chamber history bills.

![Figure 15](https://hackmd.io/_uploads/r1ONYPOxml.png)


*Figure 15: Share of a new bill's cosponsors who sponsored or cosponsored one of its predecessors, compared with random same-chamber history bills (shuffled control).*

**How the edges are built.** For each new bill we add a new relation, *history bill to new bill* ("precedes"):
- Candidates: same chamber, three previous Congresses only.
- Edges: the top 3 by title cosine similarity (at least 0.5, on the title TF-IDF of Section 4.1), plus up to 5 exact title matches, most recent first.
- Edge features (8): similarity, exact match, same sponsor, same sponsor party, how many Congresses back (one-hot), and same bill type.

The relation only points from finished history bills to the new bill, uses only the title as introduced, and the TF-IDF is fitted on training Congresses only, so it is leak-free (asserted in code, and the perturbation test passes).

Figure 16 is the graph of Figure 5 with the new relation added. In Congress 117 it adds 18,661 edges, and 9,017 of the 15,242 target bills (59%) get at least one predecessor. Like every other target edge, it only points into the new bill.

![Figure 16](https://hackmd.io/_uploads/HJoSYw_xXg.png)


*Figure 16: The leak-free graph of Figure 5 with the new lineage edges (purple), from earlier versions of a bill to the new bill.*

**How the model reads them.** The relation is not mixed into the normal propagation. A small module on top of LightGCN-feat reads it in two ways:
1. Attention over predecessors. Each predecessor is encoded from its node features (including whether it advanced and how many cosponsors it ended with) and the edge features. The new bill attends over its predecessors and a learned "no predecessor" slot, and adds the result to its embedding. A predecessor's outcome thus travels *inside the message*, as in retrieval-augmented models [20, 21].
2. "Backed the earlier version" counts. For each candidate legislator, the attention-weighted number of times they sponsored, originally cosponsored or later cosponsored a predecessor. These go through a tiny MLP into the cosponsor score.

**Configuration.** We did not tune any of these settings. Everything not listed is LightGCN-feat's frozen configuration (Section 4.6), so the comparison with LightGCN-feat changes only the lineage read.

| Setting | Value | Where it came from |
|---|---|---|
| Predecessor messages | History-bill features plus the 8 edge features, through Linear(90 to 64), LayerNorm and a 2-layer MLP (width 64) | TabR [20] and UniMP [21] |
| Attention | Single head, width 64. Scaled dot product plus a learned edge-feature bias. Output through Linear(64 to 128), added to the bill state | Ours, a retrieval-style read |
| Count channel | Weighted counts, log1p, MLP 3 to 8 to 1, added to the cosponsor score. Last layer starts at zero | Zero init, so training starts exactly at LightGCN-feat and the channel only helps if training finds it useful |
| Training | LightGCN-feat's dropout, lr 1e-3, batches, half-life, epochs and patience | Inherited |
| Parameters | 498,261 (cosponsor), about 35,600 more than LightGCN-feat | From the run logs |

**Result: +0.040 Recall@20 on validation and +0.060 on test over the best baseline.** Lineage lifts validation from 0.374 (HeteroSAGE) to 0.413, and test from 0.393 to 0.454. <!-- update: 10-seed improvements -->
- Where the gain lands: bills with a predecessor reach Recall@20 0.496 on test, against 0.392 for bills without one, so the effect is where it should be. New legislators also benefit: they appear in the top 20 26% of the time, against 22% for LightGCN-feat (both 3-seed runs). <!-- update: 10-seed improvements -->
- The 2x2 ablation tells us where the gain comes from (3-seed runs from the same session):

| | No lineage | With lineage | Gain |
|---|---|---|---|
| PairMLP (no message passing) | 0.367 | 0.408 (plain counts) | +0.041 |
| LightGCN-feat (fixed propagation) | 0.371 | 0.413 (attention + counts) | +0.042 |
| *Message-passing gain* | *+0.004* | *+0.005* | |

<!-- update: 10-seed improvements -->

Lineage adds about +0.04 *whether or not* the model passes messages, and message passing adds about +0.005 *whether or not* lineage is present. The win came from exposing a relation the data always had, rather than from a more powerful propagation rule. The PairMLP row is also a cheap test we use again later: add a candidate signal as plain counts to a no-graph model, which takes minutes, and see whether it moves the score.

For advancement, the predecessor's outcome looked just as promising. In the training Congresses, 28.6% of new bills whose predecessor was reported advance themselves, against 3.9% when no predecessor was reported and 6.6% for bills with no predecessor at all.

![Figure 17](https://hackmd.io/_uploads/B1u8tvOeXe.png)


*Figure 17: Share of new bills reported within 180 days, by what happened to their predecessors (training Congresses 109-115, 95% intervals).*

But on advancement the same module did not help on validation (0.800 against 0.804 for LightGCN-feat), despite Figure 17. Section 7.5 comes back to this.

### 7.3 Checking the flat hyperparameter surface

A flat surface around our defaults (Section 4.5) could mean the models were saturated, or that we had searched the wrong space. To tell the two apart, we ran the controlled random search of GraphGym [22] over choices our first search never touched (aggregation, normalization, activation, 1 to 4 layers, pre- and post-processing layers, skip connections), at HeteroSAGE's parameter budget. We screened 40 designs per task, then confirmed 5 candidates, declared in advance, on fresh seeds and on the second validation Congress.

Skip connections ranked first on both tasks, matching GraphGym's general finding, while dropout 0 and batch norm ranked last on cosponsor prediction (with only 2 base designs per task, these rankings are indicative). On advancement, nothing passed. On cosponsor prediction, the best design beat the lineage model by +0.0063 on validation 116, just above the tolerance, but gained only +0.003 on validation 115 and was 0.011 lower on test. <!-- update: 10-seed improvements --> This is the winner's curse: picking the best of several candidates on one validation set inflates its validation score.

In the same round we tried rank-transformed features. Real tables are skewed and zero-inflated, which trees ignore but neural networks do not, and that could explain why trees match our GNNs on advancement. Following work on relational foundation models [23], we replaced z-scoring with a rank map to a standard normal (fitted on training Congresses only), with zero and missing indicators. It changed validation by -0.003 to +0.004 for every model, and gradient-boosted trees stayed bit-identical, as they must. Input scaling was not the bottleneck.

**The rule we tightened.** From then on, a change is adopted only if it beats the reference by more than the tolerance on both validation Congresses (116 and 115). We made this change after seeing the GraphGym result, and we report it as such. Under it, the GraphGym design is not adopted. Prefix training, tested afterwards, passed it.

### 7.4 Prefix training: learning from every day of a bill's support

**Motivation.** A bill's cosponsor list is a sequence in time. Graph generative models such as GraphRNN [24] train on *every prefix* of a sequence, while our models used each training bill once, at day 0. But support keeps arriving: in the training Congresses, 35% of bills gain at least one cosponsor in the 30 days after introduction, and 30%, 28% and 24% still gain one in the 30 days after day 7, 14 and 30. Every later day is a fresh example of the same question.

![Figure 18](https://hackmd.io/_uploads/BJQDtwug7e.png)


*Figure 18: New cosponsors per bill by window after introduction (left), and share of bills that gain at least one cosponsor in the 30 days after each prefix day (right), training Congresses 109-115.*

**How it works.** Each training bill now gives one example per prefix day *t* in {0, 7, 14, 30}: given everything known at day *t*, who joins in (*t*, *t*+30]? Each example is built with the same leak-free code as day 0: target edges and current-Congress pair features stop at day *t*, members who already joined leave the pool, and censored or empty prefixes are dropped.

Over training Congresses 109-115 this gives 25,240 day-0 examples, plus 21,837, 19,959 and 17,376 at days 7, 14 and 30: 3.3x the training examples, with no new data.

**Configuration.** The model is the lineage model, unchanged, with no new parameters. The only settings we chose are the prefix days and the weighting, both fixed before running.

| Setting | Value | Why |
|---|---|---|
| Prefix days | 0, 7, 14, 30 | Weekly steps inside the first window, plus the next window |
| Weighting | Day-0 examples carry half of the expected loss, days 7, 14 and 30 share the other half (mean weight 1, about 1.67 for day 0 and 0.64 to 0.81 for the others) | Keeps training aimed at the day-0 evaluation. Uniform weights were the planned ablation |
| Schedule | Step-matched: each epoch has exactly the lineage model's number of steps (batches of 256), drawn from fresh shuffles of all prefix examples | So any gain comes from data, not longer training. With prefixes {0} the loop reproduces the lineage model exactly, which we checked |
| Early stopping, refit, evaluation | Day 0 only, on the same bills as every other model | Unchanged |

**Result: a further +0.006 on validation 116, +0.011 on validation 115 and +0.006 on test**, over the lineage model. <!-- update: 10-seed improvements -->
- Consistency: it beats lineage alone on every seed in all three evaluations, so 9 of 9 paired differences are positive (validation 116: +0.005 to +0.007, validation 115: +0.007 to +0.016, test: +0.004 to +0.007).
- Where it comes from: adding only day 7 gives +0.002, and training on day 7 alone *loses* 0.005. The gain needs the longer prefixes (14 and 30 days), which teach the model how support keeps growing. Equal weights gained less on validation 115 and test (+0.009 and +0.003) and varied more across seeds.
- Caveat: the gain is below our 0.01 minimum detectable effect, and its paired bootstrap interval on validation 116 includes zero ([-0.001, +0.013]). The evidence is its consistency across seeds and across two validation Congresses, not any single significant interval.

### 7.5 What we tried for advancement

Each idea targeted a specific suspected weakness. None beat the best baseline, LightGCN-feat, by the 0.01 AUROC tolerance on validation:

| Idea | Suspected weakness it targeted | Val AUROC (116) | Test AUROC (117) |
|---|---|---|---|
| LightGCN-feat (reference, best baseline on validation)* | | 0.804 | 0.825 |
| Lineage: read the predecessor's outcome (7.2) | A reintroduced bill's history is invisible | 0.800 | 0.829 |
| Rank-transformed features on LightGCN-feat (7.3) | Neural nets suffer from skewed inputs | 0.805 | 0.833 |
| Best GraphGym design + rank features (7.3) | Wrong architecture choices | 0.810 | 0.815 |
| Coalition cascade [25] with a cosponsor auxiliary loss | Early support momentum is not modelled | 0.808 | 0.829 |
| Gradient-boosted tree score + GNN residual (BGNN-style [26]) | Trees model feature interactions better | 0.807 | 0.798 |
| Discrete-time survival model with censored bills [27] | Censored bills are thrown away | 0.802 | 0.826 |

\* 10 seeds. The ideas use 3 seeds. LightGCN-feat's own 3-seed run gave 0.801 / 0.825. <!-- update: 10-seed improvements -->

Validation gains are at most +0.006 over the 10-seed reference (+0.009 over its 3-seed run), with seed standard deviations of 0.004 to 0.009, so 3 seeds cannot separate any idea from the reference. Against R-GCN, our reference at the time, test gains looked like +0.02. Most of that was LightGCN-feat itself, which several of these ideas build on.

The cheap test of Section 7.2 already hinted at the lineage result: PairMLP with plain lineage counts gained only +0.003 AUROC on validation (0.795 against 0.792 in the same 3-seed run). <!-- update: 10-seed improvements --> Our best guess is that the signal was already there in another form: if a reintroduced bill often shares its sponsor and committee with its predecessor, as we suspect, their past report rates already carry much of the predecessor's outcome. Advancement looks feature-limited. Committee gatekeeping depends on information our graph does not contain: committee membership and chairs, leadership priorities, and the bill's text.

### 7.6 What we learned about choosing what to try

The table below lists the cosponsor ideas with the question that turned out to predict the outcome:

| Idea | Was its information already in the model? | Validation 116 (vs HeteroSAGE unless noted) |
|---|---|---|
| Lineage edges (bill to its earlier versions) | No: no feature linked a bill to its predecessor | +0.040 over HeteroSAGE, adopted |
| Prefix training | Partly: same data, but 3.3x the training examples | +0.006 (val 116) and +0.011 (val 115) over lineage, adopted |
| Coalition cascade from the day-0 cosponsors [25] | Yes: co-support pair features | +0.002, not adopted |
| Same-Congress snapshots in message passing (ROLAND-style [28]) | Yes: current-Congress pair features, exact to the day | +0.004, not adopted |
| Survival auxiliary loss [27] | Yes: same labels, same encoder | -0.001, not adopted |
| Boosted residual (BGNN-style [26]) | Yes: the trees see the same features | -0.009, not adopted |
| GraphGym design search | Not applicable (same information) | Winner's curse |
| Rank-transformed features | Not applicable (same information) | No change |

<!-- update: 10-seed improvements -->

The change that worked best was the one where we first checked, *in the data*, that the model was missing a strong signal. Ideas that re-encoded information the pair features already carried added at most a few thousandths. The cheap test of Section 7.2 separates the two: for lineage, plain counts in PairMLP (+0.041) predicted almost the whole gain.

## 8. Final results

### 8.1 Cosponsor prediction (test Congress 117)

| Model | Val 116 | Val 115 | Test Recall@20 | Test Recall@10 | Test NDCG@20 |
|---|---|---|---|---|---|
| Best heuristic (chosen on validation): sponsor history (+ current Congress) | 0.288 | | 0.307 | 0.204 | 0.193 |
| Best baseline on validation: HeteroSAGE | 0.374 | | 0.393 | 0.255 | 0.244 |
| LightGCN-feat (the base of the improved models) | 0.372 | | 0.397 | 0.262 | 0.249 |
| + lineage edges (7.2) | 0.413 | 0.430 | 0.454 | 0.324 | 0.303 |
| **+ lineage edges + prefix training (7.4), final model** | **0.419** | **0.441** | **0.459** | **0.326** | **0.306** |
| *Reference:* Kumo Relational (frozen, ICL, 50-bill subset)† | n/a | | 0.254 | 0.148 | 0.154 |

<!-- update: 10-seed improvements -->

† Kumo's own label and candidate pool on 50 bills (Section 6.4). On the same bills its prior-cosponsorship heuristic scores 0.297.

On test Congress 117, the final model reaches Recall@20 0.459, against 0.393 for the best baseline (+0.066, about 17%) and 0.307 for the best heuristic. In practice, its top 20 contains almost half of a bill's future cosponsors.

### 8.2 Bill advancement (test Congress 117)

| Model | Val AUROC (116) | Test AUROC (117) | Test AP | Test Recall@100 |
|---|---|---|---|---|
| Best heuristic: committee report rate | 0.771 | 0.726 | 0.079 | 0.045 |
| Gradient-boosted trees (bill features) | 0.793 | 0.820 | 0.153 | 0.085 |
| **Best baseline and final model: LightGCN-feat** | **0.804** | **0.825** | **0.165** | **0.095** |
| LightGCN-feat + lineage (not adopted) | 0.800 | 0.829 | 0.172 | 0.079 |
| *Reference:* Kumo Relational (frozen, ICL), our label | n/a | *to be added* | *to be added* | *to be added* |

<!-- update: 10-seed improvements -->

Prefix training applies to cosponsor prediction only, so the final advancement model is the LightGCN-feat baseline.

### 8.3 The locked test (Congress 118)

Congress 118 is scored once, at the very end, with every choice frozen: train up to 116, validate on 117, retrain up to 117, test on 118. For Kumo Relational, the context comes from Congresses 116 and 117. Its advancement base rate is 4.4%, against 2.8% in Congress 117, one more reason to compare AUROC across Congresses.

| Locked test, Congress 118 | Cosponsor Recall@20 | Advancement AUROC |
|---|---|---|
| Best heuristic (sponsor history + current Congress / committee report rate) | 0.297 | 0.721 |
| Best baseline (HeteroSAGE / LightGCN-feat) | 0.387 ± 0.003 | 0.815 ± 0.004 |
| Final model (lineage + prefix / LightGCN-feat) | *to be added* | 0.815 ± 0.004 |
| Kumo Relational (frozen, ICL) | *to be added* | *to be added* |

Every row uses the model we chose on fold 117's validation Congress, so nothing here was picked on Congress 118. For advancement no improvement was adopted, so the final model is LightGCN-feat itself. The baselines in full (10 seeds, validation on Congress 117, test on Congress 118, 5,138 cosponsor test bills and 13,844 advancement test bills, of which 611 advance):

| Model | Cosponsor Recall@20, val 117 | Cosponsor Recall@20, test 118 | Advancement AUROC, val 117 | Advancement AUROC, test 118 |
|---|---|---|---|---|
| Sponsor history (+ current Congress) | 0.307 | 0.297 | | |
| Committee report rate | | | 0.726 | 0.721 |
| Gradient-boosted trees (bill features) | | | 0.820 | 0.811 ± 0.002 |
| PairMLP (no message passing) | 0.388 | 0.384 ± 0.004 | 0.807 | 0.803 ± 0.008 |
| G1 HeteroSAGE | 0.394 | 0.387 ± 0.003 | 0.810 | 0.803 ± 0.007 |
| G2 R-GCN | 0.396 | 0.387 ± 0.003 | 0.809 | 0.806 ± 0.008 |
| G3 LightGCN-feat | 0.398 | 0.386 ± 0.006 | 0.829 | 0.815 ± 0.004 |

The findings hold on the Congress nothing was tuned on. On cosponsor prediction the GNNs still beat the best heuristic by about 30% (0.387 against 0.297), and message passing still adds almost nothing over PairMLP (+0.002 to +0.003). On advancement LightGCN-feat is again the best model, on its validation Congress (0.829) and on the test Congress (0.815), with the gradient-boosted trees close behind (0.811). Most scores are a little lower than on Congress 117 (HeteroSAGE 0.387 against 0.393 on cosponsor prediction, LightGCN-feat 0.815 against 0.825 on advancement), within the usual variation between Congresses.

## 9. Conclusion

We set out to predict two things about a new bill on the day it is introduced: whether it will leave committee, and who will sign on next. Much of the work went into making that question honest: splitting by Congress, building each graph as of the prediction time, and testing that no input changes when the future is deleted. These are our main lessons.

- Strong features come first. On both tasks, most of the gain over heuristics comes from features the model sees *without* the graph: the bill's own features for advancement, and the pair features for cosponsor prediction. A no-graph control and a tabular model told us this early.
- The graph helps when it carries new information. Better message passing on the same graph added a few thousandths, while a new relation the data always had (bill to earlier version) added +0.04, with or without message passing. Checking in the data that a signal is missing, and testing it cheaply as raw counts, was the best predictor of what would work.
- Validation needs care at this resolution. Seed noise is about the size of the effects we were chasing: moving from 3 to 10 seeds changed which baseline was best on advancement validation, and a single validation Congress let a lucky GraphGym design through. Requiring a gain on two validation Congresses fixed that.
- A frozen foundation model is a useful reference point, not a replacement. Kumo Relational needed no training and found the same signals we did (committees for advancement, past collaboration for cosponsorship), but on cosponsor prediction it essentially reproduced a prior-cosponsorship count. Like our GNNs, it did best when we handed it the right pair features, and on cosponsor prediction a deeper graph read made it worse.

**Limitations and what is next.**
- One development fold. Every number comes from fold 117, with validation Congress 115 as a guard. Running all six rolling folds (112-117) with paired tests would make the conclusions firmer, especially the small prefix-training gain.
- Seeds for the improvements. The baselines use 10 seeds, the improvements 3. <!-- update: 10-seed improvements -->
- Kumo on our exact task. The advancement run on our label (with committee referrals cut by date) and a cosponsor run on our candidate pool with a leak-free pair feature are still to come. The open model cannot be fine-tuned. The KumoRFM-2 paper reports gains from fine-tuning in enterprise deployments [4], which we leave to future work.
- Advancement needs new information, not new models. Leak-free candidates are committee membership (does the sponsor sit on, or chair, the referred committee?), leadership roles, majority size on the committee, and the bill's text *as introduced*, available from Congress 113 on.
- Lineage can go further. Match on introduced text instead of titles, to catch renamed reintroductions, and reach back beyond three Congresses.
- Label choice. "Reported out of committee" misses bills that pass the House under suspension of the rules without a report. "Reported or passed a chamber" is a natural variant.

## Code

- `CS224W - 01 Data Parsing.ipynb` and `src/data_processing/`: data download (`bulk_bill_download.sh`, `fetch_congress.py`) and the XML-to-Parquet ETL (`parsers.py`). The parsed tables are in `data/parsed/`.
- `CS224W - 02 Data Exploration.ipynb` and `src/exploration/`: the evidence for the split and every exploration chart in `report_figures/`.
- `CS224W - 03 Heuristic & Graph Baselines.ipynb` and `src/baselines/`: every baseline in this report, with saved results in `src/baselines_results/`.
- `CS224W - 04 Kumo Relational.ipynb`: the Kumo Relational runs and ablations.
- `CS224W - 05 Graph Based Improvements.ipynb` and `src/improvements/`: lineage edges (`lineage_memory.py`), prefix training (`prefix_supervision.py`), rank-transformed features and the locked-test scoring.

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
