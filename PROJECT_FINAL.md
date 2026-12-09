# Predicting Bill Advancement and Cosponsorship with Graph Deep Learning on Congress.gov Data

**Final report** · CS224W, Fall 2026
Andrew Lawlor (`adlawlor@stanford.edu`) · Alex Rivas (`alex502@stanford.edu`)

> **TL;DR.** We turned 20 years of U.S. Congress records (Congresses 108–118, about 154,000 bills and 1.9 million cosponsorships) into a leak-free temporal graph, and used it for two prediction tasks: **will a bill advance out of committee**, and **who will cosponsor it next**. Three GNNs beat every heuristic by about 30% on cosponsor prediction, but a model with no message passing gets most of the way there. Two focused additions then lifted cosponsor prediction by **+0.066 Recall@20 (0.393 → 0.459, about 17%)**:
> - a new relation that links each bill to its own earlier versions;
> - training on every prefix of a bill's cosponsor sequence.
>
> On bill advancement, nothing beat a strong GNN or tabular baseline, and we explain why. Every choice was made on validation Congresses only, under a rule we tightened when it let a lucky winner through.

---

## 1. Why this problem

Legislative staff, advocacy groups and government-affairs platforms (Quorum, FiscalNote, GovTrack) ask two questions every day: *which bills are going to move?* and *whom should we ask for support next?* Both answers are relational. In our data, 76.6% of cosponsorships are same-party, and 54.7% come from a legislator who had already backed the same sponsor earlier in that Congress. That makes Congress a natural, public, timestamped graph benchmark in the spirit of RelBench [5].

## 2. Data

### Sources

All data comes from the **Congress.gov API** [8]: legislators, committees, and every bill with its sponsor, cosponsors (and the date each signed on), committee referrals and actions. For the bill records we used the API's bulk-download equivalent, the **BILLSTATUS** files published on GovInfo [9]. Figure 1 shows the resulting tables.

![Figure 1](docs/figures/fig_schema_compact.png)

*Figure 1: Relational schema for Congresses 108–118 (row counts per table; arrows point from foreign key to primary key).*

### What we used, and how we cleaned it

| Step | What we did | Why |
|---|---|---|
| Time range | Congresses 108–118 (2003–2024); 119 excluded | 119 is still in session, so its outcomes are unknown |
| Bills | Law-capable types only: HR, S, HJRES, SJRES (128,791 bills) | Simple and concurrent resolutions cannot become law |
| Parsing | Converted the API data from XML into Parquet tables (173,437 XML files) | Columnar tables, partitioned by Congress, are fast to load and join |
| Cosponsorships | 1,771 withdrawn cosponsorships removed (1.92M remain) | A withdrawn signature is not support |
| Point-in-time facts | Describe each legislator as they were *during that Congress* (their party and chamber then, not today). Only members actually in office on the prediction date count as possible cosponsors | Legislators switch parties, change chambers and leave office; using today's values would leak information from the future |
| Censoring | Drop bills whose label window runs past the end of their Congress | Bills die at adjournment, so their outcome can never be observed |
| Leaky fields | Never use legislative subjects, CRS summaries, later text versions, final counts (e.g. total cosponsors) or, for advancement, the policy area | These are written or updated *after* introduction and encode the outcome |

## 3. Evaluation protocol (shared by both tasks)

Both tasks predict **at the moment a bill is introduced** (prediction time *t0* = 0), using only information dated on or before that moment. Two design choices make this honest: a temporal split, and graphs built as of the prediction time.

### A temporal split by Congress

A random split leaks the future: 45% of evaluation bills would have a related bill introduced *later* sitting in the training set. A within-Congress split, as in Russo et al. [1], leaves most late-session bills without an observable outcome. So we split **by whole Congresses, in time order**.

**Each row of Figure 2 is one fold.** Fold *c* is an honest forecast of Congress *c* that uses only earlier Congresses:
- Train on Congresses up to *c*−2.
- Tune hyperparameters and pick the stopping epoch on Congress *c*−1 (validation).
- Retrain on everything up to *c*−1 with those settings, and score Congress *c* (test) once.

**Why Congress 108 is history only.** Each Congress's graph is built from the bills of the three Congresses before it. Congress 108 is the first in our data, so it has no earlier Congresses: a training example from 108 would see an empty history, which never happens at test time. Its bills and edges are still used as history for 109–111; they are just never used as training examples.

**The main fold and a second validation Congress.** All results use fold 117: train on 109–115, validate on 116, retrain on 109–116, test on 117. It is the most recent fold whose test Congress is complete and settled. When deciding whether to adopt an improvement, we also check a **second validation Congress** (the fold-116 setup: train on 109–114, validate on 115), so that a change has to work on two different Congresses before we trust it (Section 5.3).

**The locked test (Congress 118).** Congress 118 is the most recent completed Congress, and we hold it back. It is never used to tune or choose anything. It is scored **once**, at the very end, with the final models frozen (train up to 116, validate on 117, retrain up to 117, test on 118). Congress 119 is excluded entirely because it is still in session.

![Figure 2](docs/figures/fig_rolling_split.png)

*Figure 2: Rolling-origin evaluation folds.*

### Graphs built as of the prediction time

Message passing over the full graph would let a bill "see" cosponsorships that happen after its prediction time. For every target Congress *k* we therefore build one graph (Figure 3):

- **History part.** Legislators, committees and the bills of the three previous Congresses, with edges in both directions.
- **Target part.** Each new bill of Congress *k* is attached only through **incoming** edges dated on or before its cutoff: its sponsor, its cosponsors so far, and its committee referrals. No edge leaves a target bill, so target bills cannot see each other or the future.
- **Current-Congress signal.** For cosponsor prediction, what happened earlier in the same Congress enters as leak-free pair features, computed exactly up to each bill's cutoff day (Section 4.2).

Automated tests delete every event after a cutoff and confirm that no input changes, and a deliberately leaky feature is caught by the same test. Every model in this report also passes a **perturbation test**: moving all post-cutoff events far into the future leaves its scores bit-identical.

![Figure 3](docs/figures/fig_leakfree_graph.png)

*Figure 3: Leak-free graph for target Congress k. History edges run both ways; target bills only receive edges dated before their cutoff; labels are never edges.*

## 4. Features and feature augmentation

A GNN can only pass around what its nodes and edges carry. This section describes every input the models see, in three layers: point-in-time node features, pair features for cosponsor prediction, and the two augmentations that produced our gains. All numeric features are standardized with statistics fitted **only on the training Congresses** of each fit.

### 4.1 Node features (all models)

| Node | Features | Why |
|---|---|---|
| **Legislator** (21) | Party, chamber, delegate, in office, in the majority, new member, tenure, and activity rates (sponsored, cosponsored) over the three previous Congresses | Everything known about a member *as of that Congress*. No per-legislator ID embedding, so the model can score new members (13% of test cosponsors) |
| **History bill** (82) | Bill type and chamber, sponsor in the majority, final number of cosponsors, cross-party share of cosponsors, **whether it advanced**, and a 64-dimensional title embedding | History bills are finished before the target Congress starts, so their outcomes and final counts are known facts, not leaks |
| **Target bill** (88) | Chamber, "by request", day of the Congress, session; the sponsor's majority status, tenure, past report rate, activity and newness; the number of day-0 cosponsors and their cross-party and majority shares; the number of referred committees and their historical report rates; a 64-dimensional title embedding | What a staffer knows on the day a bill is introduced |
| **Committee** (4) | Chamber, an "unknown committee" flag, referrals per Congress, and the historical report rate (shrunk toward the chamber average) over the three previous Congresses | A committee's track record is the core of gatekeeping |

**Title embedding.** The official title *as introduced* (later titles can change as a bill advances) goes through TF-IDF over words and word pairs and a 64-dimensional truncated SVD. Both are fitted only on bills of the training Congresses. This replaces the text encoders used in prior work [1], which need full bill text and speeches.

### 4.2 Pair features for cosponsor prediction (22)

Some of the strongest signals are about a *pair* (this bill, this legislator), and a model that embeds the bill and the legislator separately struggles to recover them. So the cosponsor head also reads 22 hand-built pair features, each computed only from events dated on or before the bill's cutoff:

| Group | Features | Intuition |
|---|---|---|
| History (15), from the three previous Congresses with recency decay | Sponsor history (how often the candidate backed this sponsor), reciprocity (how often the sponsor backed the candidate), popularity, 1- and 2-hop random-walk proximity, co-support with the bill's day-0 cosponsors (sum and max), same caucus / state / both, candidate in the majority, new, delegate, history-depth flags | Who usually supports whom |
| Same Congress (7), "stream" | Sponsor history, popularity, reciprocity, activity in the last 30 days, 1- and 2-hop proximity, co-support, all counted up to the bill's cutoff day | Coalitions that formed earlier in this session |

These features are why **PairMLP**, our model with message passing switched off, is so strong (Section 7.3).

### 4.3 Augmentation 1: lineage edges (a bill reads its earlier versions)

**Motivation.** Many bills are reintroductions. In Congresses 116–117, **51–59% of new bills** have at least one close match among the bills of the three previous Congresses, and **30–37%** reuse an earlier title word for word. Yet in our graph a new bill has no edge to any history bill: its predecessor reaches it only indirectly, through the sponsor, averaged with the sponsor's ~60 other bills. Political scientists know reintroduction well [12, 13]. Our graph was hiding it.

**How the edges are built.** For each new bill we add a new relation, *history bill → new bill* ("precedes"):
- **Candidates:** same chamber, three previous Congresses only.
- **Edges:** the top 3 by title cosine similarity (≥ 0.5, on the same TF-IDF as 4.1), plus up to 5 exact title matches.
- **Edge features (8):** similarity, exact match, same sponsor, same sponsor party, how many Congresses back (one-hot), and same bill type.

The relation only points from finished history bills to the new bill, and uses only the title as introduced, so it is leak-free (asserted in code, and the perturbation test passes).

**How the model reads them.** The relation is not mixed into the normal propagation. A small module reads it in two ways:
1. **Attention over predecessors.** Each predecessor is encoded from its node features, which include whether it advanced and how many cosponsors it ended with, plus the edge features. The new bill attends over its predecessors, plus a learned "no predecessor" slot, and adds the result to its embedding. A predecessor's outcome thus travels *inside the message*, as in retrieval-augmented models [14, 15].
2. **"Backed the earlier version" counts.** For each candidate legislator, the attention-weighted number of times they sponsored, originally cosponsored or later cosponsored a predecessor. These go through a tiny MLP into the cosponsor score. The MLP is initialized at zero, so training starts exactly from the baseline.

### 4.4 Augmentation 2: training on every prefix of the cosponsor sequence

**Motivation.** A bill's cosponsor list is a sequence in time. Graph generative models such as GraphRNN [16] train on *every prefix* of a sequence: given the steps so far, predict the next ones. Our baseline uses each training bill once, at day 0: given the day-0 cosponsors, who joins in days 1–30?

**How it works.** Each training bill now gives one example per prefix day *t* ∈ {0, 7, 14, 30}: given everything known at day *t*, who joins in (*t*, *t*+30]? Each example is built with the same leak-free machinery as day 0:
- the graph's target edges are dated on or before *t*;
- the stream pair features are exact to day *t*;
- members who already joined are removed from the candidate pool;
- prefixes whose window runs past the end of the Congress are dropped.

Over training Congresses 109–115 this gives 25,240 day-0 examples, plus 21,837, 19,959 and 17,376 at days 7, 14 and 30: **3.3× the training examples**, with no new data.

Two safeguards keep training aimed at the real task:
- **Weighting.** Day-0 examples carry about half of the expected loss, so the model still optimizes for the evaluation distribution.
- **Same budget.** The schedule uses the same number of optimizer steps as the baseline, so the comparison is about data, not training length.

Early stopping, refit and evaluation are unchanged: always day 0, on exactly the same bills as every other model.

### 4.5 An augmentation that did not help: rank-transformed features

Real tables are skewed, zero-inflated and full of outliers. Tree models ignore this, but neural networks do not, which could explain why gradient-boosted trees match our GNNs on advancement (Section 6). Following the synthetic-data work on relational foundation models [17], we replaced z-scoring with a rank map: each numeric feature passes through its empirical distribution (fitted on training Congresses only) to a standard normal, with zero and missing indicators.

It changed validation by −0.003 to +0.004 for every model. Gradient-boosted trees stayed bit-identical, as they must, which confirmed the transform was correct. **Input scaling was not the bottleneck.**

## 5. Models, training, and how we tuned them

### 5.1 Three GNN encoders and a no-graph control

All three GNNs turn each node's features into an embedding by mixing in information from its neighbours, two hops deep. They differ in *how* they mix:

- **HeteroSAGE** (GraphSAGE [10] applied per relation): each node averages its neighbours separately for each kind of edge and combines the results with its own features. It works from features rather than IDs, so it handles nodes never seen in training.
- **R-GCN** [3]: each kind of edge gets its own learned transformation. To keep the model small, the 11 edge types share 4 basis matrices.
- **LightGCN-feat** [11]: no learning inside the propagation. Node features are spread along the graph with a fixed normalized average, and an MLP learns from the result. It tests whether *learned* message passing is needed at all.

**PairMLP** is the same model with message passing switched off. The only difference between PairMLP and the GNNs is the graph, so comparing against it isolates what message passing adds. All models share the same input encoders and output heads (Figure 4).

![Figure 4](docs/figures/fig_model_pipeline.png)

*Figure 4: Shared pipeline. One encoder per model; a node head for bill advancement and a link head (two-tower dot product plus a pair-feature MLP) for cosponsor prediction.*

### 5.2 Shared training recipe

| Choice | Setting | Reason |
|---|---|---|
| Cosponsor loss | Listwise softmax over each bill's **full** eligible pool | Optimizes the per-bill ranking directly and matches Recall@K. No negative sampling; the pool already contains hard negatives (same party, same state) |
| Advancement loss | Binary cross-entropy, no class weights | AUROC and AP depend only on the ranking, so reweighting the rare positives does not change it |
| Optimizer | AdamW, weight decay 1e-4, gradient clipping 1.0 | Standard for small GNNs; as in [1] |
| Schedule | 5% warmup, then cosine decay over a fixed horizon | Stable training on a few large graphs |
| Model selection | Early stopping on the validation Congress (3-epoch moving average), then retrain on train + validation for the same number of epochs | Uses validation only; test is scored once |
| Robustness | 3 seeds; 95% bootstrap CIs clustered by sponsor | A sponsor's bills are not independent, so we resample sponsors, not bills |

### 5.3 How we tuned the hyperparameters

We tuned in three stages, and kept one rule throughout: **validation decides, test is only reported.**

**Stage 1: a-priori defaults.** Every default was set from the lectures, the papers we build on [1, 3, 10, 11] and the structure of the data, *before* we saw any score:
- **2 layers:** the needed receptive field is legislator → bill → legislator, and both [1] and [3] use 2.
- **Mean aggregation with a root weight:** a prolific cosponsor with 1,000 history edges stays on the same scale as a freshman with 10, and a member's own party and tenure stay separate from the neighbourhood.
- **LayerNorm instead of BatchNorm:** degree statistics differ between Congress graphs.
- **Learning rate 3e-3:** between the 1e-4 of BERT fine-tuning in [1] and the 1e-2 of small full-batch R-GCNs in [3].

**Stage 2: one-factor-at-a-time search.** We varied one setting at a time around the defaults, about 85 runs, on validation only. Settings covered: learning rate, width, depth, dropout, DropEdge, R-GCN bases, history window, loss, batch size and recency weighting. A change could be adopted only if it beat the default by more than a pre-set tolerance: **0.005 Recall@20** or **0.01 AUROC**, about two seed standard deviations.

**The validation surface was flat.** The three seeds of the defaults already differ by 0.001–0.006, and no single setting gained more than that. Only one change was adopted: dropout 0.5 instead of 0.2 for LightGCN-feat on advancement (+0.004, better in all 6 seed-by-Congress checks).

| Setting | HeteroSAGE | R-GCN | LightGCN-feat | Evidence |
|---|---|---|---|---|
| Hidden size | 128 | 128 | 128 | 64 and 256 equal within noise |
| Layers / hops | 2 | 2 | 2 (concatenated) | 1 layer −0.002; 3 layers no gain |
| Dropout | 0.2 | 0.2 | 0.2 (cosponsor), **0.5 (advancement)** | The only adopted change |
| DropEdge | 0.1 | 0.2 | – | 0 / 0.2 / 0.4 all equal |
| Learning rate | 3e-3 | 3e-3 | 1e-3 | 1e-3 clearly worse for HeteroSAGE and R-GCN |
| Bases | – | 4 | – | 2 / 8 equal on cosponsor; 8 bases +0.005 AUROC (near miss) |
| History window | 3 Congresses | 3 | 3 | 2 worse (−0.003), 4 equal |
| Cosponsor loss | softmax | softmax | softmax | BPR −0.003 to −0.005 |

**Stage 3: a design-space search (GraphGym).** A flat surface around our defaults could mean the models were saturated, or that we searched the wrong space. To tell the two apart, we ran the controlled random search of GraphGym [18] over choices our first search never touched:
- aggregation (mean / max / sum), normalization (none / layer / batch), dropout (0 / 0.3 / 0.6), activation (ReLU / PReLU / swish);
- 1–4 message-passing layers, 1–3 pre- and post-processing layers;
- connectivity (stacked / skip-sum / skip-concat), and the learning rate.

All designs were held to HeteroSAGE's parameter budget. For each task we drew 2 random base designs and varied each dimension one at a time (40 runs per task). Then we confirmed 5 candidates declared in advance on fresh seeds and on the second validation Congress. Screening used a seed (100) that never appears in reported results.

- **What the search found.** On both tasks, skip connections ranked first, matching GraphGym's general finding. On cosponsor prediction, sum aggregation, swish, dropout 0.3 and 4 layers ranked first. Dropout 0 and batch norm ranked last, the opposite of the lecture's average finding: our tasks are not under-fitting. With only 2 base designs per task, these rankings are indicative, not conclusive.
- **What it did to the scores.** On advancement, nothing passed. On cosponsor prediction, the best design beat our reference by +0.0063 on validation 116, just above the tolerance. But it gained only +0.003 on validation 115, and it was **0.011 lower on test**. This is the **winner's curse**: picking the best of several candidates on one validation set inflates that candidate's validation score.

**The rule we tightened.** From then on, a change is adopted only if it beats the reference by more than the tolerance on **both** validation Congresses (116 and 115). We made this change after seeing the GraphGym result, and we report it as such. Under it, the GraphGym design is not adopted. The prefix augmentation, tested afterwards, passed it (Section 7.4).

## 6. Bill advancement

### 6.1 Task and metrics

**Question (node classification):** will a law-capable bill be **reported out of committee within 180 days** of introduction? Most bills never get that far: only 5.6% of the 110,802 uncensored bills do, and 2.8% in our test Congress (117).

**Metrics: AUROC (headline), average precision (AP), and Recall@20, @100 and @500.**
- **Accuracy is useless here.** A model that predicts "no" for every bill is 97% accurate.
- **AUROC** is the probability that a random advancing bill is scored above a random stalled one. It needs no decision threshold and does not depend on the base rate, which varies between Congresses (from about 3% to 9%). Random = 0.5.
- **AP** focuses on the top of the ranking. Random AP equals the positive rate (0.028).
- **Recall@k** ranks every test bill in one list and asks what share of all advancing bills lands in the top *k*, as in "which 100 bills should we watch this Congress?". With 364 advancing bills in Congress 117, the maximum is k/364 for k below 364 (0.055 at k = 20, 0.275 at k = 100).

### 6.2 Baselines and why they fit this task

| Model | Why it is a sensible baseline for advancement |
|---|---|
| Prior (random) | The floor: what AUROC and AP look like with no information |
| Committee report rate | Committees are the gatekeepers: a bill only advances if its committee reports it. A committee's historical report rate is the obvious domain heuristic |
| Logistic regression, gradient-boosted trees (bill features) | Advancement is a property of a single bill: who sponsors it, whether they are in the majority, which committees it goes to, how many original cosponsors it has. A strong tabular model on those features tells us how much signal exists **without any graph**; gradient-boosted trees are the standard baseline in relational benchmarks [5] |
| PairMLP | The neural model without message passing, so any GNN gain over it comes from the graph |
| HeteroSAGE | A bill's chances depend on its sponsor's and committees' track records; HeteroSAGE pulls those in by averaging over the bill's neighbours, and stays inductive for new sponsors |
| R-GCN | "Sponsored by" and "referred to" carry very different meaning for advancement; R-GCN learns a separate transformation per edge type |
| LightGCN-feat | Smooths the sponsors' and committees' history signals over the graph cheaply, to test whether a learned propagation is needed |
| Kumo Relational (in progress) | A relational foundation model [6, 7] that learns from the database directly, a reference point for what automatic relational learning achieves |

### 6.3 Results

Test Congress 117 has 12,953 bills, 2.8% positive. Learned models show the mean over 3 seeds; brackets are 95% bootstrap CIs.

| Model | Validation AUROC (116) | Test AUROC (117) | Test AP |
|---|---|---|---|
| Prior (random) | 0.500 | 0.500 | 0.028 |
| Committee report rate (heuristic) | 0.771 | 0.726 [0.688, 0.761] | 0.079 |
| Logistic regression (bill features) | 0.771 | 0.797 [0.765, 0.824] | 0.128 |
| Gradient-boosted trees (bill features) | 0.792 | 0.820 [0.792, 0.846] | 0.152 |
| PairMLP (no message passing) | 0.792 | 0.801 [0.768, 0.829] | 0.135 |
| HeteroSAGE | 0.801 | 0.805 [0.770, 0.833] | 0.151 |
| R-GCN | 0.804 | 0.810 [0.776, 0.838] | 0.154 |
| **LightGCN-feat** | 0.801 | **0.825** [0.797, 0.850] | **0.162** |
| Kumo Relational | *to be added* | | |

**Recall@k on test Congress 117** (mean over 3 seeds; 364 advancing bills; random = k/12,953):

| Model | Recall@20 | Recall@100 | Recall@500 |
|---|---|---|---|
| Prior (random) | 0.002 | 0.008 | 0.039 |
| Committee report rate (heuristic) | 0.006 | 0.045 | 0.194 |
| Logistic regression (bill features) | 0.016 | 0.080 | 0.239 |
| Gradient-boosted trees (bill features) | 0.016 | 0.081 | 0.274 |
| PairMLP (no message passing) | 0.016 | 0.082 | 0.251 |
| HeteroSAGE | **0.019** | 0.083 | 0.271 |
| R-GCN | 0.017 | 0.082 | 0.289 |
| **LightGCN-feat** | 0.017 | **0.092** | **0.295** |
| *Maximum possible* | *0.055* | *0.275* | *1.000* |

In plain numbers, LightGCN-feat's top 100 bills contain about 33 of the 364 that advance (a third of its shortlist), against 3 at random and 16 for the committee report rate.

**What the baselines show.** The learned models clearly beat the heuristics (+0.08 AUROC over the committee report rate). But most of the signal sits in the bill's own features. Gradient-boosted trees on those features alone reach 0.820. HeteroSAGE and R-GCN do not beat them, and LightGCN-feat only ties them (+0.005, within noise).

### 6.4 What we tried to improve advancement

Each idea targeted a specific suspected weakness. None beat the best baseline (R-GCN, chosen on validation) by the 0.01 AUROC tolerance:

| Idea | Suspected weakness it targeted | Val AUROC (116) | Test AUROC (117) |
|---|---|---|---|
| R-GCN (reference, best baseline on validation) | – | 0.804 | 0.810 |
| Lineage: read the predecessor's outcome (4.3) | A reintroduced bill's history is invisible | 0.800 | 0.829 |
| Rank-transformed features (4.5) | Neural nets suffer from skewed inputs | 0.804 | 0.816 |
| Best GraphGym design + rank features (5.3) | Wrong architecture choices | 0.810 | 0.815 |
| Coalition cascade with a cosponsor auxiliary loss | Early support momentum is not modelled | 0.808 | 0.829 |
| Gradient-boosted tree score + GNN residual (BGNN-style) | Trees model feature interactions better | 0.807 | 0.798 |
| Discrete-time survival model with censored bills | Censored bills are thrown away | 0.802 | 0.826 |

Two patterns stand out:
- **Validation gains are small** (at most +0.006, with seed standard deviations of 0.006–0.009), so 3 seeds cannot separate any idea from the reference.
- **Several ideas look much better on test than on validation**, for example lineage at +0.019 on test but −0.004 on validation. Choosing them would mean choosing on test. We read this as Congress 117 being easier for feature-rich models, not as evidence for any idea.

Our conclusion is that advancement is **feature-limited**. Committee gatekeeping depends on information our graph does not contain: committee membership and chairs, leadership priorities, and the bill's text. Section 9 returns to this.

### 6.5 Kumo Relational baseline (in progress)

*Placeholder for the Kumo Relational foundation-model baseline [6, 7]*
For a fair comparison it must use the same definitions as the table above:
- **Label:** reported out of committee within 180 days.
- **Population:** HR, S, HJRES and SJRES bills.
- **Split:** train on Congresses up to 115, validate on 116, test on 117.
- **Censoring:** censored bills dropped, leaving 12,953 test bills.
- **Prediction time:** the bill's introduction date, with no later information.

Results and per-bill predictions (for paired CIs) will be added here.

## 7. Cosponsor prediction

### 7.1 Task and metrics

**Question (temporal link prediction):** given a new bill, rank every legislator who could still sign on (same chamber, in office, not the sponsor, not already a cosponsor) by how likely they are to **cosponsor within the next 30 days**.

**Metric: Recall@20 (headline), plus Recall@10 and NDCG@20.**
- **It matches the use case.** Recall@20 is the share of a bill's true new cosponsors that appear in the model's top 20, a realistic shortlist for staff deciding whom to contact.
- **It treats bills equally.** It divides by the number of true cosponsors, so a bill with 1 new cosponsor counts as much as a bill with 30.
- **It ranks the full pool.** We score all ~435 House members (or ~100 senators) for every bill, never a sampled subset, so the number reflects the real difficulty.
- **NDCG@20** additionally rewards putting the true cosponsors near the top of the list.

### 7.2 Baselines and why they fit this task

| Model | Why it is a sensible baseline for cosponsor prediction |
|---|---|
| Party + popularity | 76.6% of cosponsorships are same-party, and some legislators simply cosponsor far more than others |
| Sponsor history | The strongest single signal: 54.7% of cosponsorships come from someone who already backed the same sponsor earlier in the Congress |
| 2-hop random walk | "Friends of friends": legislators who cosponsor alongside the sponsor's usual supporters are likely next |
| Learned embeddings (SVD) | Classic collaborative filtering from recommender systems: legislator–bill matrix factorization. It cannot score legislators it never saw |
| "+ current Congress" variants | The same heuristics, also counting what happened earlier in the same session, up to the bill's cutoff |
| PairMLP | Learns how to combine the pair features (4.2) with legislator features, without message passing |
| HeteroSAGE | Inductive: builds legislators from features and neighbours, so it can rank new legislators |
| R-GCN | Sponsoring, cosponsoring and sharing a committee are different relationships; R-GCN weighs each separately |
| LightGCN-feat | Comes from recommender systems, where users and items form a bipartite graph, just like legislators and bills |

### 7.3 Baseline results

Prediction at introduction (*t0* = 0). Test Congress 117 has 5,101 bills with at least one new cosponsor. Learned models show the mean over 3 seeds.

| Model | Val Recall@20 (116) | Test Recall@20 (117) | Test Recall@10 | Test NDCG@20 |
|---|---|---|---|---|
| Party + popularity | 0.204 | 0.191 | 0.113 | 0.115 |
| Sponsor history (earlier Congresses only) | 0.254 | 0.262 | 0.173 | 0.166 |
| Learned embeddings (SVD) | 0.276 | 0.283 | 0.191 | 0.182 |
| Sponsor history (+ current Congress) | 0.288 | 0.307 | 0.204 | 0.193 |
| 2-hop random walk (+ current Congress) | 0.286 | 0.308 | 0.199 | 0.192 |
| PairMLP (no message passing) | 0.367 | 0.386 | 0.251 | 0.241 |
| HeteroSAGE | **0.375** | 0.393 | 0.254 | 0.245 |
| R-GCN | 0.374 | 0.394 | 0.257 | 0.245 |
| LightGCN-feat | 0.371 | **0.400** | **0.260** | **0.249** |

**What the baselines show.**
- **Every GNN beats the best heuristic by about 0.09 Recall@20**, roughly 30% better.
- **Most of the gain is already in PairMLP.** It comes from learning to combine pair features with point-in-time legislator features.
- **Message passing adds little:** +0.007 to +0.014 over PairMLP, and the three GNNs cannot be ranked against each other.

So the question for the rest of the project became: **what information is the graph not giving the model?**

### 7.4 Improvements: lineage edges and prefix training

The two augmentations of Section 4 were each adopted under the rule of Section 5.3. Differences are seed-paired against the previous reference, on identical bills.

| Model | Val 116 | Val 115 | Test 117 | Test Recall@10 | Test NDCG@20 |
|---|---|---|---|---|---|
| HeteroSAGE (best baseline on validation) | 0.375 | – | 0.393 | 0.254 | 0.245 |
| LightGCN-feat (the base of the improved models) | 0.371 | – | 0.400 | 0.260 | 0.249 |
| **+ lineage edges** (4.3) | 0.413 | 0.430 | 0.454 | 0.324 | 0.303 |
| **+ lineage edges + prefix training** (4.4), final model | **0.419** | **0.441** | **0.459** | **0.326** | **0.306** |

**Lineage edges: +0.039 on validation, +0.060 on test over the best baseline.**
- **Where the gain lands.** Bills with a predecessor reach Recall@20 0.496 on test, against 0.392 for bills without one. New legislators also benefit: they appear in the top 20 26% of the time, against 22% for LightGCN-feat.
- **The ablation is the most informative result of the project:**

| | No lineage | With lineage | Gain |
|---|---|---|---|
| PairMLP (no message passing) | 0.367 | 0.408 (plain counts) | +0.041 |
| LightGCN-feat (fixed propagation) | 0.371 | 0.413 (attention + counts) | +0.042 |
| *Message-passing gain* | *+0.004* | *+0.005* | |

The lineage information adds about +0.04 *whether or not* the model passes messages, and message passing adds about +0.005 *whether or not* lineage is present. The win came from **exposing a relation the data always had**, "this bill is a new version of that one", rather than from a more powerful propagation rule.

**Prefix training: a further +0.006 on validation 116, +0.011 on validation 115, +0.006 on test.**
- **Consistency.** It beats lineage alone on every seed in all three evaluations: 9 of 9 paired differences are positive (validation 116: +0.005 to +0.007; validation 115: +0.007 to +0.016; test: +0.004 to +0.007).
- **The ablations show where it comes from:**
  - adding only day 7 gives +0.002;
  - training on day 7 alone *loses* 0.005, because a day-7 problem looks different from a day-0 one;
  - the gain needs the longer prefixes (14 and 30 days), which teach the model how support keeps growing after the first week;
  - equal weights over prefixes gained less on validation 115 and test (+0.009 and +0.003) and varied more across seeds than keeping day 0 at half the loss.
- **Caveat.** The gain is below our 0.01 minimum detectable effect, and its paired bootstrap interval on validation 116 includes zero ([−0.001, +0.013]). The evidence is its consistency across seeds and across two validation Congresses, not any single significant interval.

**Final result.** On test Congress 117, the final model reaches **Recall@20 0.459**, against 0.393 for the best baseline and 0.308 for the best heuristic. In practice, its top 20 contains almost half of a bill's future cosponsors.

## 8. What we learned about choosing what to try

We tried eight ideas in total, and two were adopted. The failures are as instructive as the wins, because they share a pattern:

| Idea | Mechanism | Was its information already in the model? | Outcome |
|---|---|---|---|
| Lineage edges | New relation: bill → its earlier versions | **No:** no feature linked a bill to its predecessor | Adopted (+0.042) |
| Prefix training | More supervision of how support grows | **Partly:** same data, but 3.3× the training examples | Adopted (+0.006) |
| Coalition cascade | Spread support from day-0 cosponsors | Yes: co-support pair features | +0.004, not adopted |
| Same-Congress snapshots in message passing | Current-session dynamics | Yes: stream pair features, exact to the day | +0.003, not adopted |
| GraphGym design search | Better architecture | Not applicable (same information) | Winner's curse |
| Rank-transformed features | Better input scaling | Not applicable (same information) | No change |

**The lesson:** the change that worked best was the one where we first checked, *in the data*, that the model was missing a strong signal. Ideas that re-encoded information the pair features already carried, however elegant, added at most a few thousandths. A cheap test predicts which is which: add the candidate signal as raw counts to PairMLP or a tree model, which takes minutes. For lineage, that test alone (+0.041) predicted almost the whole gain.

## 9. Limitations and future work

- **One development fold.** Every number comes from fold 117, with a second validation Congress (115) as a guard. Running all six rolling folds (112–117) with paired tests would make the conclusions firmer, especially the small prefix-training gain.
- **The locked test.** Congress 118 is reserved for a single final scoring of the frozen models.

  | Locked test, Congress 118 | Cosponsor Recall@20 | Advancement AUROC |
  |---|---|---|
  | Best baseline | *to be added* | *to be added* |
  | Final model | *to be added* | *to be added* |

- **Advancement needs new information, not new models.** Leak-free candidates:
  - committee membership (does the sponsor sit on, or chair, the referred committee?);
  - leadership roles;
  - majority size on the committee;
  - the bill's text *as introduced*, available from Congress 113 on. We excluded all text because later versions leak the outcome, but the introduced version alone is safe.
- **Lineage can go further.** Match on introduced text instead of titles, to catch renamed reintroductions, and reach back beyond three Congresses.
- **Label choice.** "Reported out of committee" misses bills that pass the House under suspension of the rules without a report. "Reported or passed a chamber" is a natural variant.

## Code

- `data_processing/`: data download (`bulk_bill_download.sh`, `fetch_congress.py`) and the XML-to-Parquet ETL (`parsers.py`). The parsed tables ship with the repository in `data/parsed/`.
- `notebooks/01_split_analysis.ipynb`: evidence for the split.
- `notebooks/02_baselines.ipynb`: every baseline in this report; model, loss and hyperparameter choices are documented in `docs/BASELINES.md`.
- `notebooks/improvements/`: one notebook per idea, with its module and saved results. The adopted models are `02_lineage_memory` and `09_prefix_supervision`; `07_graphgym_design` and `08_round2_final` hold the design-space search. `notebooks/improvements/README.md` has every result table.

## References

[1] Russo, G., et al. (2023) Helping a friend or supporting a cause? Disentangling active and passive cosponsorship in the U.S. Congress. *ACL 2023*, pp. 2952–2969.
[2] Sotoudeh, S., et al. (2026) A network-based measure of cosponsorship influence on bill passage in the United States House of Representatives. *EPJ Data Science*.
[3] Schlichtkrull, M., et al. (2018) Modeling relational data with graph convolutional networks. *The Semantic Web*, pp. 593–607.
[4] Fey, M., et al. (2023) Relational deep learning: Graph representation learning on relational databases. *arXiv:2312.04615*.
[5] Robinson, J., et al. (2024) RelBench: A benchmark for deep learning on relational databases. *arXiv:2407.20060*.
[6] Hudovernik, V., et al. (2026) KumoRFM-2: Scaling foundation models for relational learning. *arXiv:2604.12596*.
[7] NVIDIA (2026) Kumo Relational model card, version 1.0.0.
[8] Library of Congress. Congress.gov API. https://github.com/LibraryOfCongress/api.congress.gov
[9] U.S. Government Publishing Office. GovInfo bulk data repository. https://www.govinfo.gov/bulkdata
[10] Hamilton, W., Ying, R. & Leskovec, J. (2017) Inductive representation learning on large graphs. *NeurIPS*.
[11] He, X., et al. (2020) LightGCN: Simplifying and powering graph convolution network for recommendation. *SIGIR*.
[12] Krutz, G. S. (2005) Issues and institutions: "Winnowing" in the U.S. Congress. *American Journal of Political Science*, 49(2), 313–326.
[13] Wilkerson, J., Smith, D. & Stramp, N. (2015) Tracing the flow of policy ideas in legislatures: A text reuse approach. *American Journal of Political Science*, 59(4), 943–956.
[14] Gorishniy, Y., et al. (2024) TabR: Tabular deep learning meets nearest neighbors. *ICLR*.
[15] Shi, Y., et al. (2021) Masked label prediction: Unified message passing model for semi-supervised classification. *IJCAI*.
[16] You, J., Ying, R., Ren, X., Hamilton, W. & Leskovec, J. (2018) GraphRNN: Generating realistic graphs with deep auto-regressive models. *ICML*.
[17] Kothapalli, V., Ranjan, R., Hudovernik, V., Dwivedi, V. P., Hoffart, J., Guestrin, C. & Leskovec, J. (2026) PluRel: Synthetic data unlocks scaling laws for relational foundation models. *ICML*. arXiv:2602.04029.
[18] You, J., Ying, R. & Leskovec, J. (2020) Design space for graph neural networks. *NeurIPS*.
